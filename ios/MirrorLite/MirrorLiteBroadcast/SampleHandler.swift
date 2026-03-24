import ReplayKit
import AVFoundation

/// Broadcast Upload Extension — receives screen recording samples from iOS
/// and writes them as .mp4 to the shared App Group container.
///
/// Tuned for Mirror pipeline: 720p @ 10fps video + full-quality audio.
/// - 720p is sufficient for CLIP classification. Saves storage.
/// - 10fps guarantees 3+ frames per reel-to-reel swipe (~300ms transition).
/// - Audio at full quality for Whisper transcription and audio mood analysis.
///
/// Memory limit: ~50MB. Write to disk continuously. Never accumulate frames.
class SampleHandler: RPBroadcastSampleHandler {
    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var audioInput: AVAssetWriterInput?
    private var startTime: CMTime?
    private var outputURL: URL?
    private var lastVideoTime: CMTime = .zero

    // 10fps = one frame every 100ms. Drop frames closer than this.
    private let minFrameInterval: Double = 1.0 / 10.0

    override func broadcastStarted(withSetupInfo setupInfo: [String: NSObject]?) {
        let filename = "mirror_session_\(timestampString()).mp4"
        let url = AppGroup.recordingsDir.appendingPathComponent(filename)
        outputURL = url

        try? FileManager.default.removeItem(at: url)

        do {
            let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)

            // Video: H.264 at 720p, low bitrate (sufficient for CLIP + scene detection)
            let videoSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: 720,
                AVVideoHeightKey: 1280,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 1_500_000,  // ~1.5 Mbps at 10fps 720p
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264MainAutoLevel,
                    AVVideoMaxKeyFrameIntervalKey: 20,
                ]
            ]
            let vInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
            vInput.expectsMediaDataInRealTime = true

            // Audio: AAC at full quality (Whisper needs clear audio)
            let audioSettings: [String: Any] = [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: 44100,
                AVNumberOfChannelsKey: 2,
                AVEncoderBitRateKey: 128_000,
            ]
            let aInput = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
            aInput.expectsMediaDataInRealTime = true

            writer.add(vInput)
            writer.add(aInput)
            writer.startWriting()

            self.assetWriter = writer
            self.videoInput = vInput
            self.audioInput = aInput
        } catch {
            print("MirrorLite: Failed to create AVAssetWriter: \(error)")
            finishBroadcastWithError(error)
        }
    }

    override func broadcastPaused() {}
    override func broadcastResumed() {}

    override func broadcastFinished() {
        videoInput?.markAsFinished()
        audioInput?.markAsFinished()
        assetWriter?.finishWriting { [weak self] in
            if let error = self?.assetWriter?.error {
                print("MirrorLite: AssetWriter error: \(error)")
            }
            // Notify main app that a new recording is available
            self?.notifyApp()
        }
    }

    override func processSampleBuffer(_ sampleBuffer: CMSampleBuffer,
                                       with sampleBufferType: RPSampleBufferType) {
        guard let writer = assetWriter, writer.status == .writing else { return }

        let timestamp = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

        // Start session on first sample
        if startTime == nil {
            startTime = timestamp
            writer.startSession(atSourceTime: timestamp)
        }

        switch sampleBufferType {
        case .video:
            // Enforce 10fps cap: skip frames too close together
            let elapsed = CMTimeGetSeconds(timestamp) - CMTimeGetSeconds(lastVideoTime)
            guard elapsed >= minFrameInterval || lastVideoTime == .zero else { return }

            if let input = videoInput, input.isReadyForMoreMediaData {
                input.append(sampleBuffer)
                lastVideoTime = timestamp
            }

        case .audioApp, .audioMic:
            // Capture both app audio and mic audio
            if let input = audioInput, input.isReadyForMoreMediaData {
                input.append(sampleBuffer)
            }

        @unknown default:
            break
        }
    }

    private func timestampString() -> String {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withFullDate, .withFullTime, .withDashSeparatorInDate]
        // Replace colons for filesystem safety
        return fmt.string(from: Date())
            .replacingOccurrences(of: ":", with: "-")
    }

    private func notifyApp() {
        // Post via Darwin notification so the main app can refresh its session list
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        CFNotificationCenterPostNotification(
            center,
            CFNotificationName("com.mirror.lite.newRecording" as CFString),
            nil, nil, true
        )
    }
}
