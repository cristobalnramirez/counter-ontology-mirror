import ReplayKit
import AVFoundation

/// Broadcast Upload Extension — receives screen recording samples from iOS
/// and writes them as .mp4 to the shared App Group container.
///
/// Memory limit: ~50MB. We do NOT encrypt here — just write the raw video.
/// The main app handles encryption and upload after recording stops.
class SampleHandler: RPBroadcastSampleHandler {
    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var startTime: CMTime?
    private var outputURL: URL?

    override func broadcastStarted(withSetupInfo setupInfo: [String: NSObject]?) {
        let filename = "recording_\(timestampString()).mp4"
        let url = AppGroup.recordingsDir.appendingPathComponent(filename)
        outputURL = url

        try? FileManager.default.removeItem(at: url)

        do {
            let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)

            let settings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: UIScreen.main.bounds.width * UIScreen.main.scale,
                AVVideoHeightKey: UIScreen.main.bounds.height * UIScreen.main.scale,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 6_000_000,
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel
                ]
            ]

            let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            input.expectsMediaDataInRealTime = true

            writer.add(input)
            writer.startWriting()

            self.assetWriter = writer
            self.videoInput = input
        } catch {
            print("Failed to create AVAssetWriter: \(error)")
            finishBroadcastWithError(error)
        }
    }

    override func broadcastPaused() {}

    override func broadcastResumed() {}

    override func broadcastFinished() {
        videoInput?.markAsFinished()
        assetWriter?.finishWriting { [weak self] in
            if let error = self?.assetWriter?.error {
                print("AssetWriter finished with error: \(error)")
            }
        }
    }

    override func processSampleBuffer(_ sampleBuffer: CMSampleBuffer,
                                       with sampleBufferType: RPSampleBufferType) {
        guard sampleBufferType == .video,
              let writer = assetWriter,
              writer.status == .writing,
              let input = videoInput,
              input.isReadyForMoreMediaData else { return }

        if startTime == nil {
            let ts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
            startTime = ts
            writer.startSession(atSourceTime: ts)
        }

        input.append(sampleBuffer)
    }

    private func timestampString() -> String {
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        return fmt.string(from: Date())
    }
}
