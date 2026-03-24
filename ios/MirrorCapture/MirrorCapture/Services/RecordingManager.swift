import Foundation

@MainActor
class RecordingManager: ObservableObject {
    /// Scans the shared App Group container for new .mp4 files
    /// that aren't yet tracked in the recording store.
    func scanForNewRecordings(store: RecordingStore) {
        let dir = AppGroup.recordingsDir
        guard let files = try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.creationDateKey],
            options: .skipsHiddenFiles
        ) else { return }

        let knownFilenames = Set(store.recordings.map(\.filename))

        for file in files where file.pathExtension == "mp4" {
            let name = file.lastPathComponent
            if !knownFilenames.contains(name) {
                store.add(Recording(filename: name))
            }
        }
    }

    /// Processes all pending recordings: encrypt then upload.
    func processAll(store: RecordingStore, participantId: String) async {
        for recording in store.recordings {
            guard recording.status == .pending || recording.status == .encrypted else { continue }

            if recording.status == .pending {
                store.update(id: recording.id, status: .encrypting)
                do {
                    try CryptoService.encryptFile(
                        at: recording.localURL,
                        to: recording.encryptedURL
                    )
                    store.update(id: recording.id, status: .encrypted)
                } catch {
                    print("Encryption failed for \(recording.filename): \(error)")
                    store.update(id: recording.id, status: .failed)
                    continue
                }
            }

            store.update(id: recording.id, status: .uploading)
            do {
                let path = try await UploadService.upload(
                    fileURL: recording.encryptedURL,
                    participantId: participantId
                )
                print("Uploaded to: \(path)")
                store.update(id: recording.id, status: .uploaded)
                cleanup(recording)
            } catch {
                print("Upload failed for \(recording.filename): \(error)")
                store.update(id: recording.id, status: .failed)
            }
        }
    }

    private func cleanup(_ recording: Recording) {
        try? FileManager.default.removeItem(at: recording.localURL)
        try? FileManager.default.removeItem(at: recording.encryptedURL)
    }
}
