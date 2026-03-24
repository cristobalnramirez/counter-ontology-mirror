import Foundation
import AVFoundation

@MainActor
class SessionManager: ObservableObject {

    /// Scans the shared App Group container for new .mp4 files
    /// that aren't yet tracked in the session store.
    func scanForNewSessions(store: SessionStore) {
        let dir = AppGroup.recordingsDir
        guard let files = try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.creationDateKey, .fileSizeKey],
            options: .skipsHiddenFiles
        ) else { return }

        let knownFilenames = Set(store.sessions.map(\.filename))

        for file in files where file.pathExtension == "mp4" {
            let name = file.lastPathComponent
            if !knownFilenames.contains(name) {
                var session = Session(filename: name)

                // Populate duration and file size
                if let attrs = try? FileManager.default.attributesOfItem(atPath: file.path) {
                    session.fileSize = attrs[.size] as? Int64
                }
                let asset = AVURLAsset(url: file)
                Task {
                    if let duration = try? await asset.load(.duration) {
                        let seconds = CMTimeGetSeconds(duration)
                        if seconds.isFinite {
                            store.update(id: session.id, duration: seconds, fileSize: nil)
                        }
                    }
                }

                store.add(session)
            }
        }
    }

    /// Deletes a session's local file and removes it from the store.
    func deleteSession(_ session: Session, store: SessionStore) {
        try? FileManager.default.removeItem(at: session.localURL)
        store.remove(id: session.id)
    }
}
