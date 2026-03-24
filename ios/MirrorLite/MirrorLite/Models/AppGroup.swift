import Foundation

enum AppGroup {
    static let id = "group.com.mirror.lite"

    static var containerURL: URL {
        FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: id)!
    }

    /// Directory where the broadcast extension writes raw .mp4 files.
    static var recordingsDir: URL {
        let url = containerURL.appendingPathComponent("Recordings", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}
