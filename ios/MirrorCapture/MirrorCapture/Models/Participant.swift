import Foundation

struct Participant: Codable {
    let id: String
    let nickname: String
    let createdAt: Date

    init(nickname: String) {
        self.id = UUID().uuidString.lowercased().prefix(8).description
        self.nickname = nickname
        self.createdAt = Date()
    }

    // MARK: - Persistence

    private static let key = "participant"

    static func load() -> Participant? {
        guard let data = UserDefaults(suiteName: AppGroup.id)?.data(forKey: key) else { return nil }
        return try? JSONDecoder().decode(Participant.self, from: data)
    }

    func save() {
        guard let data = try? JSONEncoder().encode(self) else { return }
        UserDefaults(suiteName: AppGroup.id)?.set(data, forKey: key)
    }
}

enum AppGroup {
    /// Must match the App Group configured in Xcode for both the app and the broadcast extension.
    static let id = "group.com.mirror.capture"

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
