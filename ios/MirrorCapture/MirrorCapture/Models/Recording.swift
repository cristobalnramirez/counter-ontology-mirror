import Foundation

struct Recording: Identifiable, Codable {
    let id: UUID
    let filename: String
    let createdAt: Date
    var status: Status

    enum Status: String, Codable {
        case pending       // Written by extension, not yet encrypted
        case encrypting    // CryptoService working
        case encrypted     // Ready to upload
        case uploading     // Firebase upload in progress
        case uploaded      // Done — safe to delete local files
        case failed        // Something went wrong
    }

    var localURL: URL {
        AppGroup.recordingsDir.appendingPathComponent(filename)
    }

    var encryptedFilename: String {
        filename.replacingOccurrences(of: ".mp4", with: ".encrypted")
    }

    var encryptedURL: URL {
        AppGroup.recordingsDir.appendingPathComponent(encryptedFilename)
    }

    init(filename: String) {
        self.id = UUID()
        self.filename = filename
        self.createdAt = Date()
        self.status = .pending
    }
}

// MARK: - Recording Store

class RecordingStore: ObservableObject {
    @Published private(set) var recordings: [Recording] = []

    private static let key = "recordings"
    private let defaults = UserDefaults(suiteName: AppGroup.id)!

    init() {
        load()
    }

    func load() {
        guard let data = defaults.data(forKey: Self.key),
              let stored = try? JSONDecoder().decode([Recording].self, from: data) else { return }
        recordings = stored.sorted { $0.createdAt > $1.createdAt }
    }

    func add(_ recording: Recording) {
        recordings.insert(recording, at: 0)
        save()
    }

    func update(id: UUID, status: Recording.Status) {
        guard let idx = recordings.firstIndex(where: { $0.id == id }) else { return }
        recordings[idx].status = status
        save()
    }

    private func save() {
        guard let data = try? JSONEncoder().encode(recordings) else { return }
        defaults.set(data, forKey: Self.key)
    }
}
