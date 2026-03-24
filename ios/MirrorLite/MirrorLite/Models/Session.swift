import Foundation

struct Session: Identifiable, Codable {
    let id: UUID
    let filename: String
    let createdAt: Date
    var duration: TimeInterval?
    var fileSize: Int64?
    var transferStatus: TransferStatus

    enum TransferStatus: String, Codable {
        case pending
        case transferring
        case transferred
        case failed
    }

    var localURL: URL {
        AppGroup.recordingsDir.appendingPathComponent(filename)
    }

    init(filename: String) {
        self.id = UUID()
        self.filename = filename
        self.createdAt = Date()
        self.transferStatus = .pending
    }
}

// MARK: - Session Store

class SessionStore: ObservableObject {
    @Published private(set) var sessions: [Session] = []

    private static let key = "sessions"
    private let defaults = UserDefaults(suiteName: AppGroup.id)!

    init() {
        load()
    }

    func load() {
        guard let data = defaults.data(forKey: Self.key),
              let stored = try? JSONDecoder().decode([Session].self, from: data) else { return }
        sessions = stored.sorted { $0.createdAt > $1.createdAt }
    }

    func add(_ session: Session) {
        sessions.insert(session, at: 0)
        save()
    }

    func update(id: UUID, status: Session.TransferStatus) {
        guard let idx = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[idx].transferStatus = status
        save()
    }

    func update(id: UUID, duration: TimeInterval?, fileSize: Int64?) {
        guard let idx = sessions.firstIndex(where: { $0.id == id }) else { return }
        if let d = duration { sessions[idx].duration = d }
        if let s = fileSize { sessions[idx].fileSize = s }
        save()
    }

    func remove(id: UUID) {
        sessions.removeAll { $0.id == id }
        save()
    }

    private func save() {
        guard let data = try? JSONEncoder().encode(sessions) else { return }
        defaults.set(data, forKey: Self.key)
    }
}
