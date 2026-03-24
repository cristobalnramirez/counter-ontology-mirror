import Foundation

@MainActor
class TransferManager: ObservableObject {
    @Published var syncStalled = false
    @Published var stalledSession: Session?

    /// The iCloud Drive inbox folder where recordings are copied for Mac-side ingestion.
    /// Path: iCloud Drive/Mirror/inbox/
    private var iCloudInboxURL: URL? {
        guard let iCloudRoot = FileManager.default.url(
            forUbiquityContainerIdentifier: nil
        ) else { return nil }

        let inbox = iCloudRoot
            .appendingPathComponent("Documents", isDirectory: true)
            .appendingPathComponent("Mirror", isDirectory: true)
            .appendingPathComponent("inbox", isDirectory: true)

        try? FileManager.default.createDirectory(
            at: inbox, withIntermediateDirectories: true
        )
        return inbox
    }

    /// Transfer a session's recording to iCloud Drive.
    func transfer(_ session: Session, store: SessionStore) async {
        store.update(id: session.id, status: .transferring)

        guard let inbox = iCloudInboxURL else {
            print("iCloud Drive unavailable — hold locally for AirDrop")
            store.update(id: session.id, status: .failed)
            return
        }

        let destination = inbox.appendingPathComponent(session.filename)

        do {
            // Remove existing file at destination if present (re-transfer)
            try? FileManager.default.removeItem(at: destination)
            try FileManager.default.copyItem(at: session.localURL, to: destination)
            store.update(id: session.id, status: .transferred)

            // Monitor sync status — surface stall after 5 minutes
            Task {
                try? await Task.sleep(for: .seconds(300))
                await checkSyncStatus(destination: destination, session: session)
            }
        } catch {
            print("Transfer failed: \(error)")
            store.update(id: session.id, status: .failed)
        }
    }

    /// Transfer all pending sessions.
    func transferAll(store: SessionStore) async {
        for session in store.sessions where session.transferStatus == .pending
            || session.transferStatus == .failed {
            await transfer(session, store: store)
        }
    }

    /// Check if the file has uploaded to iCloud. If not after timeout, flag as stalled.
    private func checkSyncStatus(destination: URL, session: Session) async {
        // Query iCloud upload status via NSMetadataQuery
        let query = NSMetadataQuery()
        query.predicate = NSPredicate(
            format: "%K == %@",
            NSMetadataItemPathKey,
            destination.path
        )
        query.searchScopes = [NSMetadataQueryUbiquitousDocumentsScope]

        query.start()
        // Give the query a moment to return
        try? await Task.sleep(for: .seconds(2))
        query.stop()

        if let item = query.results.first as? NSMetadataItem {
            let isUploaded = item.value(
                forAttribute: NSMetadataUbiquitousItemIsUploadedKey
            ) as? Bool ?? false
            if !isUploaded {
                syncStalled = true
                stalledSession = session
            }
        }
    }

    func dismissStall() {
        syncStalled = false
        stalledSession = nil
    }
}
