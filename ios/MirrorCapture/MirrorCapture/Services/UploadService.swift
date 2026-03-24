import Foundation
import FirebaseAuth
import FirebaseStorage

enum UploadService {
    enum UploadError: Error {
        case notAuthenticated
        case uploadFailed(String)
    }

    /// Ensures we have a Firebase anonymous auth session.
    static func ensureAuth() async throws {
        if Auth.auth().currentUser == nil {
            try await Auth.auth().signInAnonymously()
        }
    }

    /// Uploads an encrypted file to Firebase Storage.
    /// Path: recordings/{participantId}/{timestamp}.encrypted
    static func upload(fileURL: URL, participantId: String) async throws -> String {
        try await ensureAuth()

        let timestamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "-")
        let storagePath = "recordings/\(participantId)/\(timestamp).encrypted"

        let ref = Storage.storage().reference().child(storagePath)

        let metadata = StorageMetadata()
        metadata.contentType = "application/octet-stream"
        metadata.customMetadata = [
            "participant": participantId,
            "format": "mrcpv1",
            "encrypted": "true"
        ]

        _ = try await ref.putFileAsync(from: fileURL, metadata: metadata)

        return storagePath
    }
}
