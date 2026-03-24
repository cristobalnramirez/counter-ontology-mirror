import Foundation
import Sodium

/// Hybrid encryption: NaCl sealed box wraps a random symmetric key,
/// then xchacha20poly1305 secretstream encrypts the file in 64KB chunks.
///
/// File format (MRCP v1):
///   [4 bytes]  magic "MRCP"
///   [1 byte]   version (0x01)
///   [4 bytes]  sealed key length (big-endian UInt32)
///   [N bytes]  sealed box (contains 32-byte symmetric key)
///   [24 bytes] secretstream header
///   [... ]     secretstream chunks (64KB plaintext each)
///              last chunk tagged with .final
///
enum CryptoService {
    static let chunkSize = 64 * 1024  // 64 KB
    static let magic: [UInt8] = [0x4D, 0x52, 0x43, 0x50]  // "MRCP"
    static let version: UInt8 = 0x01

    /// Researcher's public key — embedded at build time.
    /// Generate with: cd 09_counter_ontology_mirror && python crypto/decrypt_stream.py keygen
    /// Then paste the 64-char hex string from data/keys/researcher.pub here.
    static let researcherPublicKeyHex = "PASTE_RESEARCHER_PUBLIC_KEY_HEX_HERE"

    enum CryptoError: Error {
        case invalidPublicKey
        case sealedBoxFailed
        case streamInitFailed
        case streamPushFailed
        case fileError(String)
    }

    /// Encrypts a file at `inputURL` and writes the encrypted output to `outputURL`.
    /// Memory usage stays flat regardless of file size (streams in 64KB chunks).
    static func encryptFile(at inputURL: URL, to outputURL: URL) throws {
        let sodium = Sodium()

        // 1. Decode researcher's public key
        guard let pubKey = sodium.utils.hex2bin(researcherPublicKeyHex),
              pubKey.count == Box.PublicKeyBytes else {
            throw CryptoError.invalidPublicKey
        }

        // 2. Generate a random 32-byte symmetric key
        let symmetricKey = sodium.randomBytes.buf(length: SecretStream.XChaCha20Poly1305.KeyBytes)!

        // 3. Seal the symmetric key with the researcher's public key (anonymous sealed box)
        guard let sealedKey = sodium.box.seal(message: symmetricKey, recipientPublicKey: pubKey) else {
            throw CryptoError.sealedBoxFailed
        }

        // 4. Initialize the secretstream
        guard let stream = sodium.secretStream.xchacha20poly1305.initPush(secretKey: symmetricKey) else {
            throw CryptoError.streamInitFailed
        }
        let header = stream.header()

        // 5. Open files
        guard let inputHandle = FileHandle(forReadingAtPath: inputURL.path) else {
            throw CryptoError.fileError("Cannot open input: \(inputURL.path)")
        }
        defer { inputHandle.closeFile() }

        FileManager.default.createFile(atPath: outputURL.path, contents: nil)
        guard let outputHandle = FileHandle(forWritingAtPath: outputURL.path) else {
            throw CryptoError.fileError("Cannot open output: \(outputURL.path)")
        }
        defer { outputHandle.closeFile() }

        // 6. Write header: magic + version + sealed key length + sealed key + stream header
        var headerData = Data(magic)
        headerData.append(version)

        var sealedKeyLen = UInt32(sealedKey.count).bigEndian
        headerData.append(Data(bytes: &sealedKeyLen, count: 4))
        headerData.append(Data(sealedKey))
        headerData.append(Data(header))

        outputHandle.write(headerData)

        // 7. Stream-encrypt in chunks
        var eof = false
        while !eof {
            autoreleasepool {
                let chunk = inputHandle.readData(ofLength: chunkSize)
                eof = chunk.count < chunkSize

                let tag: SecretStream.XChaCha20Poly1305.Tag = eof ? .final : .message
                guard let encrypted = stream.push(message: [UInt8](chunk), tag: tag) else {
                    return
                }
                outputHandle.write(Data(encrypted))
            }
        }
    }
}
