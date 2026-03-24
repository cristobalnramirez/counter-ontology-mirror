# MirrorCapture — Xcode Setup

## 1. Create Xcode Project

- **File -> New -> Project -> App** (iOS)
- Product Name: `MirrorCapture`, Bundle ID: `com.mirror.capture`
- Language: Swift, Interface: SwiftUI
- Drag the existing Swift files from `MirrorCapture/` into the project

Add the broadcast extension:
- **File -> New -> Target -> Broadcast Upload Extension**
- Product Name: `MirrorBroadcast`, Bundle ID: `com.mirror.capture.broadcast`
- Add `SampleHandler.swift` and `Info.plist` from `MirrorBroadcast/`

## 2. App Groups

Both targets need the same App Group:
1. MirrorCapture target -> Signing & Capabilities -> + App Groups -> `group.com.mirror.capture`
2. MirrorBroadcast target -> same

## 3. SPM Dependencies

File -> Add Package Dependencies:

| Package | URL | Target |
|---------|-----|--------|
| swift-sodium | `https://github.com/nicklama/swift-sodium` | Both targets |
| firebase-ios-sdk | `https://github.com/firebase/firebase-ios-sdk` | MirrorCapture only (FirebaseAuth + FirebaseStorage) |

## 4. Firebase Project

1. Create project at console.firebase.google.com
2. Add iOS app with bundle ID `com.mirror.capture`
3. Download `GoogleService-Info.plist` -> replace the placeholder
4. Enable Anonymous Authentication
5. Enable Storage, deploy `firebase-storage.rules`

## 5. Researcher Keypair

```bash
cd 09_counter_ontology_mirror
mirror setup keygen
# or: python crypto/decrypt_stream.py keygen
```

Paste the printed hex into `CryptoService.swift`:
```swift
static let researcherPublicKeyHex = "paste_64_char_hex_here"
```

## 6. Build & Test

Must be a physical iPhone (broadcast extensions don't work in Simulator).

## 7. Full round-trip

```bash
# Pull encrypted files from Firebase -> decrypt -> data/incoming/{participant}/
mirror ingest pull --bucket YOUR_PROJECT.appspot.com

# Process all decrypted recordings
mirror ingest batch

# Analyze
mirror analyze profile -p participant_id
```
