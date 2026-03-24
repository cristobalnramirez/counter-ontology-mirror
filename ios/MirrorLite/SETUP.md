# MirrorLite — Xcode Setup

Personal scroll capture for the Counter-Ontology Mirror pipeline. No Firebase, no encryption, no participants — just record, transfer, ingest.

## 1. Create Xcode Project

1. File → New → Project → **App** (iOS)
2. Product Name: `MirrorLite`
3. Team: your personal team
4. Bundle Identifier: `com.mirror.lite`
5. Interface: SwiftUI, Language: Swift
6. Delete the auto-generated `ContentView.swift` — we have our own

## 2. Add Broadcast Upload Extension

1. File → New → Target → **Broadcast Upload Extension**
2. Product Name: `MirrorLiteBroadcast`
3. When prompted "Activate scheme?", click Activate
4. Delete the auto-generated `SampleHandler.swift` — we have our own

## 3. App Groups

Both targets need the same App Group:

1. **MirrorLite** target → Signing & Capabilities → + App Groups → `group.com.mirror.lite`
2. **MirrorLiteBroadcast** target → same App Group: `group.com.mirror.lite`

## 4. iCloud Capability (Main App Only)

1. MirrorLite target → Signing & Capabilities → + iCloud
2. Check **iCloud Documents**
3. Container: `iCloud.com.mirror.lite`

This enables saving recordings to iCloud Drive for auto-sync to Mac.

## 5. Add Source Files

Copy the Swift source files into the Xcode project:

**MirrorLite target:**
- `MirrorLiteApp.swift`
- `ContentView.swift`
- `SessionManager.swift`
- `TransferManager.swift`
- `Models/AppGroup.swift` ← add to BOTH targets
- `Models/Session.swift`

**MirrorLiteBroadcast target:**
- `SampleHandler.swift`
- `Models/AppGroup.swift` ← must be in both targets (shared App Group definition)

## 6. Build & Run

- **Must use a physical iPhone.** ReplayKit broadcast extensions do not work in the Simulator.
- Minimum deployment: iOS 17.0
- No SPM dependencies needed. Zero third-party packages.

## 7. Usage

1. Build and run on your iPhone via Xcode
2. Open Control Center (swipe down from top-right)
3. Long-press the Screen Recording button
4. Select **MirrorLite** from the broadcast picker list
5. Tap Start Recording → switch to Instagram → scroll
6. When done: tap the orange pill/dot at the top → Stop
7. Open MirrorLite → your session appears in the list
8. Tap "Transfer to Mac" → recording copies to iCloud Drive
9. On Mac: `mirror watch` picks it up and auto-ingests

## Transfer Path

```
iPhone (MirrorLite)
  ↓ iCloud Drive copy
~/Library/Mobile Documents/iCloud~com~mirror~lite/Documents/Mirror/inbox/
  ↓ mirror watch (watchdog)
mirror ingest video → enrich → annotate → dashboard
```

If iCloud stalls (>5 min), the app shows a banner with an AirDrop shortcut.

## File Sizes

At 720p / 10fps / H.264 + AAC audio:
- ~5 MB per minute
- 10-minute session ≈ 50 MB
- Two weeks of daily sessions ≈ 700 MB

## What This Is NOT

- Not MirrorCapture (no Firebase, no encryption, no multi-participant)
- Not for the App Store (personal use, sideloaded via Xcode)
- Not for Android
