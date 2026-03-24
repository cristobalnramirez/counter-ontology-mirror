# Build: MirrorLite — Personal Scroll Capture for iOS

## What This Is

A minimal iOS app for personal use that automates the Counter-Ontology Mirror's data collection workflow. One user (me), one device, two weeks of daily scroll sessions flowing into the Mirror pipeline with zero friction.

This is NOT MirrorCapture (which already exists with broadcast extension, MRCP v1 hybrid encryption, Firebase upload, and multi-participant infrastructure). This is a stripped-down personal tool. No Firebase. No participant management. No encryption (it's my own data on my own device going to my own machine). Just: record → transfer → ingest.

## The Friction Problem This Solves

Current workflow: open Instagram → remember to start screen recording → scroll → remember to stop recording → find the video in Photos → AirDrop to Mac → navigate to the file → run `mirror ingest video path/to/file.mp4`.

Target workflow: open Instagram → the app handles everything → recordings appear on my Mac ready for ingestion. Or even better: recordings auto-ingest.

## Architecture

### Option A: SwiftUI App + Broadcast Extension (PREFERRED)

A minimal iOS app with a ReplayKit Broadcast Upload Extension. This is the same mechanism MirrorCapture uses but stripped to the bone.

**App features (just these, nothing else):**
1. Start/stop capture toggle (big button, single screen)
2. Session list showing captured recordings with timestamp + duration
3. Share sheet for individual recordings (AirDrop, Files, etc.)
4. Auto-transfer to Mac via one of: local network share, shared iCloud Drive folder, or simple HTTP upload to a local server on the Mac
5. Settings: capture quality (720p default — 1080p is overkill for CLIP classification and wastes storage), auto-start on Instagram launch (if feasible via Shortcuts integration)

**Broadcast Upload Extension:**
- ReplayKit RPBroadcastSampleHandler subclass
- Receives screen frames + audio samples
- Writes to a temporary mp4 file in the app group container
- When broadcast ends: moves the completed mp4 to the session archive
- Captures both video and audio (audio is critical — Whisper transcription and audio mood depend on it)

**Why broadcast extension instead of RPScreenRecorder.shared:**
- RPScreenRecorder requires the app to be in foreground. Useless — I need to record while Instagram is in foreground.
- Broadcast extension runs as a separate process, captures any app's screen.
- The system-level screen recording indicator (orange dot / pill) is visible. This is correct — even self-surveillance should be visible.

### Option B: iOS Shortcuts Automation + Companion App

If the broadcast extension proves too heavy for this scope:

1. iOS Shortcut: "When Instagram Opens" → Start Screen Recording → Wait → Stop → Save to specific folder
2. Companion SwiftUI app that watches that folder, lists sessions, and handles transfer to Mac

**Limitation:** Shortcuts screen recording has no audio capture on some iOS versions. Verify on iOS 17+/18+. If no audio, Option A is mandatory (Whisper and audio mood need the audio track).

### Transfer to Mac

Three tiers, implement whichever is simplest:

**Tier 1 (simplest, BUILD THIS): Shared iCloud Drive folder**
- App saves recordings to an iCloud Drive folder (e.g., `iCloud Drive/Mirror/inbox/`)
- Mac has a file watcher (Python, `watchdog` library) on that folder
- When a new mp4 appears: auto-run `mirror ingest video <path> --enrich-all --annotate`
- Latency: iCloud sync takes 30s-2min depending on file size and network
- No code needed on the iOS side beyond saving to the right folder
- **Sync stall handling:** If a recording hasn't synced after 5 minutes (check by querying iCloud file's `NSMetadataUbiquitousItemIsUploadedKey`), surface a banner in the app: "Recording not yet synced. [AirDrop to Mac]" — one tap opens the share sheet with the file pre-selected. Campus WiFi is flaky. Don't let a stalled sync block the pipeline.

**Tier 2: Local network HTTP transfer — DO NOT BUILD YET.**
- Spec exists in case iCloud proves unreliable over the two-week pilot.
- If iCloud actually fails repeatedly, then build `mirror/tools/receive_server.py`.
- Until then, the AirDrop fallback from the sync stall indicator is sufficient.

**Recommendation:** Build Tier 1 (iCloud Drive) with the AirDrop fallback nudge. That's it. Don't over-engineer the transfer path for a solo pilot.

### Auto-Ingest Watcher (Mac side)

```python
# mirror/tools/inbox_watcher.py
# Watches a designated folder for new .mp4/.mov files
# When detected: runs mirror ingest video <path> --enrich-all --annotate
# Uses watchdog library (pip install watchdog)
# Moves processed files to an archive folder
# Logs to Rich console

# CLI entry point:
# mirror watch --inbox ~/mirror-inbox/
# mirror watch --inbox ~/Library/Mobile Documents/com~apple~CloudDocs/Mirror/inbox/
```

This closes the loop: record on phone → file appears on Mac → auto-ingest → enrichment runs → annotation runs → session appears in dashboard with both data and interpretive readings. Zero manual steps after the initial recording.

## What to Build

### iOS Side (Xcode project)

```
MirrorLite/
  MirrorLite/
    MirrorLiteApp.swift          # App entry point
    ContentView.swift            # Single screen: start/stop + session list
    SessionManager.swift         # Manages recorded sessions (list, delete, share, transfer)
    TransferManager.swift        # Handles iCloud Drive save / HTTP upload
    Models/
      Session.swift              # Session model: id, timestamp, duration, fileURL, transferred
    Info.plist
  MirrorLiteBroadcast/
    SampleHandler.swift          # RPBroadcastSampleHandler — the actual recorder
    Info.plist
  MirrorLite.entitlements        # App Groups (shared container between app + extension)
```

**Key implementation details:**

1. **App Group container:** Both the main app and the broadcast extension need access to the same file storage. Use an App Group (e.g., `group.com.mirror.lite`). The broadcast extension writes the mp4 here; the main app reads from here.

2. **Video encoding in the broadcast extension:**
   - Receive `CMSampleBuffer` frames in `processSampleBuffer(_:with:)`
   - Use `AVAssetWriter` to encode to H.264 mp4
   - Target resolution: 720p (scale down from device resolution — saves storage, sufficient for CLIP)
   - Target framerate: 10 fps for video track (scene detection needs to catch reel-to-reel transitions reliably — a swipe takes ~300ms, so at 5fps you get one frame per 200ms and might land mid-blur. 10fps guarantees at least 3 frames per transition, giving OpenCV clean boundaries to detect. You can always drop frames in processing; you can't recover frames you never captured.)
   - Audio track: full quality (Whisper needs clear audio)
   - Estimated file size: ~25MB per 5 minutes at 720p/10fps with audio. Two weeks of daily 10-minute sessions ≈ 350MB total. Trivial.

3. **Session boundary detection:** 
   - The broadcast starts when I tap "Start Broadcast" in Control Center (or via the in-app picker)
   - It ends when I tap the red status bar and confirm, or when I stop it from the app
   - Each broadcast = one session = one mp4 file
   - Filename format: `mirror_session_{ISO_TIMESTAMP}.mp4`

4. **UI (ContentView.swift):**
   - Dark theme. Minimal. One screen.
   - Top: "Mirror" title + recording status indicator
   - Middle: Large start/stop button (RPSystemBroadcastPickerView wrapper — this is the standard system UI for starting a broadcast)
   - Bottom: List of recorded sessions with: date, duration, file size, transfer status (pending/uploaded/ingested)
   - Swipe to delete sessions
   - Tap to preview (AVPlayerViewController)
   - Share button per session (UIActivityViewController — for AirDrop fallback)

5. **Transfer (TransferManager.swift):**
   - On session complete: copy mp4 to iCloud Drive folder (if iCloud available)
   - If iCloud unavailable: queue for HTTP upload to local Mac server
   - If neither available: hold locally, show "pending transfer" badge
   - Transfer happens in background (BGTaskScheduler for deferred upload)

6. **No encryption.** This is personal use on my own device. The full MirrorCapture encryption (MRCP v1, NaCl sealed box) is for the multi-participant research phase. Don't build what isn't needed yet.

7. **No Firebase.** Same reason. Local storage + iCloud Drive + optional HTTP transfer.

8. **No participant management.** One user. Hardcoded. No accounts, no onboarding, no consent flows.

### Mac Side (Python, part of Mirror codebase)

```python
# mirror/tools/inbox_watcher.py — ~100 lines
# 
# Watches a folder for new video files.
# On new file detected:
#   1. Wait for file to finish writing (check file size stability over 2s)
#   2. Run: mirror ingest video <path> --enrich-all
#   3. Run: mirror interpret annotate --session <new_session_id> --model <configured_model>
#      (default ON — the full pipeline from day one. If interpret module isn't
#       built yet or annotation fails, log warning and continue. The session
#       is still ingested and enriched; annotation backfills later with
#       `mirror interpret annotate --all`)
#   4. Move processed file to archive folder
#   5. Print Rich summary: "Session ingested: 47 reels, 5:23 duration, 47 annotations"
#
# Dependencies: watchdog (add to pyproject.toml optional group)
# CLI: mirror watch --inbox <path> [--archive <path>] [--no-annotate] [--model ollama:llama3.1:70b]
#
# Note: --annotate is ON by default. Use --no-annotate to skip.
# The whole point is the full loop: recording lands → enrich → annotate → dashboard.
```

```python
# mirror/tools/receive_server.py — DO NOT BUILD YET
# 
# Tier 2 fallback. Only build if iCloud Drive proves unreliable during pilot.
# Simple HTTP POST endpoint that accepts mp4 uploads.
# Saves to inbox folder. inbox_watcher handles the rest.
# 
# Future usage: mirror serve --port 8787
# iOS app would upload to: http://<mac-ip>:8787/upload
```

## Constraints

- **iOS 17+ minimum.** Don't support older versions. ReplayKit Broadcast Upload Extension is stable on 17+.
- **Swift 5.9+ / SwiftUI.** No UIKit unless SwiftUI can't do something (the broadcast picker view needs a UIViewRepresentable wrapper — that's fine).
- **No third-party iOS dependencies.** ReplayKit, AVFoundation, CloudKit/FileManager for iCloud — all system frameworks. Keep the dependency count at zero.
- **The broadcast extension has strict memory limits (~50MB).** Don't accumulate frames in memory. Write to disk continuously via AVAssetWriter. Flush regularly.
- **The broadcast extension can be killed by the system at any time.** Handle `broadcastFinished()` gracefully — finalize the AVAssetWriter, save whatever was captured. A partial recording is better than a crashed recording.
- **Test on a physical device.** ReplayKit broadcast extensions do not work in the iOS Simulator. You need to run on an actual iPhone.
- **The app itself will be visible in Control Center's broadcast picker as "MirrorLite."** This is how iOS broadcast extensions work — the user selects which app receives the broadcast.

## What Success Looks Like

Day 1: App is on my phone via Xcode. I open Instagram, start a broadcast from Control Center, scroll for 5-10 minutes, stop the broadcast. The recording appears in the app's session list. I tap share → AirDrop to my Mac → `mirror ingest video` works on the file.

Day 3: iCloud Drive transfer is working. Recordings auto-appear on my Mac. `mirror watch` auto-ingests them, runs enrichment, and runs annotation (if the interpret module is ready — if not, enrichment alone is fine, annotations backfill later). I open `mirror dashboard` and see sessions accumulating.

Day 7: I have 7+ sessions. Full pipeline is running: recording → enrich → annotate. Per-reel interpretive readings appear in the dashboard alongside enrichment data. I'm reviewing and correcting annotations, feeding the prompt refinement flywheel. `mirror interpret synthesize` (Module 2, may not be built yet) would produce daily Scroll Diagnostics.

Day 14: Two weeks of daily data. Enough for a coherence baseline, temporal patterns (does my feed shift between weekday and weekend? between 2pm and 2am?), and a longitudinal diagnostic of how the algorithm's model of me evolves over two weeks. Correction flywheel has refined the prompt template at least once. Ready to start recruiting participants for multi-user comparison.

## Deliverables

1. Xcode project: MirrorLite app + MirrorLiteBroadcast extension
2. `mirror/tools/inbox_watcher.py` — auto-ingest file watcher (annotate ON by default)
3. CLI additions: `mirror watch` command group
4. Updated pyproject.toml: watchdog in optional `[tools]` dependency group
5. README section: "Personal Data Collection Setup"

## NOT in Scope

- Multi-participant anything (that's MirrorCapture)
- Encryption (personal device, personal data)
- Firebase / cloud storage
- HTTP receive server (Tier 2 — build only if iCloud fails during pilot)
- App Store submission
- Android support
- Automatic Instagram detection (requires accessibility APIs or VPN tricks that Apple would reject — just use the manual broadcast start from Control Center, or wire it to an iOS Shortcut for semi-automation)
