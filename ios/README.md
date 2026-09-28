# iOS Screen Recording for Mirror

## Overview

Record your Instagram scrolling with iOS's built-in screen recorder, send it to Mirror, and
let the laptop do the rest. For the full phone-to-Windows setup, see
[`PHONE_TO_WINDOWS.md`](PHONE_TO_WINDOWS.md).

No app needed. No jailbreak. Uses built-in iOS features.

**Recording starts by hand.** iOS does not expose screen recording to Shortcuts or to
automations, so nothing can start or stop it for you (Siri also sends you to Control Center).
What Shortcuts can do is remind you when Instagram opens and move the finished recording to
Mirror: see [`SHORTCUTS.md`](SHORTCUTS.md).

## Prerequisites

- iPhone running iOS 17+
- Shortcuts app (comes with iOS)
- Screen Recording added to Control Center (Settings → Control Center)

## Recording a session

1. Turn on Do Not Disturb or your scrolling Focus.
2. Open Control Center → tap **Screen Recording** → wait for the 3-second countdown.
3. Open Instagram and scroll.
4. Stop: tap the red indicator at the top of the screen → **Stop**.
5. Run the **Send to Mirror** shortcut (Shortcut 2 in `SHORTCUTS.md`).

The **Mirror Remind** automation (Shortcut 1) shows a notification each time Instagram opens,
so you don't forget step 2. It cannot start the recording itself.

## Important Notes

### Do Not Disturb

**Enable Do Not Disturb before scrolling.** Screen recording captures everything — including incoming notifications, text messages, and other alerts. DND prevents these from appearing in your recording.

Quick enable: Control Center → Focus → Do Not Disturb

### Recording Indicator

A red/orange pill or bar appears at the top of your screen while recording. This is iOS's built-in indicator. You cannot disable it. This is a good thing — you always know when you're recording.

### Storage

Screen recordings are large: roughly 20-50 MB per minute at default quality. A 15-minute session = 300-750 MB.

Manage storage by:
- Transferring recordings to your computer promptly
- Deleting recordings from Photos after processing
- Keeping a dedicated album and clearing it regularly

### What Gets Captured

The recording captures your **entire screen**, including:
- The Instagram feed (this is what we want)
- Navigation bars
- Status bar (time, battery, signal)
- Any notifications that appear (use DND!)
- Any apps you switch to (stay in Instagram during sessions)

App sound is recorded (keep Instagram's sound on: transcripts and audio mood need it).
The microphone is off unless you turn it on: long-press Screen Recording in Control Center to
check. Leave it off.

The recording does NOT capture:
- Other people's screens
- Anything not on your screen

### Privacy Reminder

This recording is YOUR data, on YOUR device. No one has access to it unless you give it to them. Mirror processes it locally and keeps thumbnails, embeddings, and text. With `mirror watch`, the raw video is deleted once processing succeeds. Deleted videos stay in Photos' Recently Deleted album for 30 days: empty it to discard them for real.

## Transferring Recordings to Computer

### AirDrop (iPhone → Mac)

1. Open Photos → find the recording
2. Tap Share → AirDrop → select your Mac
3. Accept on Mac

### Cable (iPhone → Windows)

1. Connect iPhone to PC with Lightning/USB-C cable
2. Unlock iPhone, tap "Trust This Computer"
3. Open File Explorer → iPhone → Internal Storage → DCIM
4. Find the recording (sorted by date, most recent at bottom)
5. Copy to your computer

### Files App (Any)

1. Open Photos → find the recording
2. Tap Share → Save to Files → choose iCloud Drive (or another location)
3. On your computer, access the same cloud storage and download

## Troubleshooting

**Reminder notification doesn't appear:**
- Check that the automation is enabled and set to Run Immediately
- Some iOS versions require the phone to be unlocked for automations to fire

**Recording doesn't start:**
- Ensure Screen Recording is in Control Center (Settings → Control Center)
- Check available storage (Settings → General → iPhone Storage)

**Recording is too large:**
- Lower screen brightness (slightly reduces file size)
- Record shorter sessions (5-10 minutes is plenty)
- Transfer and delete promptly

**Scene detection misses reels:**
- Try lowering the threshold: `mirror ingest video recording.mp4 --threshold 20`
- Ensure the recording is in good quality (default iOS quality is fine)
- Very slow scrolling may not trigger scene change detection — scroll at a normal pace

## Other platforms

The same flow works for TikTok or YouTube Shorts: start the recording, open the app, scroll,
stop, send. Add a reminder automation per app if you want one.

## What Comes Next

After you have a few recordings processed:

```bash
# Cluster reels across sessions into visual waves
mirror waves compute -p me

# See the dashboard (Waves page)
mirror dashboard
```

Then we break it.
