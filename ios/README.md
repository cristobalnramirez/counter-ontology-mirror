# iOS Screen Recording Automation

## Overview

This guide creates an iOS Shortcut automation that automatically starts recording your screen when you open Instagram (or TikTok) and stops when you close it.

No app needed. No jailbreak. Uses built-in iOS features.

## Prerequisites

- iPhone running iOS 16+ (iOS 17+ recommended)
- Shortcuts app installed (comes with iOS)
- Screen Recording enabled in Control Center

## Setup: Auto-Record on Instagram Open

### Automation 1: Start Recording

1. Open **Shortcuts** app
2. Tap **Automation** tab (bottom)
3. Tap **+** → **New Automation**
4. Scroll down and select **App**
5. Tap **Choose** → search for **Instagram** → select it
6. Ensure **Is Opened** is checked
7. Set to **Run Immediately** (toggle off "Ask Before Running")
8. Tap **Next**
9. Tap **Add Action**
10. Search for **"Record Screen"**
11. Select **Start Recording Screen**
12. Tap **Done**

### Automation 2: Stop Recording

1. Tap **+** → **New Automation** again
2. Select **App** → **Instagram** → check **Is Closed**
3. Set to **Run Immediately**
4. Tap **Next**
5. Add Action: search for **"Record Screen"** → select **Stop Recording Screen**
6. (Optional) Add Action: **Save to Photo Album** → choose a specific album (e.g., "Mirror Sessions")
7. Tap **Done**

### For TikTok

Repeat both automations above but select **TikTok** instead of Instagram. You can have automations for multiple apps simultaneously.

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

The recording does NOT capture:
- Audio (by default — don't enable microphone)
- Other people's screens
- Anything not on your screen

### Privacy Reminder

This recording is YOUR data, on YOUR device. No one has access to it unless you give it to them. The Mirror tool processes it locally and only extracts structured data (content categories, timing). Raw video stays on your device (encrypted or deleted after processing).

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

**Automation doesn't trigger:**
- Check that the automation is enabled (not paused)
- Check that "Run Immediately" is set (not "Ask Before Running")
- Restart the Shortcuts app
- Some iOS versions require the phone to be unlocked for automations to fire

**Recording doesn't start:**
- Ensure Screen Recording is enabled in Settings → Control Center
- Try manually starting a recording to verify it works
- Check available storage (Settings → General → iPhone Storage)

**Recording is too large:**
- Lower screen brightness (slightly reduces file size)
- Record shorter sessions (5-10 minutes is plenty)
- Transfer and delete promptly

**Scene detection misses reels:**
- Try lowering the threshold: `mirror ingest video recording.mp4 --threshold 20`
- Ensure the recording is in good quality (default iOS quality is fine)
- Very slow scrolling may not trigger scene change detection — scroll at a normal pace

## Advanced: Multiple Platforms

You can set up automations for multiple apps:
- Instagram → starts recording
- TikTok → starts recording
- YouTube → starts recording

Each app gets its own pair of automations (open → start, close → stop).

**Note:** If you switch directly from Instagram to TikTok without going to the home screen, the "Is Closed" automation for Instagram may not fire. Best practice: close one app before opening another.

## What Comes Next

After you have a few recordings processed:

```bash
# Generate your algorithmic profile
mirror analyze profile

# See the dashboard
mirror dashboard
```

Then we break it.
