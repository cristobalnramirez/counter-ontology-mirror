# Data Collection Guide

## Overview

Mirror collects data from two sources:
1. **Screen recordings** of your social media scrolling sessions
2. **Platform data exports** that you download from your account settings

Both methods give you the data. Mirror processes it locally.

## Method 1: Screen Recording

### What to Record

Record your screen while scrolling through Instagram Reels, TikTok, YouTube Shorts, or any algorithmic feed.

### How to Record

#### On iPhone

1. Open **Settings → Control Center**
2. Add **Screen Recording** to included controls (if not already there)
3. Open Control Center (swipe down from top-right on Face ID iPhones)
4. Long-press the **Screen Recording** button
5. Tap **Start Recording**
6. Open Instagram (or TikTok, etc.)
7. Scroll normally for 5-15 minutes
8. Stop recording (tap the red status bar, or open Control Center and tap the button)
9. Recording saves to Photos

**Tips:**
- Enable **Do Not Disturb** before recording. Notifications will appear in the recording otherwise.
- Don't switch apps during recording — stay in the feed.
- Scroll at your normal pace. Don't try to be "interesting." The point is to capture authentic behavior.

#### On Android

1. Swipe down from the top of the screen twice to open Quick Settings
2. Tap **Screen Recorder** (add it from the edit panel if not visible)
3. Start recording
4. Open your social media app and scroll normally
5. Stop recording from the notification panel

#### On Desktop (Instagram Web, YouTube)

Use OBS Studio or any screen recorder:
1. Open the browser with the social media feed
2. Start recording (window capture or full screen)
3. Scroll normally
4. Stop recording

### Transferring to Your Computer

- **iPhone → Mac**: AirDrop, or connect via cable and import from Photos
- **iPhone → Windows**: Connect via cable, open the phone in File Explorer, find the recording in DCIM
- **Android → Computer**: Connect via cable, transfer from the screen recordings folder
- **Any → Any**: Upload to a personal cloud drive, then download. (The file only touches your own accounts.)

### Processing the Recording

```bash
mirror ingest video path/to/recording.mp4
```

Options:
- `--participant cris` — tag with your participant ID
- `--threshold 25` — lower = more sensitive scene detection (try this if reels aren't being detected)
- `--no-thumbnails` — skip saving thumbnail images
- `--no-embeddings` — skip CLIP embeddings (much faster, but no clustering)

## Method 2: Platform Data Exports

### YouTube (Google Takeout)

1. Go to [takeout.google.com](https://takeout.google.com)
2. Click "Deselect all"
3. Select only **YouTube and YouTube Music**
4. Click "Next step"
5. Choose export format: **JSON** (not HTML)
6. Request export
7. Download when ready (you'll get an email)
8. Unzip the archive

```bash
mirror ingest youtube ~/Downloads/Takeout/
```

### Instagram

1. Open Instagram → Settings → Your Activity → Download Your Information
2. Or go to [accountscenter.instagram.com](https://accountscenter.instagram.com) → Your information and permissions → Download your information
3. Select your account
4. Choose **JSON** format
5. Request download
6. Download when ready (can take up to 48 hours)
7. Unzip the archive

```bash
mirror ingest instagram ~/Downloads/instagram_export/
```

### Spotify

1. Go to [spotify.com/account/privacy](https://www.spotify.com/account/privacy/)
2. Scroll to "Download your data"
3. Request **Extended streaming history** (the basic one is too limited)
4. Wait for email (can take up to 30 days for extended history)
5. Download and unzip

```bash
mirror ingest music ~/Downloads/spotify_data/ --platform spotify
```

### Apple Music

1. Go to [privacy.apple.com](https://privacy.apple.com)
2. Sign in
3. Request "A copy of your data"
4. Select "Apple Media Services information"
5. Download when ready
6. Unzip

```bash
mirror ingest music ~/Downloads/apple_media_services/ --platform apple
```

## Session Quality

**Good sessions:**
- 5-15 minutes of continuous scrolling
- Single app, single feed (don't switch between Reels and Stories)
- Normal behavior (don't try to game it)
- Do Not Disturb enabled
- Consistent lighting (helps with scene detection)

**Bad sessions:**
- Switching between apps constantly
- Very short (< 2 minutes)
- Lots of notifications popping up
- Pausing to read long captions (this is fine behaviorally but may confuse scene detection)

## How Much Data Do You Need?

**Minimum for a basic profile:**
- 3-5 screen recording sessions (10+ minutes each), OR
- One platform data export with 100+ items

**For a reliable profile:**
- 10+ sessions over 2+ weeks
- Multiple data sources (video + at least one export)
- Sessions at different times of day

**For shock therapy measurement:**
- Pre-shock baseline: 5+ sessions
- Post-shock: 5+ sessions after executing shock recommendations
- Same time of day if possible

## After Collection

```bash
# View what you've collected
mirror audit

# Generate your profile
mirror analyze profile

# Launch the dashboard
mirror dashboard
```
