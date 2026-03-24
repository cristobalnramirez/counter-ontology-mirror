# Participant Setup Guide

Welcome. This guide walks you through setting up Mirror on your device so you can see what Instagram's algorithm thinks of you.

**Time needed:** 5-10 minutes for setup. Then 5-15 minutes per recording session.

## What You're Signing Up For

- You'll record your screen while scrolling Instagram (or TikTok, YouTube Shorts)
- The recording gets processed **on your device** into structured data (content categories, how long you watched each reel)
- No one sees the raw video except you
- The researcher receives only: content tags ("dance", "comedy", "politics"), how long you watched each reel, and mathematical embeddings
- **No images, audio, post text, or usernames are shared**
- You can delete all your data at any time with one command

If you want the full privacy details: read [PRIVACY.md](PRIVACY.md) and [ETHICS.md](ETHICS.md).

## Step 1: Install Python

You need Python 3.10 or newer.

**Mac:**
```bash
brew install python@3.12
```

**Windows:**
Download from [python.org](https://www.python.org/downloads/). Check "Add to PATH" during install.

**Verify:**
```bash
python --version
# Should show 3.10 or higher
```

## Step 2: Install Mirror

```bash
# Get the code
git clone <repo-url>
cd counter-ontology-mirror

# Create a virtual environment
python -m venv .venv

# Activate it
# Mac/Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

# Install
pip install -e .
```

This will take a few minutes (it downloads the CLIP model and other dependencies).

## Step 3: Set Up Your Profile

```bash
mirror setup participant
```

It will ask for:
- **Participant ID**: A short identifier (e.g., your first name, a nickname). No spaces.
- **Display name**: Your name as you want it displayed.

This generates your encryption keys:
- **Private key**: KEEP THIS. It stays on your device. Never send it to anyone.
- **Public key**: This can be shared with the researcher.

## Step 4: Set Up iOS Screen Recording Automation

To automatically record when you open Instagram:

### On iPhone

1. Open the **Shortcuts** app
2. Tap the **Automation** tab at the bottom
3. Tap **+** (New Automation)
4. Search for **App** → select it
5. Choose **Instagram** (or TikTok)
6. Select **Is Opened**
7. Set **Run Immediately** (not "Ask Before Running")
8. Tap **Next**
9. Add action: **Start Recording Screen** (search for it)
10. Save

Now do the same for when Instagram closes:

1. New Automation → **App** → **Instagram** → **Is Closed**
2. Run Immediately
3. Add action: **Stop Recording Screen**
4. Add action: **Save to Photo Album** (optional, choose a specific album like "Mirror")
5. Save

**Important:**
- Turn on **Do Not Disturb** before scrolling. Otherwise notifications will appear in the recording.
- The recording captures everything on your screen while Instagram is open.
- You'll see a red indicator while recording. This is normal.

### Without Automation

If you prefer manual control:
1. Open Control Center
2. Start screen recording
3. Open Instagram, scroll for 5-15 minutes
4. Stop recording

## Step 5: Record a Session

1. Enable Do Not Disturb
2. Open Instagram (recording starts automatically if you set up the automation)
3. Scroll through Reels normally for 5-15 minutes
4. Close Instagram (recording stops)
5. Transfer the recording to your computer

### Transferring the Recording

- **AirDrop** (Mac): Share the video from Photos via AirDrop
- **Cable** (Windows): Connect iPhone, open in File Explorer, find the recording in DCIM
- **Files app**: Save to iCloud Drive or another cloud folder, download on computer

## Step 6: Process the Recording

```bash
mirror ingest video path/to/recording.mp4 --participant your_id
```

This takes a few minutes. It will:
1. Detect each reel (scene changes = swipes)
2. Classify each reel's content using AI (runs locally)
3. Measure how long you watched each one
4. Save everything to the database

## Step 7: See Your Profile

After processing a few sessions:

```bash
# Generate your algorithmic profile
mirror analyze profile --participant your_id

# Or launch the visual dashboard
mirror dashboard --participant your_id
```

## Ongoing

Record sessions whenever you scroll. More data = more accurate profile.

```bash
# Check what data exists
mirror audit

# See your updated profile
mirror analyze profile --participant your_id
```

## Deleting Your Data

At any time:

```bash
# Delete all your data from the researcher's machine
mirror wipe --participant your_id
```

Then delete the recordings and encrypted files on your own device. Done. No traces.

## Questions?

Talk to the researcher directly. This is a small study with people who know each other. Ask anything.
