# MirrorGlass

Browser extension for the Counter-Ontology Mirror. Captures Instagram scroll sessions from Brave/Chrome.

## Setup

1. Open `brave://extensions` (or `chrome://extensions`)
2. Enable **Developer mode** (toggle in top-right)
3. Click **Load unpacked** → select the `mirror-glass/` folder
4. Enable **Allow in Incognito** on the MirrorGlass extension card

## Usage

1. Open Instagram in Brave (incognito works if enabled above)
2. Click the MirrorGlass extension icon
3. Select mode: **DOM** (structured data) or **Tab Capture** (video)
4. Click **START CAPTURE**
5. Scroll through reels normally
6. Click the extension icon again → **STOP CAPTURE**
7. Download the session from the session list

## Capture Modes

### DOM Instrumentation (default)
Reads Instagram's DOM as you scroll. Extracts per-reel:
- Account username, caption, hashtags
- Like count, comment count (exact, not OCR)
- Audio label, sponsored flag
- Dwell time, scroll velocity, pause events
- Interaction events (like, save, share, comment, profile tap)
- Screenshot per reel (720px JPEG for CLIP classification)

Exports as ZIP: `manifest.json` + `screenshots/` folder.

### Tab Capture (fallback)
Records the tab as video (720p/10fps WebM). Use when DOM instrumentation breaks or for non-Instagram platforms. Exports as `.webm` file — feed into `mirror ingest video`.

## Pipeline Integration

### DOM capture
```bash
# Ingest the ZIP directly (no need to unzip)
mirror ingest browser mirror_<id>.zip -p me

# Then cluster reels across sessions into visual waves
mirror waves compute -p me
```

The ZIP contains `mirror_<id>/manifest.json` and `mirror_<id>/screenshots/reel_001.jpg`, etc.
Each reel in the manifest names its screenshot in `screenshot_file` (null if none was captured).

If ZIP packaging ever fails, the popup shows the error and downloads
`mirror_<id>_NO_SCREENSHOTS.json` instead. That file still ingests, but its reels cannot join
visual waves; fix the problem and re-export.

### Tab capture
```bash
# Convert webm to mp4 if needed
ffmpeg -i mirror_session.webm -c:v libx264 -c:a aac mirror_session.mp4

# Ingest through standard pipeline
mirror ingest video mirror_session.mp4 --enrich-all
```

## Instagram DOM Changes

All selectors live in `content/instagram.js` in the `SELECTORS` object at the top. When Instagram changes their DOM structure, update that one object. Every selector access is wrapped in try-catch — partial data beats a crash.

## Notes

- `"incognito": "spanning"` in manifest.json allows the extension to work in incognito/private windows
- Screenshots use `chrome.tabs.captureVisibleTab()` — requires `activeTab` permission
- Tab capture produces WebM (VP9+Opus). Convert to MP4 for the Mirror pipeline if needed.
- No external network requests. Everything is local.
- JSZip (bundled in `lib/jszip.min.js`) is the only external dependency, needed for ZIP export. It is a UMD build loaded with a plain `<script>` tag in `popup.html` (it sets `self.JSZip`); do not load it with `import()`.
