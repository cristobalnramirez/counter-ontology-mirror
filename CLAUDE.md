# Counter-Ontology Mirror

Map your algorithmic citizenship. Then destroy it.

## Quick reference

```bash
pip install -e .          # installs `mirror` CLI
pip install -e ".[all-enrichments,interpret,tools]"  # full install
mirror --help             # all commands
```

## Architecture

Two data collection paths:

### Local path (original)
Screen recording on participant device → transfer .mp4 via cable/AirDrop → `mirror ingest video recording.mp4 -p participant`

Keys: base64-encoded via `crypto/keys.py`. Encryption: NaCl SealedBox (whole-file, in-memory).

### Remote path (MirrorCapture iOS app)
Friend installs MirrorCapture → screen records via broadcast extension → app encrypts with MRCP v1 hybrid format → uploads to Firebase Storage → researcher pulls with `mirror ingest pull`

Keys: hex-encoded via `crypto/decrypt_stream.py keygen`. Encryption: sealed box wraps random symmetric key, xchacha20poly1305 secretstream in 64KB chunks (flat memory).

### MRCP v1 file format

```
[4B] "MRCP"  [1B] 0x01  [4B] sealed_key_len (BE)
[NB] sealed_box(symmetric_key)
[24B] xchacha20poly1305 stream header
[...] encrypted 64KB chunks (last tagged FINAL)
```

## Key paths

```
crypto/
  keys.py              — Keypair generation + SealedBox encrypt/decrypt (base64, local path)
  streaming.py         — In-memory decrypt-process pipeline + MRCP v1 streaming encrypt/decrypt
  decrypt_stream.py    — MRCP v1 standalone CLI (keygen, decrypt) for iOS flow

mirror/
  cli.py               — Click CLI entry point (large file — append to relevant command group)
  ingest/
    video.py           — Scene detection + CLIP classification pipeline
    comment_sheet.py   — Pixel test for an open comment sheet; keeps thumbnails off it
    browser.py         — MirrorGlass ZIP/folder/JSON -> DB (account handles salted-hashed)
    pull.py            — Firebase pull + MRCP v1 decrypt → data/incoming/
    instagram.py       — Instagram data export parser
    youtube.py         — YouTube Takeout parser
    music.py           — Apple Music / Spotify parser
  enrich/
    __init__.py        — Enrichment orchestrator (416 lines, phased execution)
    transcribe.py      — Whisper voice-to-text
    ocr.py             — On-screen text extraction
    audio_id.py        — Audio fingerprinting + song ID
    engagement_ocr.py  — Like count extraction
    ad_detect.py       — Sponsored content detection
    aesthetics.py      — Color palette + visual aesthetic analysis
    audio_mood.py      — librosa-based mood classification
    audio_utils.py     — Shared audio extraction (ensure_session_audio)
    ui_zones.py        — UI exclusion zone definitions
    text_clip.py       — CLIP text embeddings of OCR/transcript/caption (reel_text_clip)
    comments.py        — Read comments off the comment sheet as text only (reel_comments)
    discourse.py       — Multilingual full-length text embeddings per source (reel_discourse)
    color_utils.py     — Color naming utilities
    config/
      ui_zones.yaml    — Device-specific UI regions
      ad_strings.yaml  — Sponsored content labels (10 languages)
  interpret/
    annotate.py        — Per-reel LLM critical readings (BUILT, 130/130 tests)
    correct.py         — Annotation review + correction CLI (BUILT)
    synthesize.py      — Session-level Scroll Diagnostics (NOT YET BUILT)
  analyze/
    profile.py         — Algorithmic profile generation
    classify.py        — Session classification
    coherence.py       — Coherence score (currently single-dim HHI)
    compare.py         — Cross-participant comparison
    waves.py           — Visual waves: cross-session clusters of fused image+text CLIP vectors
    discourse.py       — Discourse waves: clusters of what reels say; "no words" row (-2)
  tools/
    inbox_watcher.py   — Auto-ingest from the iCloud inbox: phone videos (ingest -> enrich ->
                         text-clip -> delete video) and MirrorGlass exports
  db/
    models.py          — SQLite models + all CRUD functions
    migrate.py         — Idempotent migration runner (15+ tables)
  dashboard/
    app.py             — Streamlit dashboard
    waves_view.py      — Waves page: both layers, wave inspector, look x message crosstab
  utils/
    vision.py          — CLIP inference (lazy-loaded singleton)
    embeddings.py      — Sentence transformers (lazy-loaded singleton)
    clustering.py      — UMAP + HDBSCAN

ios/
  README.md            — Built-in screen recording guide (recording starts from Control Center;
                         iOS cannot start it from Shortcuts)
  SHORTCUTS.md         — Reminder automation + "Send to Mirror" shortcut
  PHONE_TO_WINDOWS.md  — Phone -> iCloud for Windows -> mirror watch setup
  MirrorCapture/       — Full iOS app for remote collection via Firebase
    SETUP.md           — Xcode setup walkthrough
  MirrorLite/          — Personal capture app (BEING BUILT)

mirror-glass/            — Chrome/Brave extension for DOM-based scroll capture
  content/               — Content scripts (observer, instagram parser, engagement, screenshot)
  capture/               — Tab capture fallback (MediaRecorder → webm)
  popup/                 — Extension popup UI
  background.js          — MV3 service worker

data/
  keys/                — Encryption keypairs (never commit private keys)
  incoming/            — Decrypted .mp4s staged for processing
  sessions/            — Processed session JSON
  frames/              — Extracted thumbnails
  profiles/            — Generated algorithmic profiles
```

## Common workflows

```bash
# Process user 2's recordings (after pull or manual transfer)
mirror ingest pull --bucket project.appspot.com   # remote path
mirror ingest batch -p user2                      # or: mirror ingest batch (all)
mirror analyze profile -p user2

# Single video with full enrichment
mirror ingest video recording.mp4 -p user2 --enrich-all

# Enrichment on existing sessions
mirror enrich run --all --features all
mirror enrich status

# Annotation (interpretive readings)
mirror interpret annotate --session <id>
mirror interpret annotate --all
mirror interpret review --session <id>

# Laptop scrolling: MirrorGlass export (the ZIP ingests directly)
mirror ingest browser mirror_<id>.zip -p me

# Phone scrolling: watch the iCloud inbox (Windows default: iCloudDrive/Mirror/inbox)
mirror watch -p me                 # --keep-video to keep raw recordings, --annotate to annotate

# Waves across every session and source (visual + discourse)
mirror waves compute -p me                  # --layer visual|discourse|all
mirror waves list -p me --layer discourse
mirror enrich discourse -p me               # re-embed what reels say (watcher does this)
mirror enrich comments --session <id>       # read opened comment sheets (needs the video)
mirror waves rename RUN_ID WAVE_ID "name"
mirror enrich text-clip --session <id>   # embed OCR/transcript text (the watcher does this)

# Re-classify from existing thumbnails (when video is gone)
mirror ingest reclassify data/frames/session_name/ -p user2

# Generate keypair for iOS flow
mirror setup keygen

# Audit what data exists
mirror audit

# Dashboard
mirror dashboard
```

## Conventions — FOLLOW THESE STRICTLY

### One code path, two entry points
Every feature has a core function (e.g., `transcribe_session()`) called by both:
- The `mirror ingest video --flag` convenience entry point
- The `mirror enrich <feature>` standalone entry point

Never duplicate logic across entry points.

### Separate enrichment tables
Enrichment data goes in its own table (e.g., `reel_transcripts`, `reel_ocr`, `reel_audio_mood`). NEVER use ALTER TABLE on the core `reels` table. CREATE TABLE IF NOT EXISTS for idempotent migrations.

### DB access pattern
```python
def add_reel_X(db, reel_id, **data) -> int       # returns row id
def get_reel_X(db, reel_id) -> Optional[dict]     # returns row or None
def get_session_Xs(db, session_id) -> list[dict]   # all rows for session's reels
def get_participant_Xs(db, participant_id) -> list[dict]
```
All CRUD functions in `mirror/db/models.py`. Update `wipe_all()` and `get_audit_summary()` for every new table.

### Lazy-loaded singletons for heavy models
```python
_whisper_model = None
def _load_whisper(model_size="base"):
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(model_size)
    return _whisper_model
```
Same pattern in `vision.py` (CLIP) and `embeddings.py` (sentence-transformers). Never load at import time.

### Shared resource management
Audio extraction: ONCE via `enrich/audio_utils.py:ensure_session_audio()`. easyocr Reader: ONCE, passed as parameter by orchestrator. The orchestrator manages shared resources — don't trust individual modules to check.

### Memory management between phases
Explicit `del` + `gc.collect()` between enrichment phases. Phase 1: Audio (Whisper, fingerprint, mood) → Phase 2: OCR (text, engagement, ads) → Phase 3: Vision (aesthetics). Cannot hold all models simultaneously on 8GB RAM.

### Profile integration
`analyze/profile.py` auto-incorporates enrichment data if rows exist. Skip gracefully if absent. Enrichment does NOT auto-trigger profile regeneration — print a reminder instead.

### CLI patterns
- Click framework, `mirror` entry point
- Rich console for all terminal output
- `--force` flag to re-process existing data
- Error isolation: one reel failing doesn't crash the session

### Config
Extend existing config files. Do NOT create parallel config systems.

### Dependencies
Heavy deps in optional groups in pyproject.toml:
```toml
transcribe = ["faster-whisper>=1.0"]
ocr = ["easyocr>=1.7"]
audio = ["pyacoustid>=1.3"]
audio-mood = ["librosa>=0.10"]
interpret = ["jinja2>=3.1", "requests>=2.31"]
tools = ["watchdog>=4.0"]
```

### Platform compatibility
macOS (Apple Silicon), Linux, Windows. `pathlib.Path` for all paths. `subprocess.run()` with list-of-args, never `shell=True`.

### Privacy by architecture
- No network calls without explicit opt-in flag
- API calls require confirmation: "This will send [data type] to [provider]'s API. Proceed? [y/N]"
- `mirror wipe` deletes everything. One command. No nagging.
- No accounts. No cloud sync. No telemetry. No analytics.

## Enrichment modules (all built, 130/130 tests including interpret)

| # | Module | File | Dep Group |
|---|--------|------|-----------|
| 1 | Whisper transcription | `enrich/transcribe.py` | `[transcribe]` |
| 2 | OCR text overlays | `enrich/ocr.py` | `[ocr]` |
| 3 | Audio fingerprinting | `enrich/audio_id.py` | `[audio]` |
| 4 | Engagement OCR | `enrich/engagement_ocr.py` | `[ocr]` |
| 5 | Ad detection | `enrich/ad_detect.py` | `[ocr]` |
| 6 | Visual aesthetics | `enrich/aesthetics.py` | (core deps) |
| 7 | Audio mood | `enrich/audio_mood.py` | `[audio-mood]` |

Killed features: hashtags (captions collapsed during scroll), faces (low value over CLIP), freshness (timestamps hidden during scroll).

## Current build status

### Complete
- Phase 1 MVP (32 files, full pipeline)
- 7 enrichment modules + orchestrator (110/110 tests)
- Interpretive engine — `mirror/interpret/annotate.py` + `correct.py` (130/130 tests)
- MirrorGlass browser extension — 19 files, DOM instrumentation + tab capture fallback
- Dual encryption (SealedBox + MRCP v1)
- MirrorCapture iOS app (remote collection)
- Migration runner (15+ tables)
- Tabbed dashboard (5 tabs)
- MirrorLite iOS app — built, awaiting Xcode deploy on friend's Mac
- `mirror/tools/inbox_watcher.py` — auto-ingest file watcher
- Visual waves MVP (branch `visual-waves-mvp`): `mirror ingest browser`, `mirror waves`,
  dashboard Waves page, phone path through iCloud for Windows. Decisions and departures
  from the spec: `docs/DECISIONS.md`. Phone setup: `ios/PHONE_TO_WINDOWS.md`

- Discourse layer + comments (same branch): `reel_discourse`, `reel_comments`,
  `mirror waves compute --layer`, dashboard layer toggle and crosstab. See `docs/DECISIONS.md`

### Privacy rules added with waves
- Never store a plaintext account handle: `reel_dom.account_hash` is a salted sha256
  (salt in `data/keys/account_salt`); scrub `@mentions` from any stored text
- Mirror never reads from or writes to Zeitgeist/figuralism data
- Raw phone video is deleted after successful processing (only then)
- Comments are stored as text only: no commenter handles, avatars, or frames of the
  comment list; a thumbnail that turns out to show the comment list is deleted

### Not yet built
- Contrastive learning pipeline (Phase 2.5) — InfoNCE loss, needs multi-user data
- Multi-dimensional coherence score — currently single-axis HHI
- `mirror/interpret/synthesize.py` — session-level Scroll Diagnostics
- Shock generator (Phase 3)
