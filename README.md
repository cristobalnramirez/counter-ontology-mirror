# Counter-Ontology Mirror

**Map your algorithmic citizenship. Then destroy it.**

A local-first, open-source tool that reverse-engineers how recommendation algorithms categorize you — your "algorithmic citizenship" — based on what content you're served and how you engage with it. Then gives you tools to disrupt, confuse, and erode that classification until you become unmappable.

## The Thesis

Instagram, TikTok, YouTube Shorts — they all build an ontological map of you: your interests, your politics, your insecurities, your desires, your purchase intent, your attention patterns. You never see this map. You only see its outputs (the content it serves you).

This tool reverse-engineers the map from those outputs, makes it visible, and then helps you destroy it.

**You're not scraping Instagram. You're watching yourself watch Instagram.**

## How It Works

### Phase 1: Data Collection (current)

Record your screen while you scroll. The tool processes the recording locally:
- Detects reel boundaries (when you swipe)
- Classifies each reel's content using CLIP (runs local, no API calls)
- Measures your engagement (dwell time, skips, rewatches)
- Builds a structured log of what you were served and how you responded

Also ingests platform data exports (YouTube, Instagram, Spotify, Apple Music).

### Phase 1.5: Enrichment Pipeline

After ingestion, optional enrichment layers extract deeper signals:

| Module | What It Extracts | Optional Dep |
|--------|-----------------|--------------|
| `transcribe` | Speech-to-text via Whisper | `faster-whisper` |
| `ocr` | On-screen text (captions, memes, headlines) | `easyocr` |
| `audio_id` | Audio fingerprinting + Shazam ID | `pyacoustid` |
| `engagement` | Like counts + virality tier from UI | `easyocr` |
| `ads` | Sponsored content detection | `easyocr` |
| `aesthetics` | Color palette, temperature, visual style | (core deps) |
| `audio_mood` | Spectral mood classification (chill/hype/melancholic/...) | `librosa` |

Run all at once: `mirror enrich run --all`, or selectively: `mirror enrich run --features transcribe,ocr`.

### Phase 2: Classification Engine (research phase)

After accumulating sessions, generates your algorithmic profile:
- What content categories dominate your feed
- Your engagement patterns (what makes you stop scrolling)
- Shadow profile: things the algorithm infers that you wouldn't say about yourself
- Coherence score: how predictable you are to the algorithm (multi-dimensional: content + audio + visual + reuse)

### Phase 3: Algorithmic Shock Generator (coming)

Once you know your profile, disrupt it:
- Precise search queries and accounts designed to confuse the algorithm
- Anti-patterns: invert your engagement signals
- Noise injection: orthogonal interests that break your interest graph
- Track coherence over time as you become unmappable

## Installation

```bash
# Clone
git clone <repo-url>
cd counter-ontology-mirror

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install (core)
pip install -e .

# Install with all enrichment modules
pip install -e ".[all-enrichments]"

# Or install specific enrichment groups
pip install -e ".[transcribe]"     # Whisper speech-to-text
pip install -e ".[ocr]"            # easyocr for on-screen text
pip install -e ".[audio]"          # audio fingerprinting
pip install -e ".[audio-mood]"     # librosa spectral analysis
pip install -e ".[shazam]"         # Shazam track identification
```

System dependencies (for audio features):
- **ffmpeg**: Required for transcription, audio fingerprinting, audio mood
- **fpcalc** (Chromaprint): Required for audio fingerprinting

## Quick Start

```bash
# Set up your participant profile (generates encryption keys)
mirror setup participant

# Record your screen while scrolling Instagram/TikTok, then:
mirror ingest video my_recording.mp4

# Or import platform data exports:
mirror ingest youtube ~/Downloads/Takeout/
mirror ingest instagram ~/Downloads/instagram_export/
mirror ingest music ~/Downloads/spotify_data/

# Enrich with all available modules (transcription, OCR, audio, aesthetics, etc.)
mirror enrich run --all

# Or enrich selectively
mirror enrich run --features transcribe,ocr,aesthetics

# Check enrichment coverage
mirror enrich status

# Generate your algorithmic profile
mirror analyze profile

# See what the algorithm sees
mirror dashboard

# Check what data exists
mirror audit

# Delete everything
mirror wipe
```

## Privacy Architecture

**No data leaves your machine.** This is not a policy. It's architecture.

- All processing runs local (CLIP, embeddings, clustering)
- Raw video is encrypted on-device. The researcher never sees raw frames. Only structured output (tags, embeddings, engagement metrics) crosses the trust boundary.
- Encryption uses NaCl sealed boxes. Each participant generates a keypair. Private key stays on their device.
- Optional API calls (Claude for natural language) are flagged with explicit warnings
- `mirror audit` shows exactly what data exists and who can access it
- `mirror wipe` deletes everything. One command. No friction.

See [PRIVACY.md](docs/PRIVACY.md) for the full encryption and trust model.

## CLI Reference

```
mirror ingest video <file>          Process a screen recording
mirror ingest youtube <path>        Import Google Takeout
mirror ingest instagram <path>      Import Instagram data download
mirror ingest music <path>          Import listening history

mirror analyze sessions             Classify unprocessed sessions
mirror analyze profile              Generate algorithmic profile
mirror analyze compare <u1> <u2>    Compare two profiles
mirror analyze coherence            Calculate coherence score
mirror analyze virality             Engagement tier analysis
mirror analyze soundscape           Audio mood analysis

mirror enrich run --all             Run all enrichment modules
mirror enrich run --features X,Y    Run specific features
mirror enrich status                Show enrichment coverage table
mirror enrich transcribe            Transcribe audio (Whisper)
mirror enrich ocr                   Extract on-screen text
mirror enrich audio                 Fingerprint + identify audio
mirror enrich engagement            Extract like counts
mirror enrich ads                   Detect sponsored content
mirror enrich aesthetics            Analyze visual style
mirror enrich audio-mood            Classify audio mood

mirror setup participant            Generate keys, create profile
mirror shock generate               Generate shock recommendations (Phase 3)
mirror shock measure                Measure shock effect (Phase 3)

mirror dashboard                    Launch Streamlit dashboard
mirror export --format json         Export profile
mirror audit                        Data audit
mirror wipe                         Delete all data
```

## Tech Stack

- Python 3.10+
- OpenCV — video processing, scene detection
- open_clip — local CLIP model for zero-shot image classification
- sentence-transformers — text embeddings
- UMAP + HDBSCAN — content clustering
- SQLite (WAL mode) — local storage
- PyNaCl — encryption (NaCl sealed boxes)
- Streamlit + Plotly — dashboard (tabbed profile view)
- Click — CLI
- Rich — terminal output
- faster-whisper — speech-to-text (optional)
- easyocr — on-screen text extraction (optional)
- pyacoustid — audio fingerprinting (optional)
- librosa — spectral audio analysis (optional)

## Who This Is For

- Anyone who wants to see what the algorithm sees
- Privacy researchers
- Digital literacy educators
- Artists and writers investigating surveillance capitalism
- People who want to escape their filter bubble without deleting their accounts

## Philosophy

The end state is not opting out of the system, but making yourself unreadable within it.

See [PHILOSOPHY.md](docs/PHILOSOPHY.md).

## License

AGPL-3.0. This stays open. If Meta wants to know how people are reverse-engineering their algorithm, they can read the source code like everyone else.
