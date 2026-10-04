"""
SQLite database schema and access layer.

WAL mode for concurrent reads during dashboard display.
All data local. No network. No cloud sync.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).parent / "mirror.db"


def get_db_path() -> Path:
    """Return the database path, checking for environment override."""
    import os
    custom = os.environ.get("MIRROR_DB_PATH")
    if custom:
        return Path(custom)
    return DEFAULT_DB_PATH


def init_db(db_path: Path | None = None) -> sqlite3.Connection:
    """Initialize database with WAL mode and create tables."""
    db_path = db_path or get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")

    conn.executescript(SCHEMA)
    _ensure_columns(conn)
    return conn


# Columns added to an enrichment table after it first existed. CREATE TABLE IF NOT
# EXISTS cannot add them to an existing table, so they are added here. Never used
# for the core reels table.
_ADDED_COLUMNS = {
    "reel_comments": {"attached_comments": "TEXT", "attached_seconds": "REAL DEFAULT 0"},
}


def _ensure_columns(conn: sqlite3.Connection):
    for table, cols in _ADDED_COLUMNS.items():
        have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in cols.items():
            if have and name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


@contextmanager
def get_connection(db_path: Path | None = None):
    """Context manager for database connections."""
    conn = init_db(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS participants (
    id TEXT PRIMARY KEY,
    display_name TEXT,
    public_key TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL REFERENCES participants(id),
    source TEXT NOT NULL,  -- 'video', 'youtube', 'instagram', 'music'
    source_file TEXT,
    session_date TEXT NOT NULL,
    duration_sec REAL,
    reel_count INTEGER DEFAULT 0,
    processed_at TEXT NOT NULL DEFAULT (datetime('now')),
    metadata TEXT  -- JSON blob for source-specific metadata
);

CREATE TABLE IF NOT EXISTS reels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    reel_index INTEGER NOT NULL,
    timestamp TEXT,
    duration_viewed_sec REAL,
    skipped INTEGER DEFAULT 0,  -- boolean
    rewatched INTEGER DEFAULT 0,  -- boolean
    engagement_level TEXT,  -- 'high', 'medium', 'low', 'skip'
    thumbnail_path TEXT,
    embedding TEXT,  -- JSON array of floats (CLIP embedding)
    raw_tags TEXT,  -- JSON object of auto-classified tags
    corrected_tags TEXT,  -- JSON object of human-corrected tags
    metadata TEXT  -- JSON blob
);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'auto',  -- 'auto' or 'manual'
    confidence REAL
);

CREATE TABLE IF NOT EXISTS imports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL REFERENCES participants(id),
    platform TEXT NOT NULL,  -- 'youtube', 'instagram', 'tiktok', 'spotify', 'apple_music'
    import_path TEXT,
    imported_at TEXT NOT NULL DEFAULT (datetime('now')),
    item_count INTEGER DEFAULT 0,
    metadata TEXT  -- JSON blob
);

CREATE TABLE IF NOT EXISTS import_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    import_id INTEGER NOT NULL REFERENCES imports(id) ON DELETE CASCADE,
    item_type TEXT NOT NULL,  -- 'watch', 'like', 'save', 'search', 'follow', 'listen'
    title TEXT,
    url TEXT,
    timestamp TEXT,
    duration_sec REAL,
    category TEXT,
    tags TEXT,  -- JSON array
    metadata TEXT  -- JSON blob
);

CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL REFERENCES participants(id),
    generated_at TEXT NOT NULL DEFAULT (datetime('now')),
    sessions_analyzed INTEGER,
    reels_analyzed INTEGER,
    profile_data TEXT NOT NULL,  -- JSON blob (the full algorithmic profile)
    coherence_score REAL
);

CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    participant_id TEXT NOT NULL REFERENCES participants(id),
    field TEXT NOT NULL,
    original_value TEXT,
    corrected_value TEXT,
    note TEXT,  -- "The algorithm thinks this is fitness. It's actually body dysmorphia bait."
    corrected_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_sessions_participant ON sessions(participant_id);
CREATE INDEX IF NOT EXISTS idx_reels_session ON reels(session_id);
CREATE INDEX IF NOT EXISTS idx_tags_reel ON tags(reel_id);
CREATE INDEX IF NOT EXISTS idx_imports_participant ON imports(participant_id);
CREATE INDEX IF NOT EXISTS idx_import_items_import ON import_items(import_id);
CREATE INDEX IF NOT EXISTS idx_profiles_participant ON profiles(participant_id);
CREATE INDEX IF NOT EXISTS idx_corrections_reel ON corrections(reel_id);

CREATE TABLE IF NOT EXISTS reel_transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    transcript_text TEXT NOT NULL,
    detected_language TEXT,
    language_confidence REAL,
    word_count INTEGER DEFAULT 0,
    transcription_model TEXT,
    audio_duration_sec REAL,
    speech_duration_sec REAL,
    audio_type TEXT,
    transcript_embedding TEXT,  -- JSON array 384-dim
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_reel_transcripts_reel ON reel_transcripts(reel_id);

CREATE TABLE IF NOT EXISTS reel_ocr (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    combined_text TEXT NOT NULL DEFAULT '',
    text_density REAL DEFAULT 0.0,
    detected_languages TEXT,      -- comma-separated language codes
    hashtags_extracted TEXT,       -- comma-separated hashtags
    ocr_embedding TEXT,            -- JSON array 384-dim
    frame_count INTEGER DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reel_ocr_reel ON reel_ocr(reel_id);

CREATE TABLE IF NOT EXISTS reel_audio (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    fingerprint TEXT,                -- JSON array of 32-bit integers (raw chromaprint)
    fingerprint_duration_sec REAL,
    shazam_track TEXT,               -- JSON: {title, artist, genre, shazam_id, ...}
    cluster_id INTEGER,              -- audio reuse cluster (per-participant, recomputed)
    best_similarity REAL,            -- highest pairwise sim within cluster
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_reel_audio_reel ON reel_audio(reel_id);
CREATE INDEX IF NOT EXISTS idx_reel_audio_cluster ON reel_audio(cluster_id);

CREATE TABLE IF NOT EXISTS reel_engagement (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    like_count INTEGER,              -- nullable: NULL = OCR failed or likes hidden
    engagement_tier TEXT,            -- micro/small/medium/large/viral/unknown
    platform TEXT,                   -- instagram/tiktok/youtube_shorts
    ocr_confidence REAL,            -- best easyocr confidence for this extraction
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reel_engagement_reel ON reel_engagement(reel_id);

CREATE TABLE IF NOT EXISTS reel_ads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    is_sponsored INTEGER NOT NULL DEFAULT 0,  -- boolean: 1 = ad, 0 = organic
    ad_type TEXT NOT NULL DEFAULT 'organic',   -- organic/sponsored/paid_partnership/possible_native_ad
    ad_brand TEXT,                    -- extracted from "Paid partnership with [brand]"
    ad_cta TEXT,                      -- CTA button text if detected
    ad_category TEXT,                 -- mapped from CLIP tags: fashion/tech/etc.
    platform TEXT,                    -- instagram/tiktok/youtube_shorts
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reel_ads_reel ON reel_ads(reel_id);

CREATE TABLE IF NOT EXISTS reel_aesthetics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    dominant_colors TEXT,             -- JSON array of 5 hex strings
    color_temperature TEXT,           -- warm/neutral/cool
    brightness REAL,
    saturation REAL,
    contrast REAL,
    color_diversity REAL,
    aesthetic_cluster_id INTEGER,     -- HDBSCAN cluster (nullable)
    aesthetic_valid INTEGER NOT NULL DEFAULT 1,  -- boolean: 0 = transition/loading frame
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reel_aesthetics_reel ON reel_aesthetics(reel_id);

CREATE TABLE IF NOT EXISTS reel_audio_mood (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    audio_type TEXT,                  -- silence/speech_only/music_only/speech_over_music/asmr_ambient/hype_loud
    mood_label TEXT,                  -- chill/hype/melancholic/aggressive/ambient/upbeat/neutral
    energy REAL,                      -- normalized 0-1 (session-relative)
    tempo_bpm REAL,                   -- estimated BPM (nullable)
    tempo_confident INTEGER NOT NULL DEFAULT 0,  -- boolean: 1 = clip >= 10s
    spectral_centroid REAL,           -- mean spectral centroid in Hz
    mood_vector TEXT,                 -- JSON array of 6 floats for clustering
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reel_audio_mood_reel ON reel_audio_mood(reel_id);

CREATE TABLE IF NOT EXISTS reel_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    model_used TEXT NOT NULL,
    annotation_version TEXT NOT NULL,
    surface_description TEXT NOT NULL,
    structural_function TEXT NOT NULL,
    interpretive_reading TEXT NOT NULL,
    ideological_operations TEXT NOT NULL,  -- JSON array
    affective_register TEXT NOT NULL,
    identity_sorting TEXT NOT NULL,        -- JSON object
    capital_logic TEXT,
    irony_sincerity TEXT NOT NULL,
    platform_function TEXT NOT NULL,
    theoretical_resonances TEXT,           -- JSON array
    content_layer TEXT NOT NULL,
    secondary_layers TEXT,                 -- JSON array
    engagement_anomaly TEXT,
    confidence REAL NOT NULL,
    raw_response TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(reel_id, model_used, annotation_version)
);
CREATE INDEX IF NOT EXISTS idx_reel_annotations_reel ON reel_annotations(reel_id);
CREATE INDEX IF NOT EXISTS idx_reel_annotations_layer ON reel_annotations(content_layer);

CREATE TABLE IF NOT EXISTS annotation_corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    annotation_id INTEGER NOT NULL REFERENCES reel_annotations(id) ON DELETE CASCADE,
    field_corrected TEXT NOT NULL,
    original_value TEXT NOT NULL,
    corrected_value TEXT NOT NULL,
    correction_note TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_annotation_corrections_annotation ON annotation_corrections(annotation_id);

-- DOM-only fields from MirrorGlass browser captures. The account handle is
-- stored only as a salted hash (account_hash); the plaintext never touches disk.
CREATE TABLE IF NOT EXISTS reel_dom (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    account_hash TEXT,
    account_verified INTEGER,         -- boolean
    caption TEXT,
    hashtags TEXT,                    -- JSON array
    audio_label TEXT,
    comment_count INTEGER,
    is_reel INTEGER,                  -- boolean
    video_duration_sec REAL,
    scroll_velocity_px_per_sec REAL,
    pause_count INTEGER,
    pause_duration_ms REAL,
    liked INTEGER,                    -- boolean
    saved INTEGER,                    -- boolean
    shared INTEGER,                   -- boolean
    commented INTEGER,                -- boolean
    tapped_profile INTEGER,           -- boolean
    interaction_events TEXT,          -- JSON array
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reel_dom_reel ON reel_dom(reel_id);

-- CLIP text embeddings (same 512-dim space as the image embeddings), shared by
-- the browser path (caption) and the phone path (ocr, transcript).
CREATE TABLE IF NOT EXISTS reel_text_clip (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    text_source TEXT NOT NULL,        -- 'caption' | 'ocr' | 'transcript'
    text TEXT NOT NULL,
    embedding TEXT,                   -- JSON array, 512-dim CLIP text embedding
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(reel_id, text_source)
);
CREATE INDEX IF NOT EXISTS idx_reel_text_clip_reel ON reel_text_clip(reel_id);

-- Visual waves: clusters of visually and textually similar reels across sessions.
-- Runs are append-only; the dashboard reads the latest run for a participant.
CREATE TABLE IF NOT EXISTS wave_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    params TEXT,                      -- JSON
    n_reels INTEGER,
    n_waves INTEGER,
    noise_count INTEGER
);
CREATE INDEX IF NOT EXISTS idx_wave_runs_participant ON wave_runs(participant_id);

CREATE TABLE IF NOT EXISTS reel_waves (
    run_id INTEGER NOT NULL REFERENCES wave_runs(id) ON DELETE CASCADE,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    wave_id INTEGER NOT NULL,         -- -1 = unclustered (noise)
    x REAL,                           -- 2-D UMAP, for plotting only
    y REAL,
    PRIMARY KEY (run_id, reel_id)
);
CREATE INDEX IF NOT EXISTS idx_reel_waves_run ON reel_waves(run_id);

CREATE TABLE IF NOT EXISTS waves (
    run_id INTEGER NOT NULL REFERENCES wave_runs(id) ON DELETE CASCADE,
    wave_id INTEGER NOT NULL,         -- -1 = the unclustered row, never dropped
    auto_label TEXT,
    human_label TEXT,
    reel_count INTEGER,
    session_count INTEGER,
    first_seen TEXT,
    last_seen TEXT,
    per_session_counts TEXT,          -- JSON object session_id -> count, chronological
    dwell_share REAL,
    reel_share REAL,
    representative_reel_ids TEXT,     -- JSON array, up to 12 reels nearest the centroid
    centroid TEXT,                    -- JSON array
    PRIMARY KEY (run_id, wave_id)
);

-- Comments read off an open comment sheet (phone path). Text only: commenter
-- handles, avatars, and sheet frames are never stored.
CREATE TABLE IF NOT EXISTS reel_comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL UNIQUE REFERENCES reels(id) ON DELETE CASCADE,
    sheet_spans TEXT,                 -- JSON [[start_sec, end_sec], ...] candidate sheet time
    sheet_seconds REAL,               -- seconds with the sheet open (candidate, then confirmed)
    thumb_in_sheet INTEGER DEFAULT 0, -- the reel's thumbnail had to come from a sheet frame
    confirmed INTEGER,                -- NULL unchecked, 0 no sheet found, 1 sheet confirmed by OCR
    sheet_only INTEGER DEFAULT 0,     -- this "reel" was a scene cut inside the comments
    comments TEXT,                    -- JSON array of comment strings (handles scrubbed)
    comments_seen INTEGER DEFAULT 0,
    attached_comments TEXT,           -- JSON array handed over by a following sheet-only scene
    attached_seconds REAL DEFAULT 0,  -- that scene's sheet time
    frames_read INTEGER DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_reel_comments_reel ON reel_comments(reel_id);

-- Discourse layer: what a reel says, embedded with a multilingual sentence model
-- over the full text (chunked, so long monologues are not cut off).
CREATE TABLE IF NOT EXISTS reel_discourse (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id) ON DELETE CASCADE,
    text_source TEXT NOT NULL,        -- 'spoken' | 'onscreen' | 'caption' | 'comments'
    text TEXT NOT NULL,
    word_count INTEGER,
    model TEXT,
    embedding TEXT,                   -- JSON array (384-dim)
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(reel_id, text_source)
);
CREATE INDEX IF NOT EXISTS idx_reel_discourse_reel ON reel_discourse(reel_id);
"""


# --- Data access functions ---

def add_participant(conn: sqlite3.Connection, participant_id: str, display_name: str = None,
                    public_key: str = None) -> str:
    conn.execute(
        "INSERT OR IGNORE INTO participants (id, display_name, public_key) VALUES (?, ?, ?)",
        (participant_id, display_name, public_key),
    )
    return participant_id


def add_session(conn: sqlite3.Connection, participant_id: str, source: str,
                session_date: str, duration_sec: float = None, source_file: str = None,
                metadata: dict = None) -> int:
    cursor = conn.execute(
        """INSERT INTO sessions (participant_id, source, source_file, session_date, duration_sec, metadata)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (participant_id, source, source_file, session_date, duration_sec,
         json.dumps(metadata) if metadata else None),
    )
    return cursor.lastrowid


def add_reel(conn: sqlite3.Connection, session_id: int, reel_index: int,
             duration_viewed_sec: float = None, skipped: bool = False,
             rewatched: bool = False, engagement_level: str = None,
             thumbnail_path: str = None, embedding: list = None,
             raw_tags: dict = None, timestamp: str = None) -> int:
    cursor = conn.execute(
        """INSERT INTO reels (session_id, reel_index, timestamp, duration_viewed_sec,
           skipped, rewatched, engagement_level, thumbnail_path, embedding, raw_tags)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (session_id, reel_index, timestamp, duration_viewed_sec,
         int(skipped), int(rewatched), engagement_level, thumbnail_path,
         json.dumps(embedding) if embedding else None,
         json.dumps(raw_tags) if raw_tags else None),
    )
    return cursor.lastrowid


def update_session_reel_count(conn: sqlite3.Connection, session_id: int):
    conn.execute(
        "UPDATE sessions SET reel_count = (SELECT COUNT(*) FROM reels WHERE session_id = ?) WHERE id = ?",
        (session_id, session_id),
    )


def add_import(conn: sqlite3.Connection, participant_id: str, platform: str,
               import_path: str = None, item_count: int = 0, metadata: dict = None) -> int:
    cursor = conn.execute(
        """INSERT INTO imports (participant_id, platform, import_path, item_count, metadata)
           VALUES (?, ?, ?, ?, ?)""",
        (participant_id, platform, import_path, item_count,
         json.dumps(metadata) if metadata else None),
    )
    return cursor.lastrowid


def add_import_item(conn: sqlite3.Connection, import_id: int, item_type: str,
                    title: str = None, url: str = None, timestamp: str = None,
                    duration_sec: float = None, category: str = None,
                    tags: list = None, metadata: dict = None) -> int:
    cursor = conn.execute(
        """INSERT INTO import_items (import_id, item_type, title, url, timestamp,
           duration_sec, category, tags, metadata)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (import_id, item_type, title, url, timestamp, duration_sec, category,
         json.dumps(tags) if tags else None,
         json.dumps(metadata) if metadata else None),
    )
    return cursor.lastrowid


def save_profile(conn: sqlite3.Connection, participant_id: str, profile_data: dict,
                 sessions_analyzed: int = 0, reels_analyzed: int = 0,
                 coherence_score: float = None) -> int:
    cursor = conn.execute(
        """INSERT INTO profiles (participant_id, sessions_analyzed, reels_analyzed,
           profile_data, coherence_score)
           VALUES (?, ?, ?, ?, ?)""",
        (participant_id, sessions_analyzed, reels_analyzed,
         json.dumps(profile_data), coherence_score),
    )
    return cursor.lastrowid


def get_latest_profile(conn: sqlite3.Connection, participant_id: str) -> dict | None:
    row = conn.execute(
        """SELECT * FROM profiles WHERE participant_id = ?
           ORDER BY generated_at DESC LIMIT 1""",
        (participant_id,),
    ).fetchone()
    if row:
        result = dict(row)
        result["profile_data"] = json.loads(result["profile_data"])
        return result
    return None


def get_all_sessions(conn: sqlite3.Connection, participant_id: str = None) -> list[dict]:
    if participant_id:
        rows = conn.execute(
            "SELECT * FROM sessions WHERE participant_id = ? ORDER BY session_date DESC",
            (participant_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY session_date DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_session_reels(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM reels WHERE session_id = ? ORDER BY reel_index",
        (session_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("raw_tags"):
            d["raw_tags"] = json.loads(d["raw_tags"])
        if d.get("corrected_tags"):
            d["corrected_tags"] = json.loads(d["corrected_tags"])
        if d.get("embedding"):
            d["embedding"] = json.loads(d["embedding"])
        results.append(d)
    return results


def get_all_reels(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT r.* FROM reels r
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("raw_tags"):
            d["raw_tags"] = json.loads(d["raw_tags"])
        if d.get("corrected_tags"):
            d["corrected_tags"] = json.loads(d["corrected_tags"])
        if d.get("embedding"):
            d["embedding"] = json.loads(d["embedding"])
        results.append(d)
    return results


def get_participants(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM participants ORDER BY created_at").fetchall()
    return [dict(r) for r in rows]


def get_audit_summary(conn: sqlite3.Connection) -> dict:
    """Return a full audit of what data exists in the database."""
    summary = {}

    participants = conn.execute("SELECT id, display_name, public_key IS NOT NULL as has_key FROM participants").fetchall()
    summary["participants"] = [dict(p) for p in participants]

    for p in summary["participants"]:
        pid = p["id"]
        session_count = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE participant_id = ?", (pid,)
        ).fetchone()[0]
        reel_count = conn.execute(
            """SELECT COUNT(*) FROM reels r JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]
        import_count = conn.execute(
            "SELECT COUNT(*) FROM imports WHERE participant_id = ?", (pid,)
        ).fetchone()[0]
        profile_count = conn.execute(
            "SELECT COUNT(*) FROM profiles WHERE participant_id = ?", (pid,)
        ).fetchone()[0]

        transcript_count = conn.execute(
            """SELECT COUNT(*) FROM reel_transcripts rt
               JOIN reels r ON rt.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]

        ocr_count = conn.execute(
            """SELECT COUNT(*) FROM reel_ocr o
               JOIN reels r ON o.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]

        audio_count = conn.execute(
            """SELECT COUNT(*) FROM reel_audio a
               JOIN reels r ON a.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]

        engagement_count = conn.execute(
            """SELECT COUNT(*) FROM reel_engagement e
               JOIN reels r ON e.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]

        ads_count = conn.execute(
            """SELECT COUNT(*) FROM reel_ads ad
               JOIN reels r ON ad.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]

        aesthetics_count = conn.execute(
            """SELECT COUNT(*) FROM reel_aesthetics ae
               JOIN reels r ON ae.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]

        p["sessions"] = session_count
        p["reels"] = reel_count
        p["imports"] = import_count
        p["profiles"] = profile_count
        p["transcripts"] = transcript_count
        p["ocr"] = ocr_count
        p["audio"] = audio_count
        p["engagement"] = engagement_count
        p["ads"] = ads_count
        audio_mood_count = conn.execute(
            """SELECT COUNT(*) FROM reel_audio_mood am
               JOIN reels r ON am.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]

        p["aesthetics"] = aesthetics_count
        p["audio_mood"] = audio_mood_count
        p["dom"] = conn.execute(
            """SELECT COUNT(*) FROM reel_dom d
               JOIN reels r ON d.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]
        for key, table in (("comments", "reel_comments"), ("discourse", "reel_discourse")):
            p[key] = conn.execute(
                f"""SELECT COUNT(*) FROM {table} x
                    JOIN reels r ON x.reel_id = r.id
                    JOIN sessions s ON r.session_id = s.id
                    WHERE s.participant_id = ?""", (pid,)
            ).fetchone()[0]
        p["wave_runs"] = conn.execute(
            "SELECT COUNT(*) FROM wave_runs WHERE participant_id = ?", (pid,)
        ).fetchone()[0]
        p["text_clip"] = conn.execute(
            """SELECT COUNT(*) FROM reel_text_clip t
               JOIN reels r ON t.reel_id = r.id
               JOIN sessions s ON r.session_id = s.id
               WHERE s.participant_id = ?""", (pid,)
        ).fetchone()[0]

    summary["total_sessions"] = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    summary["total_reels"] = conn.execute("SELECT COUNT(*) FROM reels").fetchone()[0]
    summary["total_imports"] = conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0]
    summary["total_corrections"] = conn.execute("SELECT COUNT(*) FROM corrections").fetchone()[0]
    summary["total_transcripts"] = conn.execute("SELECT COUNT(*) FROM reel_transcripts").fetchone()[0]
    summary["total_ocr"] = conn.execute("SELECT COUNT(*) FROM reel_ocr").fetchone()[0]
    summary["total_audio"] = conn.execute("SELECT COUNT(*) FROM reel_audio").fetchone()[0]
    summary["total_engagement"] = conn.execute("SELECT COUNT(*) FROM reel_engagement").fetchone()[0]
    summary["total_ads"] = conn.execute("SELECT COUNT(*) FROM reel_ads").fetchone()[0]
    summary["total_aesthetics"] = conn.execute("SELECT COUNT(*) FROM reel_aesthetics").fetchone()[0]
    summary["total_audio_mood"] = conn.execute("SELECT COUNT(*) FROM reel_audio_mood").fetchone()[0]
    summary["total_dom"] = conn.execute("SELECT COUNT(*) FROM reel_dom").fetchone()[0]
    summary["total_text_clip"] = conn.execute("SELECT COUNT(*) FROM reel_text_clip").fetchone()[0]
    summary["total_comments"] = conn.execute("SELECT COUNT(*) FROM reel_comments").fetchone()[0]
    summary["total_discourse"] = conn.execute("SELECT COUNT(*) FROM reel_discourse").fetchone()[0]
    summary["total_wave_runs"] = conn.execute("SELECT COUNT(*) FROM wave_runs").fetchone()[0]
    summary["total_waves"] = conn.execute("SELECT COUNT(*) FROM waves").fetchone()[0]

    return summary


def add_reel_transcript(conn: sqlite3.Connection, reel_id: int, transcript_text: str,
                        detected_language: str = None, language_confidence: float = None,
                        word_count: int = 0, transcription_model: str = None,
                        audio_duration_sec: float = None, speech_duration_sec: float = None,
                        audio_type: str = None, transcript_embedding: list = None,
                        metadata: dict = None) -> int:
    cursor = conn.execute(
        """INSERT INTO reel_transcripts (reel_id, transcript_text, detected_language,
           language_confidence, word_count, transcription_model, audio_duration_sec,
           speech_duration_sec, audio_type, transcript_embedding, metadata)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (reel_id, transcript_text, detected_language, language_confidence,
         word_count, transcription_model, audio_duration_sec, speech_duration_sec,
         audio_type,
         json.dumps(transcript_embedding) if transcript_embedding else None,
         json.dumps(metadata) if metadata else None),
    )
    return cursor.lastrowid


def get_reel_transcript(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    """Get the latest transcript for a reel."""
    row = conn.execute(
        """SELECT * FROM reel_transcripts WHERE reel_id = ?
           ORDER BY created_at DESC LIMIT 1""",
        (reel_id,),
    ).fetchone()
    if row:
        result = dict(row)
        if result.get("transcript_embedding"):
            result["transcript_embedding"] = json.loads(result["transcript_embedding"])
        if result.get("metadata"):
            result["metadata"] = json.loads(result["metadata"])
        return result
    return None


def get_session_transcripts(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all transcripts for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT rt.*, r.reel_index, r.session_id
           FROM reel_transcripts rt
           JOIN reels r ON rt.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("transcript_embedding"):
            d["transcript_embedding"] = json.loads(d["transcript_embedding"])
        if d.get("metadata"):
            d["metadata"] = json.loads(d["metadata"])
        results.append(d)
    return results


def get_participant_transcripts(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all transcripts for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT rt.*, r.reel_index, r.session_id, s.participant_id
           FROM reel_transcripts rt
           JOIN reels r ON rt.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("transcript_embedding"):
            d["transcript_embedding"] = json.loads(d["transcript_embedding"])
        if d.get("metadata"):
            d["metadata"] = json.loads(d["metadata"])
        results.append(d)
    return results


def add_reel_ocr(conn: sqlite3.Connection, reel_id: int, combined_text: str = "",
                 text_density: float = 0.0, detected_languages: str = None,
                 hashtags_extracted: str = None, ocr_embedding: list = None,
                 frame_count: int = 0) -> int:
    cursor = conn.execute(
        """INSERT INTO reel_ocr (reel_id, combined_text, text_density,
           detected_languages, hashtags_extracted, ocr_embedding, frame_count)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (reel_id, combined_text, text_density, detected_languages,
         hashtags_extracted,
         json.dumps(ocr_embedding) if ocr_embedding else None,
         frame_count),
    )
    return cursor.lastrowid


def get_reel_ocr(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    """Get the latest OCR result for a reel."""
    row = conn.execute(
        """SELECT * FROM reel_ocr WHERE reel_id = ?
           ORDER BY created_at DESC LIMIT 1""",
        (reel_id,),
    ).fetchone()
    if row:
        result = dict(row)
        if result.get("ocr_embedding"):
            result["ocr_embedding"] = json.loads(result["ocr_embedding"])
        return result
    return None


def get_session_ocr(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all OCR results for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT o.*, r.reel_index, r.session_id
           FROM reel_ocr o
           JOIN reels r ON o.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("ocr_embedding"):
            d["ocr_embedding"] = json.loads(d["ocr_embedding"])
        results.append(d)
    return results


def get_participant_ocr(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all OCR results for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT o.*, r.reel_index, r.session_id, r.id as reel_id, s.participant_id
           FROM reel_ocr o
           JOIN reels r ON o.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("ocr_embedding"):
            d["ocr_embedding"] = json.loads(d["ocr_embedding"])
        results.append(d)
    return results


def add_reel_audio(conn: sqlite3.Connection, reel_id: int, fingerprint: list = None,
                   fingerprint_duration_sec: float = None, shazam_track: dict = None,
                   cluster_id: int = None, best_similarity: float = None,
                   metadata: dict = None) -> int:
    cursor = conn.execute(
        """INSERT INTO reel_audio (reel_id, fingerprint, fingerprint_duration_sec,
           shazam_track, cluster_id, best_similarity, metadata)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (reel_id,
         json.dumps(fingerprint) if fingerprint else None,
         fingerprint_duration_sec,
         json.dumps(shazam_track) if shazam_track else None,
         cluster_id, best_similarity,
         json.dumps(metadata) if metadata else None),
    )
    return cursor.lastrowid


def get_reel_audio(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    """Get the latest audio fingerprint for a reel."""
    row = conn.execute(
        """SELECT * FROM reel_audio WHERE reel_id = ?
           ORDER BY created_at DESC LIMIT 1""",
        (reel_id,),
    ).fetchone()
    if row:
        result = dict(row)
        if result.get("fingerprint"):
            result["fingerprint"] = json.loads(result["fingerprint"])
        if result.get("shazam_track"):
            result["shazam_track"] = json.loads(result["shazam_track"])
        if result.get("metadata"):
            result["metadata"] = json.loads(result["metadata"])
        return result
    return None


def get_session_audio(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all audio fingerprints for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT a.*, r.reel_index, r.session_id
           FROM reel_audio a
           JOIN reels r ON a.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("fingerprint"):
            d["fingerprint"] = json.loads(d["fingerprint"])
        if d.get("shazam_track"):
            d["shazam_track"] = json.loads(d["shazam_track"])
        if d.get("metadata"):
            d["metadata"] = json.loads(d["metadata"])
        results.append(d)
    return results


def get_participant_audio(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all audio fingerprints for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT a.*, r.reel_index, r.session_id, r.id as reel_id, s.participant_id
           FROM reel_audio a
           JOIN reels r ON a.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("fingerprint"):
            d["fingerprint"] = json.loads(d["fingerprint"])
        if d.get("shazam_track"):
            d["shazam_track"] = json.loads(d["shazam_track"])
        if d.get("metadata"):
            d["metadata"] = json.loads(d["metadata"])
        results.append(d)
    return results


def update_reel_audio_cluster(conn: sqlite3.Connection, reel_audio_id: int,
                              cluster_id: int, best_similarity: float):
    """Update cluster assignment for a reel_audio row."""
    conn.execute(
        "UPDATE reel_audio SET cluster_id = ?, best_similarity = ? WHERE id = ?",
        (cluster_id, best_similarity, reel_audio_id),
    )


def add_reel_engagement(conn: sqlite3.Connection, reel_id: int,
                        like_count: int = None, engagement_tier: str = None,
                        platform: str = None, ocr_confidence: float = None) -> int:
    cursor = conn.execute(
        """INSERT INTO reel_engagement (reel_id, like_count, engagement_tier,
           platform, ocr_confidence)
           VALUES (?, ?, ?, ?, ?)""",
        (reel_id, like_count, engagement_tier, platform, ocr_confidence),
    )
    return cursor.lastrowid


def get_reel_engagement(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    """Get the latest engagement data for a reel."""
    row = conn.execute(
        """SELECT * FROM reel_engagement WHERE reel_id = ?
           ORDER BY created_at DESC LIMIT 1""",
        (reel_id,),
    ).fetchone()
    return dict(row) if row else None


def get_session_engagement(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all engagement data for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT e.*, r.reel_index, r.session_id
           FROM reel_engagement e
           JOIN reels r ON e.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_participant_engagement(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all engagement data for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT e.*, r.reel_index, r.session_id, r.id as reel_id, s.participant_id
           FROM reel_engagement e
           JOIN reels r ON e.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def add_reel_ad(conn: sqlite3.Connection, reel_id: int,
                is_sponsored: bool = False, ad_type: str = "organic",
                ad_brand: str = None, ad_cta: str = None,
                ad_category: str = None, platform: str = None) -> int:
    cursor = conn.execute(
        """INSERT INTO reel_ads (reel_id, is_sponsored, ad_type,
           ad_brand, ad_cta, ad_category, platform)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (reel_id, int(is_sponsored), ad_type, ad_brand, ad_cta,
         ad_category, platform),
    )
    return cursor.lastrowid


def get_reel_ad(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    """Get the latest ad detection result for a reel."""
    row = conn.execute(
        """SELECT * FROM reel_ads WHERE reel_id = ?
           ORDER BY created_at DESC LIMIT 1""",
        (reel_id,),
    ).fetchone()
    return dict(row) if row else None


def get_session_ads(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all ad detection results for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT a.*, r.reel_index, r.session_id
           FROM reel_ads a
           JOIN reels r ON a.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_participant_ads(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all ad detection results for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT a.*, r.reel_index, r.session_id, r.id as reel_id, s.participant_id
           FROM reel_ads a
           JOIN reels r ON a.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def add_reel_aesthetic(conn: sqlite3.Connection, reel_id: int,
                       dominant_colors: list = None, color_temperature: str = None,
                       brightness: float = None, saturation: float = None,
                       contrast: float = None, color_diversity: float = None,
                       aesthetic_cluster_id: int = None,
                       aesthetic_valid: bool = True) -> int:
    cursor = conn.execute(
        """INSERT INTO reel_aesthetics (reel_id, dominant_colors, color_temperature,
           brightness, saturation, contrast, color_diversity,
           aesthetic_cluster_id, aesthetic_valid)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (reel_id,
         json.dumps(dominant_colors) if dominant_colors else None,
         color_temperature, brightness, saturation, contrast, color_diversity,
         aesthetic_cluster_id, int(aesthetic_valid)),
    )
    return cursor.lastrowid


def get_reel_aesthetic(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    """Get the latest aesthetic data for a reel."""
    row = conn.execute(
        """SELECT * FROM reel_aesthetics WHERE reel_id = ?
           ORDER BY created_at DESC LIMIT 1""",
        (reel_id,),
    ).fetchone()
    if row:
        result = dict(row)
        if result.get("dominant_colors"):
            result["dominant_colors"] = json.loads(result["dominant_colors"])
        return result
    return None


def get_session_aesthetics(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all aesthetic data for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT a.*, r.reel_index, r.session_id
           FROM reel_aesthetics a
           JOIN reels r ON a.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("dominant_colors"):
            d["dominant_colors"] = json.loads(d["dominant_colors"])
        results.append(d)
    return results


def get_participant_aesthetics(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all aesthetic data for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT a.*, r.reel_index, r.session_id, r.id as reel_id, s.participant_id
           FROM reel_aesthetics a
           JOIN reels r ON a.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("dominant_colors"):
            d["dominant_colors"] = json.loads(d["dominant_colors"])
        results.append(d)
    return results


# --- Audio mood CRUD ---

def add_reel_audio_mood(conn: sqlite3.Connection, reel_id: int,
                        audio_type: str = None, mood_label: str = None,
                        energy: float = None, tempo_bpm: float = None,
                        tempo_confident: bool = False,
                        spectral_centroid: float = None,
                        mood_vector: list = None) -> int:
    cursor = conn.execute(
        """INSERT INTO reel_audio_mood (reel_id, audio_type, mood_label,
           energy, tempo_bpm, tempo_confident, spectral_centroid, mood_vector)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (reel_id, audio_type, mood_label, energy, tempo_bpm,
         int(tempo_confident), spectral_centroid,
         json.dumps(mood_vector) if mood_vector else None),
    )
    return cursor.lastrowid


def get_reel_audio_mood(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    """Get the latest audio mood data for a reel."""
    row = conn.execute(
        """SELECT * FROM reel_audio_mood WHERE reel_id = ?
           ORDER BY created_at DESC LIMIT 1""",
        (reel_id,),
    ).fetchone()
    if row:
        result = dict(row)
        if result.get("mood_vector"):
            result["mood_vector"] = json.loads(result["mood_vector"])
        return result
    return None


def get_session_audio_moods(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all audio mood data for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT am.*, r.reel_index, r.session_id
           FROM reel_audio_mood am
           JOIN reels r ON am.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("mood_vector"):
            d["mood_vector"] = json.loads(d["mood_vector"])
        results.append(d)
    return results


def get_participant_audio_moods(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all audio mood data for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT am.*, r.reel_index, r.session_id, r.id as reel_id,
                  r.timestamp, s.participant_id, s.session_date
           FROM reel_audio_mood am
           JOIN reels r ON am.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("mood_vector"):
            d["mood_vector"] = json.loads(d["mood_vector"])
        results.append(d)
    return results


def add_reel_annotation(conn: sqlite3.Connection, reel_id: int, model_used: str,
                        annotation_version: str, annotation: dict,
                        raw_response: str) -> int:
    """Store an interpretive annotation for a reel."""
    cursor = conn.execute(
        """INSERT OR REPLACE INTO reel_annotations
           (reel_id, model_used, annotation_version, surface_description,
            structural_function, interpretive_reading, ideological_operations,
            affective_register, identity_sorting, capital_logic, irony_sincerity,
            platform_function, theoretical_resonances, content_layer,
            secondary_layers, engagement_anomaly, confidence, raw_response)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (reel_id, model_used, annotation_version,
         annotation["surface_description"],
         annotation["structural_function"],
         annotation["interpretive_reading"],
         json.dumps(annotation["ideological_operations"]),
         annotation["affective_register"],
         json.dumps(annotation["identity_sorting"]),
         annotation.get("capital_logic"),
         annotation["irony_sincerity"],
         annotation["platform_function"],
         json.dumps(annotation.get("theoretical_resonances")) if annotation.get("theoretical_resonances") else None,
         annotation["content_layer"],
         json.dumps(annotation.get("secondary_layers")) if annotation.get("secondary_layers") else None,
         annotation.get("engagement_anomaly"),
         annotation["confidence"],
         raw_response),
    )
    return cursor.lastrowid


def get_reel_annotation(conn: sqlite3.Connection, reel_id: int,
                        model_used: str = None, annotation_version: str = None) -> dict | None:
    """Get the latest annotation for a reel, optionally filtered by model/version."""
    query = "SELECT * FROM reel_annotations WHERE reel_id = ?"
    params = [reel_id]
    if model_used:
        query += " AND model_used = ?"
        params.append(model_used)
    if annotation_version:
        query += " AND annotation_version = ?"
        params.append(annotation_version)
    query += " ORDER BY created_at DESC LIMIT 1"
    row = conn.execute(query, params).fetchone()
    if row:
        result = dict(row)
        if result.get("ideological_operations"):
            result["ideological_operations"] = json.loads(result["ideological_operations"])
        if result.get("identity_sorting"):
            result["identity_sorting"] = json.loads(result["identity_sorting"])
        if result.get("theoretical_resonances"):
            result["theoretical_resonances"] = json.loads(result["theoretical_resonances"])
        if result.get("secondary_layers"):
            result["secondary_layers"] = json.loads(result["secondary_layers"])
        return result
    return None


def get_session_annotations(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all annotations for a session, ordered by reel_index.

    This is the interface consumed by synthesize.py for session-level diagnostics.
    """
    rows = conn.execute(
        """SELECT ra.*, r.reel_index, r.session_id
           FROM reel_annotations ra
           JOIN reels r ON ra.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("ideological_operations"):
            d["ideological_operations"] = json.loads(d["ideological_operations"])
        if d.get("identity_sorting"):
            d["identity_sorting"] = json.loads(d["identity_sorting"])
        if d.get("theoretical_resonances"):
            d["theoretical_resonances"] = json.loads(d["theoretical_resonances"])
        if d.get("secondary_layers"):
            d["secondary_layers"] = json.loads(d["secondary_layers"])
        results.append(d)
    return results


def add_annotation_correction(conn: sqlite3.Connection, annotation_id: int,
                               field_corrected: str, original_value: str,
                               corrected_value: str, correction_note: str = None) -> int:
    """Store a correction to an annotation."""
    cursor = conn.execute(
        """INSERT INTO annotation_corrections
           (annotation_id, field_corrected, original_value, corrected_value, correction_note)
           VALUES (?, ?, ?, ?, ?)""",
        (annotation_id, field_corrected, original_value, corrected_value, correction_note),
    )
    return cursor.lastrowid


def get_annotation_corrections(conn: sqlite3.Connection, annotation_id: int = None) -> list[dict]:
    """Get corrections, optionally filtered by annotation."""
    if annotation_id:
        rows = conn.execute(
            "SELECT * FROM annotation_corrections WHERE annotation_id = ? ORDER BY created_at",
            (annotation_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM annotation_corrections ORDER BY created_at"
        ).fetchall()
    return [dict(r) for r in rows]


# --- Browser DOM CRUD ---

_DOM_BOOL_FIELDS = ("account_verified", "is_reel", "liked", "saved", "shared",
                    "commented", "tapped_profile")


def _dom_row(row) -> dict:
    d = dict(row)
    if d.get("hashtags"):
        d["hashtags"] = json.loads(d["hashtags"])
    if d.get("interaction_events"):
        d["interaction_events"] = json.loads(d["interaction_events"])
    for f in _DOM_BOOL_FIELDS:
        if d.get(f) is not None:
            d[f] = bool(d[f])
    return d


def add_reel_dom(conn: sqlite3.Connection, reel_id: int, account_hash: str = None,
                 account_verified: bool = None, caption: str = None,
                 hashtags: list = None, audio_label: str = None,
                 comment_count: int = None, is_reel: bool = None,
                 video_duration_sec: float = None,
                 scroll_velocity_px_per_sec: float = None,
                 pause_count: int = None, pause_duration_ms: float = None,
                 liked: bool = None, saved: bool = None, shared: bool = None,
                 commented: bool = None, tapped_profile: bool = None,
                 interaction_events: list = None) -> int:
    def b(v):
        return None if v is None else int(bool(v))

    cursor = conn.execute(
        """INSERT INTO reel_dom (reel_id, account_hash, account_verified, caption,
           hashtags, audio_label, comment_count, is_reel, video_duration_sec,
           scroll_velocity_px_per_sec, pause_count, pause_duration_ms, liked, saved,
           shared, commented, tapped_profile, interaction_events)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (reel_id, account_hash, b(account_verified), caption,
         json.dumps(hashtags) if hashtags else None, audio_label, comment_count,
         b(is_reel), video_duration_sec, scroll_velocity_px_per_sec, pause_count,
         pause_duration_ms, b(liked), b(saved), b(shared), b(commented),
         b(tapped_profile),
         json.dumps(interaction_events) if interaction_events else None),
    )
    return cursor.lastrowid


def get_reel_dom(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    """Get the DOM data for a reel."""
    row = conn.execute(
        "SELECT * FROM reel_dom WHERE reel_id = ? ORDER BY id DESC LIMIT 1",
        (reel_id,),
    ).fetchone()
    return _dom_row(row) if row else None


def get_session_dom(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all DOM data for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT d.*, r.reel_index, r.session_id
           FROM reel_dom d
           JOIN reels r ON d.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    return [_dom_row(r) for r in rows]


def get_participant_dom(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all DOM data for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT d.*, r.reel_index, r.session_id, s.participant_id
           FROM reel_dom d
           JOIN reels r ON d.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    return [_dom_row(r) for r in rows]


# --- CLIP text embedding CRUD ---

def _text_clip_row(row) -> dict:
    d = dict(row)
    if d.get("embedding"):
        d["embedding"] = json.loads(d["embedding"])
    return d


def add_reel_text_clip(conn: sqlite3.Connection, reel_id: int, text_source: str,
                       text: str, embedding: list = None) -> int:
    """Store (or replace) the CLIP text embedding for one text source of a reel."""
    cursor = conn.execute(
        """INSERT OR REPLACE INTO reel_text_clip (reel_id, text_source, text, embedding)
           VALUES (?, ?, ?, ?)""",
        (reel_id, text_source, text,
         json.dumps([float(x) for x in embedding]) if embedding is not None else None),
    )
    return cursor.lastrowid


def get_reel_text_clip(conn: sqlite3.Connection, reel_id: int) -> list[dict]:
    """Get all text embeddings for a reel (one row per text_source)."""
    rows = conn.execute(
        "SELECT * FROM reel_text_clip WHERE reel_id = ? ORDER BY text_source",
        (reel_id,),
    ).fetchall()
    return [_text_clip_row(r) for r in rows]


def get_session_text_clips(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    """Get all text embeddings for a session (joined with reels)."""
    rows = conn.execute(
        """SELECT t.*, r.reel_index, r.session_id
           FROM reel_text_clip t
           JOIN reels r ON t.reel_id = r.id
           WHERE r.session_id = ?
           ORDER BY r.reel_index, t.text_source""",
        (session_id,),
    ).fetchall()
    return [_text_clip_row(r) for r in rows]


def get_participant_text_clips(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    """Get all text embeddings for a participant (joined with reels and sessions)."""
    rows = conn.execute(
        """SELECT t.*, r.reel_index, r.session_id, s.participant_id
           FROM reel_text_clip t
           JOIN reels r ON t.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ?
           ORDER BY s.session_date, r.reel_index, t.text_source""",
        (participant_id,),
    ).fetchall()
    return [_text_clip_row(r) for r in rows]


def find_session_by_metadata(conn: sqlite3.Connection, participant_id: str, source: str,
                             key: str, value) -> dict | None:
    """Find a participant's session whose metadata JSON has metadata[key] == value."""
    rows = conn.execute(
        "SELECT * FROM sessions WHERE participant_id = ? AND source = ? AND metadata IS NOT NULL",
        (participant_id, source),
    ).fetchall()
    for r in rows:
        try:
            meta = json.loads(r["metadata"])
        except (TypeError, ValueError):
            continue
        if isinstance(meta, dict) and meta.get(key) == value:
            return dict(r)
    return None


def update_session_metadata(conn: sqlite3.Connection, session_id: int, updates: dict):
    """Merge keys into a session's metadata JSON."""
    row = conn.execute("SELECT metadata FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        return
    try:
        meta = json.loads(row["metadata"]) if row["metadata"] else {}
    except (TypeError, ValueError):
        meta = {}
    meta.update(updates)
    conn.execute("UPDATE sessions SET metadata = ? WHERE id = ?", (json.dumps(meta), session_id))


def get_session_text_coverage(conn: sqlite3.Connection, session_id: int) -> dict:
    """How many of a session's reels have an OCR row and a transcript row."""
    reels = conn.execute("SELECT COUNT(*) FROM reels WHERE session_id = ?", (session_id,)).fetchone()[0]
    ocr = conn.execute(
        """SELECT COUNT(DISTINCT o.reel_id) FROM reel_ocr o JOIN reels r ON o.reel_id = r.id
           WHERE r.session_id = ?""", (session_id,)).fetchone()[0]
    tx = conn.execute(
        """SELECT COUNT(DISTINCT t.reel_id) FROM reel_transcripts t JOIN reels r ON t.reel_id = r.id
           WHERE r.session_id = ?""", (session_id,)).fetchone()[0]
    return {"reels": reels, "ocr": ocr, "transcribe": tx}


def delete_session(conn: sqlite3.Connection, session_id: int):
    """Delete a session. Its reels and every per-reel table cascade with it."""
    conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))


# --- Visual waves CRUD ---

def add_wave_run(conn: sqlite3.Connection, participant_id: str, params: dict,
                 n_reels: int, n_waves: int, noise_count: int) -> int:
    cursor = conn.execute(
        """INSERT INTO wave_runs (participant_id, params, n_reels, n_waves, noise_count)
           VALUES (?, ?, ?, ?, ?)""",
        (participant_id, json.dumps(params), n_reels, n_waves, noise_count),
    )
    return cursor.lastrowid


def add_reel_waves(conn: sqlite3.Connection, run_id: int, rows: list[tuple]):
    """Bulk insert (reel_id, wave_id, x, y) assignments for a run.

    x/y may be None for reels that are part of the run but not of the map
    (the discourse layer's "no words" row).
    """
    def _f(v):
        return None if v is None else float(v)
    conn.executemany(
        "INSERT INTO reel_waves (run_id, reel_id, wave_id, x, y) VALUES (?, ?, ?, ?, ?)",
        [(run_id, int(r), int(w), _f(x), _f(y)) for r, w, x, y in rows],
    )


def add_wave(conn: sqlite3.Connection, run_id: int, wave_id: int, auto_label: str,
             reel_count: int, session_count: int, first_seen: str, last_seen: str,
             per_session_counts: dict, dwell_share: float, reel_share: float,
             representative_reel_ids: list, centroid: list,
             human_label: str = None):
    conn.execute(
        """INSERT INTO waves (run_id, wave_id, auto_label, human_label, reel_count,
           session_count, first_seen, last_seen, per_session_counts, dwell_share,
           reel_share, representative_reel_ids, centroid)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, wave_id, auto_label, human_label, reel_count, session_count,
         first_seen, last_seen, json.dumps(per_session_counts), dwell_share,
         reel_share, json.dumps([int(x) for x in representative_reel_ids]),
         json.dumps([round(float(x), 6) for x in centroid])),
    )


def _wave_row(row) -> dict:
    d = dict(row)
    for key in ("per_session_counts", "representative_reel_ids", "centroid"):
        if d.get(key):
            d[key] = json.loads(d[key])
    d["label"] = d.get("human_label") or d.get("auto_label")
    return d


def get_wave_run(conn: sqlite3.Connection, run_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM wave_runs WHERE id = ?", (run_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["params"] = json.loads(d["params"]) if d.get("params") else {}
    d["layer"] = run_layer(d)
    return d


def run_layer(run: dict) -> str:
    """'visual' or 'discourse'. Runs from before the discourse layer have no layer key."""
    return (run.get("params") or {}).get("layer", "visual")


def get_latest_wave_run(conn: sqlite3.Connection, participant_id: str,
                        layer: str | None = "visual") -> dict | None:
    """Latest run of one layer (None = any layer)."""
    runs = get_participant_wave_runs(conn, participant_id, layer=layer)
    return runs[0] if runs else None


def get_participant_wave_runs(conn: sqlite3.Connection, participant_id: str,
                              layer: str | None = None) -> list[dict]:
    """A participant's runs, newest first, optionally only one layer."""
    rows = conn.execute(
        "SELECT * FROM wave_runs WHERE participant_id = ? ORDER BY id DESC",
        (participant_id,),
    ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["params"] = json.loads(d["params"]) if d.get("params") else {}
        d["layer"] = run_layer(d)
        if layer is None or d["layer"] == layer:
            out.append(d)
    return out


def get_run_waves(conn: sqlite3.Connection, run_id: int) -> list[dict]:
    """All waves in a run (unclustered row included), largest first."""
    rows = conn.execute(
        "SELECT * FROM waves WHERE run_id = ? ORDER BY reel_count DESC, wave_id",
        (run_id,),
    ).fetchall()
    return [_wave_row(r) for r in rows]


def get_run_reel_waves(conn: sqlite3.Connection, run_id: int,
                       text_layer: str = "visual") -> list[dict]:
    """Every reel in a run with its wave, scroll position, dwell, and session.

    text_layer picks the hover text: "visual" the CLIP text rows (caption first),
    "discourse" the discourse rows (spoken first, never comments).
    """
    if text_layer == "discourse":
        text_sql = """(SELECT text FROM reel_discourse d WHERE d.reel_id = r.id
                       AND d.text_source != 'comments'
                       ORDER BY CASE d.text_source WHEN 'spoken' THEN 0
                                WHEN 'caption' THEN 1 ELSE 2 END LIMIT 1)"""
    else:
        text_sql = """(SELECT text FROM reel_text_clip t WHERE t.reel_id = r.id
                       ORDER BY CASE t.text_source WHEN 'caption' THEN 0
                                WHEN 'ocr' THEN 1 ELSE 2 END LIMIT 1)"""
    rows = conn.execute(
        f"""SELECT rw.reel_id, rw.wave_id, rw.x, rw.y,
                  r.reel_index, r.duration_viewed_sec, r.thumbnail_path, r.session_id,
                  s.session_date, s.source,
                  {text_sql} AS text
           FROM reel_waves rw
           JOIN reels r ON rw.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE rw.run_id = ?
           ORDER BY s.session_date, r.reel_index""",
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def set_wave_human_label(conn: sqlite3.Connection, run_id: int, wave_id: int,
                         label: str | None) -> bool:
    cursor = conn.execute(
        "UPDATE waves SET human_label = ? WHERE run_id = ? AND wave_id = ?",
        (label, run_id, wave_id),
    )
    return cursor.rowcount > 0


# --- Comments (phone path, read off the comment sheet) ---

_COMMENT_FIELDS = ("sheet_spans", "sheet_seconds", "thumb_in_sheet", "confirmed",
                   "sheet_only", "comments", "comments_seen", "frames_read",
                   "attached_comments", "attached_seconds")
_COMMENT_JSON = ("sheet_spans", "comments", "attached_comments")


def _comments_row(row) -> dict:
    d = dict(row)
    for key in _COMMENT_JSON:
        d[key] = json.loads(d[key]) if d.get(key) else []
    return d


def add_reel_comments(conn: sqlite3.Connection, reel_id: int, **data) -> int:
    """Create or update a reel's comment row; only the fields passed change.

    Fields: sheet_spans (list), sheet_seconds, thumb_in_sheet, confirmed, sheet_only,
    comments (list of str), comments_seen, frames_read.
    """
    unknown = set(data) - set(_COMMENT_FIELDS)
    if unknown:
        raise ValueError(f"unknown reel_comments fields: {sorted(unknown)}")
    values = {}
    for key, val in data.items():
        if key in _COMMENT_JSON and val is not None:
            val = json.dumps(val, ensure_ascii=False)
        elif key in ("thumb_in_sheet", "confirmed", "sheet_only") and val is not None:
            val = int(bool(val))
        values[key] = val
    existing = conn.execute("SELECT id FROM reel_comments WHERE reel_id = ?", (reel_id,)).fetchone()
    if existing:
        if values:
            sets = ", ".join(f"{k} = ?" for k in values)
            conn.execute(f"UPDATE reel_comments SET {sets}, updated_at = datetime('now') WHERE reel_id = ?",
                         (*values.values(), reel_id))
        return existing["id"]
    cols = ["reel_id", *values]
    cursor = conn.execute(
        f"INSERT INTO reel_comments ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
        (reel_id, *values.values()),
    )
    return cursor.lastrowid


def get_reel_comments(conn: sqlite3.Connection, reel_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM reel_comments WHERE reel_id = ?", (reel_id,)).fetchone()
    return _comments_row(row) if row else None


def get_session_comments(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT c.*, r.reel_index, r.session_id
           FROM reel_comments c JOIN reels r ON c.reel_id = r.id
           WHERE r.session_id = ? ORDER BY r.reel_index""",
        (session_id,),
    ).fetchall()
    return [_comments_row(r) for r in rows]


def get_participant_comments(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT c.*, r.reel_index, r.session_id
           FROM reel_comments c JOIN reels r ON c.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ? ORDER BY s.session_date, r.reel_index""",
        (participant_id,),
    ).fetchall()
    return [_comments_row(r) for r in rows]


# --- Discourse layer ---

def _discourse_row(row) -> dict:
    d = dict(row)
    if d.get("embedding"):
        d["embedding"] = json.loads(d["embedding"])
    return d


def add_reel_discourse(conn: sqlite3.Connection, reel_id: int, text_source: str, text: str,
                       embedding: list = None, model: str = None, word_count: int = None) -> int:
    """Store (or replace) one text source of a reel's discourse."""
    cursor = conn.execute(
        """INSERT OR REPLACE INTO reel_discourse
           (reel_id, text_source, text, word_count, model, embedding)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (reel_id, text_source, text,
         word_count if word_count is not None else len(text.split()),
         model,
         json.dumps([round(float(x), 6) for x in embedding]) if embedding is not None else None),
    )
    return cursor.lastrowid


def delete_reel_discourse(conn: sqlite3.Connection, reel_id: int, text_source: str):
    conn.execute("DELETE FROM reel_discourse WHERE reel_id = ? AND text_source = ?",
                 (reel_id, text_source))


def get_reel_discourse(conn: sqlite3.Connection, reel_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM reel_discourse WHERE reel_id = ? ORDER BY text_source", (reel_id,)
    ).fetchall()
    return [_discourse_row(r) for r in rows]


def get_session_discourse(conn: sqlite3.Connection, session_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT d.*, r.reel_index, r.session_id
           FROM reel_discourse d JOIN reels r ON d.reel_id = r.id
           WHERE r.session_id = ? ORDER BY r.reel_index, d.text_source""",
        (session_id,),
    ).fetchall()
    return [_discourse_row(r) for r in rows]


def get_participant_discourse(conn: sqlite3.Connection, participant_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT d.*, r.reel_index, r.session_id
           FROM reel_discourse d JOIN reels r ON d.reel_id = r.id
           JOIN sessions s ON r.session_id = s.id
           WHERE s.participant_id = ? ORDER BY s.session_date, r.reel_index, d.text_source""",
        (participant_id,),
    ).fetchall()
    return [_discourse_row(r) for r in rows]


def wipe_participant(conn: sqlite3.Connection, participant_id: str):
    """Delete ALL data for a participant. No confirmation. Respect autonomy."""
    conn.execute("DELETE FROM participants WHERE id = ?", (participant_id,))


def wipe_all(conn: sqlite3.Connection):
    """Nuclear option. Delete everything."""
    for table in ["annotation_corrections", "reel_annotations", "reel_audio_mood", "reel_aesthetics", "reel_ads", "reel_engagement", "reel_audio", "reel_ocr", "reel_transcripts",
                  "reel_waves", "waves", "wave_runs",
                  "reel_discourse", "reel_comments",
                  "reel_text_clip", "reel_dom",
                  "corrections", "tags", "reels",
                  "sessions", "import_items", "imports", "profiles", "participants"]:
        conn.execute(f"DELETE FROM {table}")
