"""
Schema migration runner — idempotent, bulletproof.

All CREATE TABLE IF NOT EXISTS. No ALTER TABLE.
Called by `mirror setup participant` and first use of any enrichment command.

If a table is outdated, warns the user and suggests:
    mirror wipe + re-ingest.
"""

from pathlib import Path

from rich.console import Console

from mirror.db.models import get_connection

console = Console()


def run_migrations(db_path: Path = None) -> bool:
    """Run all migrations. Returns True if successful.

    This is idempotent — safe to call multiple times.
    get_connection() already executes the full SCHEMA string
    which contains all CREATE TABLE IF NOT EXISTS statements.
    """
    try:
        with get_connection(db_path) as conn:
            # Verify all expected tables exist
            expected_tables = [
                "participants", "sessions", "reels", "tags", "corrections",
                "imports", "import_items", "profiles",
                "reel_transcripts", "reel_ocr", "reel_audio",
                "reel_engagement", "reel_ads", "reel_aesthetics",
                "reel_audio_mood",
                "reel_annotations", "annotation_corrections",
                "reel_dom", "reel_text_clip",
                "wave_runs", "reel_waves", "waves",
                "reel_comments", "reel_discourse",
            ]

            existing = set()
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall():
                existing.add(row[0])

            missing = [t for t in expected_tables if t not in existing]
            if missing:
                console.print(
                    f"[yellow]Warning: tables not created: {', '.join(missing)}[/yellow]"
                )
                console.print(
                    "  This may indicate a schema issue. "
                    "Try: mirror wipe --confirm && re-ingest your data."
                )
                return False

            # Ensure all indexes exist
            _ensure_indexes(conn)

        return True

    except Exception as e:
        console.print(f"[red]Migration failed: {e}[/red]")
        return False


def _ensure_indexes(conn):
    """Create any missing indexes. Idempotent."""
    indexes = [
        "CREATE INDEX IF NOT EXISTS idx_reel_transcripts_reel ON reel_transcripts(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_ocr_reel ON reel_ocr(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_audio_reel ON reel_audio(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_audio_cluster ON reel_audio(cluster_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_engagement_reel ON reel_engagement(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_ads_reel ON reel_ads(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_aesthetics_reel ON reel_aesthetics(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_audio_mood_reel ON reel_audio_mood(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_annotations_reel ON reel_annotations(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_annotations_layer ON reel_annotations(content_layer)",
        "CREATE INDEX IF NOT EXISTS idx_annotation_corrections_annotation ON annotation_corrections(annotation_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_dom_reel ON reel_dom(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_text_clip_reel ON reel_text_clip(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_wave_runs_participant ON wave_runs(participant_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_waves_run ON reel_waves(run_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_comments_reel ON reel_comments(reel_id)",
        "CREATE INDEX IF NOT EXISTS idx_reel_discourse_reel ON reel_discourse(reel_id)",
    ]
    for sql in indexes:
        conn.execute(sql)
