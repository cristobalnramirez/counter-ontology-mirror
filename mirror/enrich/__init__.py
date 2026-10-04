"""
Enrichment orchestrator — shared resource management for the enrichment modules.

Ensures audio extracted once, easyocr loaded once, memory cleaned between phases.
On an 8GB RAM laptop, cannot hold Whisper + easyocr + CLIP simultaneously.

Usage:
    enrich_session(session_id, features=["all"])
    enrich_session(session_id, features=["transcribe", "ocr", "aesthetics"])
"""

import gc
import logging
from pathlib import Path

from rich.console import Console

console = Console()
logger = logging.getLogger(__name__)

ALL_FEATURES = [
    "transcribe", "ocr", "comments", "audio_id", "engagement", "ads", "aesthetics",
    "audio_mood",
]

# Feature -> optional dependency check
_FEATURE_DEPS = {
    "transcribe": ("faster_whisper", "faster-whisper>=1.0", "transcribe"),
    "ocr": ("easyocr", "easyocr>=1.7", "ocr"),
    "comments": ("easyocr", "easyocr>=1.7", "ocr"),
    "audio_id": ("acoustid", "pyacoustid>=1.3", "audio"),
    "engagement": ("easyocr", "easyocr>=1.7", "ocr"),
    "ads": ("easyocr", "easyocr>=1.7", "ocr"),
    "aesthetics": (None, None, None),  # Core deps only
    "audio_mood": ("librosa", "librosa>=0.10", "audio-mood"),
}


def _check_dep(feature: str) -> tuple[bool, str]:
    """Check if optional dependency for a feature is installed.

    Returns (available, message).
    """
    module_name, package, group = _FEATURE_DEPS.get(feature, (None, None, None))
    if module_name is None:
        return True, ""

    try:
        __import__(module_name)
        return True, ""
    except ImportError:
        msg = (
            f"Skipping {feature}: {package} not installed. "
            f"Install with: pip install counter-ontology-mirror[{group}]"
        )
        return False, msg


def _check_system_dep(feature: str) -> tuple[bool, str]:
    """Check system-level dependencies (ffmpeg, fpcalc)."""
    if feature in ("transcribe", "audio_id", "audio_mood"):
        from mirror.enrich.audio_utils import check_ffmpeg
        if not check_ffmpeg():
            return False, f"Skipping {feature}: ffmpeg not found."
    if feature == "audio_id":
        try:
            from mirror.enrich.audio_id import _check_fpcalc
            if not _check_fpcalc():
                return False, "Skipping audio_id: fpcalc not found."
        except Exception:
            return False, "Skipping audio_id: fpcalc check failed."
    return True, ""


def enrich_session(session_id: int, features: list[str] = None,
                   platform: str = "instagram", force: bool = False,
                   db_path: Path = None, data_dir: Path = None,
                   **kwargs) -> dict:
    """Run multiple enrichment features on a single session.

    Manages shared resources: audio extracted once, easyocr loaded once.
    Memory freed between phases with gc.collect().

    Args:
        session_id: Database session ID.
        features: List of feature names, or ["all"] for everything.
        platform: Social media platform (for engagement/ads regions).
        force: Re-process even if data exists.
        db_path: Database path override.
        data_dir: Data directory override.
        **kwargs: Extra args passed to individual features.

    Returns:
        Dict mapping feature name -> "success" | "skipped" | error message.
    """
    if features is None or "all" in features:
        features = list(ALL_FEATURES)

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    results = {}

    # Pre-check dependencies
    available_features = []
    for feat in features:
        if feat not in ALL_FEATURES:
            results[feat] = f"error: unknown feature '{feat}'"
            continue
        ok, msg = _check_dep(feat)
        if not ok:
            console.print(f"  [yellow]{msg}[/yellow]")
            results[feat] = f"skipped: {msg}"
            continue
        ok, msg = _check_system_dep(feat)
        if not ok:
            console.print(f"  [yellow]{msg}[/yellow]")
            results[feat] = f"skipped: {msg}"
            continue
        available_features.append(feat)

    if not available_features:
        console.print("[yellow]No features available to run.[/yellow]")
        return results

    console.print(
        f"\n[bold green]Mirror[/bold green] Enrichment — session {session_id}"
    )
    console.print(f"  Features: {', '.join(available_features)}")

    # Determine which phases are needed
    audio_features = [f for f in available_features if f in ("transcribe", "audio_id", "audio_mood")]
    ocr_features = [f for f in available_features if f in ("ocr", "comments", "engagement", "ads")]
    vision_features = [f for f in available_features if f in ("aesthetics",)]

    # =========================================================================
    # Phase 1: Audio features (shared audio extraction)
    # =========================================================================
    if audio_features:
        console.print(f"\n  [bold]Phase 1: Audio[/bold] ({', '.join(audio_features)})")

        # Shared audio extraction
        shared_audio = None
        shared_wav_path = None
        try:
            from mirror.db.models import get_connection
            with get_connection(db_path) as conn:
                session = conn.execute(
                    "SELECT * FROM sessions WHERE id = ?", (session_id,)
                ).fetchone()
            if session:
                session = dict(session)
                source_file = session.get("source_file")
                if source_file and Path(source_file).exists():
                    from mirror.enrich.audio_utils import (
                        ensure_session_audio, load_session_audio,
                    )
                    audio_dir = data_dir / "audio"
                    shared_wav_path = ensure_session_audio(
                        Path(source_file), audio_dir
                    )
                    shared_audio = load_session_audio(shared_wav_path)
                    console.print(
                        f"  Audio extracted: {len(shared_audio)/16000:.1f}s"
                    )
        except Exception as e:
            logger.warning(f"Shared audio extraction failed: {e}")

        # Run audio features
        if "transcribe" in audio_features:
            results["transcribe"] = _run_feature(
                "transcribe", session_id, force, db_path, data_dir,
                shared_audio=shared_audio, shared_wav_path=shared_wav_path,
                **kwargs,
            )

        if "audio_id" in audio_features:
            results["audio_id"] = _run_feature(
                "audio_id", session_id, force, db_path, data_dir,
                shared_audio=shared_audio, shared_wav_path=shared_wav_path,
                **kwargs,
            )

        if "audio_mood" in audio_features:
            results["audio_mood"] = _run_feature(
                "audio_mood", session_id, force, db_path, data_dir,
                shared_audio=shared_audio, shared_wav_path=shared_wav_path,
                **kwargs,
            )

        # Free audio memory
        del shared_audio
        del shared_wav_path
        gc.collect()

    # =========================================================================
    # Phase 2: OCR features (shared easyocr reader)
    # =========================================================================
    if ocr_features:
        console.print(f"\n  [bold]Phase 2: OCR[/bold] ({', '.join(ocr_features)})")

        # Pre-warm easyocr singleton (shared across ocr, engagement, ads)
        try:
            from mirror.enrich.ocr import _load_ocr_reader
            _load_ocr_reader()
            console.print("  easyocr reader loaded")
        except Exception as e:
            logger.warning(f"easyocr pre-warm failed: {e}")

        # comments first: it settles which candidate sheet spans are real, so ocr,
        # engagement, and ads only steer around confirmed sheets
        if "comments" in ocr_features:
            results["comments"] = _run_feature(
                "comments", session_id, force, db_path, data_dir,
                platform=platform, **kwargs,
            )

        if "ocr" in ocr_features:
            results["ocr"] = _run_feature(
                "ocr", session_id, force, db_path, data_dir, **kwargs,
            )

        if "engagement" in ocr_features:
            results["engagement"] = _run_feature(
                "engagement", session_id, force, db_path, data_dir,
                platform=platform, **kwargs,
            )

        if "ads" in ocr_features:
            results["ads"] = _run_feature(
                "ads", session_id, force, db_path, data_dir,
                platform=platform, **kwargs,
            )

        # Free OCR model memory: drop the reader singleton, not just collect
        try:
            from mirror.enrich import ocr as _ocr
            _ocr._ocr_reader = None
        except Exception:
            pass
        gc.collect()

        # Reels whose "comment sheet" OCR rejected get the picture ingest held back.
        # CLIP work, so it runs here, after easyocr is gone.
        if "comments" in ocr_features:
            try:
                from mirror.enrich.comments import restore_held_thumbnails
                restore_held_thumbnails(session_id, db_path=db_path, data_dir=data_dir)
            except Exception as e:
                logger.warning(f"Thumbnail restore failed: {e}")
                results["comments"] = f"error: thumbnail restore failed ({e})"

    # =========================================================================
    # Phase 3: Vision features (independent)
    # =========================================================================
    if vision_features:
        console.print(f"\n  [bold]Phase 3: Vision[/bold] ({', '.join(vision_features)})")

        if "aesthetics" in vision_features:
            results["aesthetics"] = _run_feature(
                "aesthetics", session_id, force, db_path, data_dir, **kwargs,
            )

    console.print(
        f"\n[bold green]Enrichment complete.[/bold green]"
    )
    for feat, status in results.items():
        icon = "[green]OK[/green]" if status == "success" else f"[yellow]{status}[/yellow]"
        console.print(f"  {feat}: {icon}")

    console.print(
        "\n  Run [bold]mirror analyze profile[/bold] to update your profile "
        "with new data."
    )

    return results


def _run_feature(feature: str, session_id: int, force: bool,
                 db_path: Path, data_dir: Path,
                 shared_audio=None, shared_wav_path=None,
                 platform: str = "instagram", **kwargs) -> str:
    """Run a single enrichment feature with error isolation."""
    try:
        if feature == "transcribe":
            from mirror.enrich.transcribe import transcribe_session
            model_size = kwargs.get("whisper_model", "base")
            transcribe_session(
                session_id, model_size=model_size, force=force,
                db_path=db_path, data_dir=data_dir,
                _shared_audio=shared_audio, _shared_wav_path=shared_wav_path,
            )

        elif feature == "audio_id":
            from mirror.enrich.audio_id import fingerprint_session
            fingerprint_session(
                session_id, force=force,
                db_path=db_path, data_dir=data_dir,
                _shared_audio=shared_audio, _shared_wav_path=shared_wav_path,
            )

        elif feature == "audio_mood":
            from mirror.enrich.audio_mood import classify_audio_mood_session
            classify_audio_mood_session(
                session_id, force=force,
                db_path=db_path, data_dir=data_dir,
                _shared_audio=shared_audio, _shared_wav_path=shared_wav_path,
            )

        elif feature == "ocr":
            from mirror.enrich.ocr import ocr_session
            ocr_session(
                session_id, force=force,
                db_path=db_path, data_dir=data_dir,
            )

        elif feature == "comments":
            from mirror.enrich.comments import read_comments_session
            read_comments_session(
                session_id, platform=platform, force=force,
                db_path=db_path, data_dir=data_dir,
            )

        elif feature == "engagement":
            from mirror.enrich.engagement_ocr import extract_engagement_session
            extract_engagement_session(
                session_id, platform=platform, force=force,
                db_path=db_path, data_dir=data_dir,
            )

        elif feature == "ads":
            from mirror.enrich.ad_detect import detect_ads_session
            detect_ads_session(
                session_id, platform=platform, force=force,
                db_path=db_path, data_dir=data_dir,
            )

        elif feature == "aesthetics":
            from mirror.enrich.aesthetics import analyze_aesthetics_session
            analyze_aesthetics_session(
                session_id, force=force,
                db_path=db_path, data_dir=data_dir,
            )

        return "success"

    except Exception as e:
        msg = f"error: {e}"
        logger.error(f"Feature {feature} failed on session {session_id}: {e}")
        console.print(f"  [red]{feature}: {msg}[/red]")
        return msg


def enrich_all_sessions(participant_id: str = None, features: list[str] = None,
                        platform: str = "instagram", force: bool = False,
                        db_path: Path = None, data_dir: Path = None,
                        **kwargs) -> dict:
    """Run enrichment across all sessions.

    Args:
        participant_id: If provided, only this participant's sessions.
        features: Feature list or ["all"].
        platform: Social media platform.
        force: Re-process existing data.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Aggregate results dict.
    """
    from mirror.db.models import get_connection, get_all_sessions

    with get_connection(db_path) as conn:
        sessions = get_all_sessions(conn, participant_id)

    if not sessions:
        who = f"for {participant_id}" if participant_id else ""
        console.print(f"[yellow]No sessions found {who}.[/yellow]")
        return {}

    console.print(f"\n[bold green]Mirror[/bold green] Enrichment — all sessions")
    if participant_id:
        console.print(f"  Participant: {participant_id}")
    console.print(f"  Sessions: {len(sessions)}")

    all_results = {}
    for session in sessions:
        sid = session["id"]
        results = enrich_session(
            sid, features=features, platform=platform, force=force,
            db_path=db_path, data_dir=data_dir, **kwargs,
        )
        all_results[sid] = results

    console.print(f"\n[bold green]All sessions enriched.[/bold green]")
    console.print(
        "  Run [bold]mirror analyze profile[/bold] to update your profile "
        "with new data."
    )

    return all_results


def get_enrichment_status(db_path: Path = None) -> list[dict]:
    """Get enrichment status for all sessions.

    Returns list of dicts with session info and boolean flags for each feature.
    """
    from mirror.db.models import get_connection, get_all_sessions, get_session_reels

    with get_connection(db_path) as conn:
        sessions = get_all_sessions(conn)
        status_rows = []

        for session in sessions:
            sid = session["id"]
            reels = get_session_reels(conn, sid)
            if not reels:
                continue

            reel_ids = [r["id"] for r in reels]
            first_reel = reel_ids[0] if reel_ids else None

            def _has_data(table, reel_id):
                if reel_id is None:
                    return False
                row = conn.execute(
                    f"SELECT 1 FROM {table} WHERE reel_id = ? LIMIT 1",
                    (reel_id,),
                ).fetchone()
                return row is not None

            status_rows.append({
                "session_id": sid,
                "source": session.get("source", ""),
                "date": (session.get("session_date") or "")[:10],
                "reels": len(reels),
                "transcribe": _has_data("reel_transcripts", first_reel),
                "ocr": _has_data("reel_ocr", first_reel),
                # comments: every reel with an open sheet has been checked
                "comments": conn.execute(
                    """SELECT COUNT(*) FROM reel_comments c JOIN reels r ON c.reel_id = r.id
                       WHERE r.session_id = ? AND c.confirmed IS NULL""", (sid,)
                ).fetchone()[0] == 0,
                "audio_id": _has_data("reel_audio", first_reel),
                "engagement": _has_data("reel_engagement", first_reel),
                "ads": _has_data("reel_ads", first_reel),
                "aesthetics": _has_data("reel_aesthetics", first_reel),
                "audio_mood": _has_data("reel_audio_mood", first_reel),
            })

    return status_rows
