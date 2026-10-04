"""
OCR extraction for on-screen text in reel frames.

Captures captions, text overlays, meme text, hot takes, product names,
headlines — the textual layer of algorithmic profiling that CLIP can't see.

Uses easyocr (local, multilingual, handles stylized social media text well).
No API calls. No cloud. All local.

One-time model download (~100MB for English) on first use.
"""

import json
import logging
import re
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mirror.enrich.ui_zones import load_zones, mask_frame, draw_zones_debug

console = Console()
logger = logging.getLogger(__name__)

# Lazy-loaded easyocr reader singleton
_ocr_reader = None
OCR_LANGUAGES = ["en", "es"]

# Hashtag regex: # followed by word chars including unicode
_HASHTAG_RE = re.compile(r"#[\w\u0080-\uFFFF]+")


def _load_ocr_reader():
    """Lazy-load easyocr Reader. Singleton — loads once per process."""
    global _ocr_reader

    if _ocr_reader is not None:
        return _ocr_reader

    try:
        import easyocr
    except ImportError:
        console.print(
            "[bold red]easyocr not installed.[/bold red]\n"
            '  Install it: pip install counter-ontology-mirror[ocr]\n'
            "  Or: pip install easyocr>=1.7"
        )
        raise

    console.print("  Loading easyocr model...")
    console.print("  [dim](First run downloads the English + Spanish (Latin script) model. "
                  "This only happens once.)[/dim]")

    try:
        # English + Spanish share easyocr's Latin-script recognizer; with ["en"]
        # alone, accented Spanish text loses its accents or whole words.
        _ocr_reader = easyocr.Reader(OCR_LANGUAGES, gpu=_has_gpu(), verbose=False)
    except Exception as e:
        if "download" in str(e).lower() or "network" in str(e).lower():
            console.print(
                "[bold red]Failed to download easyocr model.[/bold red]\n"
                "  Check your network connection. easyocr needs a one-time\n"
                "  download of ~100MB for the English text detection model.\n"
                f"  Error: {e}"
            )
        raise

    console.print("  easyocr ready.")
    return _ocr_reader


def _has_gpu() -> bool:
    """Check if CUDA GPU is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _extract_frame_at(video_path: Path, timestamp_sec: float) -> np.ndarray | None:
    """Extract a single frame from a video at a given timestamp.

    Args:
        video_path: Path to video file.
        timestamp_sec: Time offset in seconds.

    Returns:
        BGR numpy array, or None if extraction fails.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)
    ret, frame = cap.read()
    cap.release()

    return frame if ret else None


def ocr_frame(frame: np.ndarray, zones: list[dict] = None) -> list[str]:
    """Run OCR on a single frame after applying exclusion zones.

    Args:
        frame: BGR numpy array (OpenCV format).
        zones: UI exclusion zones. If None, loads from default config.

    Returns:
        List of detected text strings (unfiltered, may contain duplicates).
    """
    reader = _load_ocr_reader()

    # Mask UI zones before OCR
    masked = mask_frame(frame, zones)

    # Convert BGR to RGB for easyocr
    rgb = cv2.cvtColor(masked, cv2.COLOR_BGR2RGB)

    # Run OCR
    results = reader.readtext(rgb, detail=0)

    # Filter out very short detections (single characters, noise)
    return [text.strip() for text in results if len(text.strip()) >= 2]


def ocr_reel(reel: dict, session: dict, data_dir: Path,
             zones: list[dict] = None) -> dict:
    """Run OCR on up to 3 sampled frames for a single reel.

    Sampling strategy:
      1. First frame — thumbnail already on disk (don't re-extract)
      2. Middle frame — reel_start + duration/2 from video
      3. 75% frame — reel_start + duration*0.75 from video (catches end-cards, CTAs)

    Deduplicates text across frames using exact string match after lowercasing.

    Args:
        reel: Reel dict from DB (needs id, reel_index, thumbnail_path, duration_viewed_sec).
        session: Session dict from DB (needs source_file, metadata).
        data_dir: Project data directory.
        zones: UI exclusion zones.

    Returns:
        Dict with: extracted_texts, combined_text, text_density, detected_languages,
                   hashtags, frame_count.
    """
    if zones is None:
        zones = load_zones()

    # Open comment sheet: frames there show the comment list, not the reel.
    # (spans and thumb_in_sheet come from reel_comments, written at ingest)
    from mirror.ingest.comment_sheet import spans_to_avoid
    sheet = reel.get("_comment_sheet") or {}
    spans = spans_to_avoid(sheet)

    all_texts = []
    frames_processed = 0

    # --- Frame 1: thumbnail (already on disk) ---
    thumb_path = reel.get("thumbnail_path")
    if thumb_path and Path(thumb_path).exists() and not (sheet.get("thumb_in_sheet") and spans):
        thumb_frame = cv2.imread(str(thumb_path))
        if thumb_frame is not None:
            texts = ocr_frame(thumb_frame, zones)
            all_texts.extend(texts)
            frames_processed += 1

    # --- Frames 2 & 3: extract from video at mid and 75% timestamps ---
    source_file = session.get("source_file")
    video_exists = source_file and Path(source_file).exists()

    if not video_exists and frames_processed == 0:
        # No thumbnail AND no video — nothing to OCR
        return _empty_ocr_result()

    if not video_exists:
        logger.warning(
            "Original video not found — running OCR on thumbnail only. "
            "Re-ingest the video for full OCR coverage."
        )

    if video_exists:
        video_path = Path(source_file)
        scene = _get_reel_scene(reel, session, data_dir)

        if scene:
            reel_start = scene["start_sec"]
            reel_duration = scene["end_sec"] - scene["start_sec"]

            if reel_duration > 0.5:
                from mirror.ingest.comment_sheet import clear_time
                reel_end = scene["end_sec"]
                # Mid frame, then 75% frame, each moved off the comment sheet
                for fraction in (0.5, 0.75):
                    t, clear = clear_time(reel_start, reel_end, spans, fraction)
                    if not clear:
                        continue  # the whole reel is comment sheet: nothing on-screen to read
                    sampled = _extract_frame_at(video_path, t)
                    if sampled is not None:
                        all_texts.extend(ocr_frame(sampled, zones))
                        frames_processed += 1

    # --- Deduplicate ---
    seen = set()
    unique_texts = []
    for text in all_texts:
        key = text.lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique_texts.append(text.strip())

    # --- Compute metrics ---
    combined_text = " ".join(unique_texts)
    text_density = min(1.0, len(seen) / (3.0 * 5.0)) if frames_processed > 0 else 0.0
    # Normalize: if 3 frames each had 5 unique detections = density 1.0

    # --- Extract hashtags ---
    hashtags = _HASHTAG_RE.findall(combined_text)

    # --- Detected languages ---
    # easyocr does not report a language per line; this lists the reader's languages
    # when any text was found.
    detected_languages = []
    if unique_texts:
        detected_languages = list(OCR_LANGUAGES)

    return {
        "extracted_texts": unique_texts,
        "combined_text": combined_text,
        "text_density": round(text_density, 3),
        "detected_languages": detected_languages,
        "hashtags": hashtags,
        "frame_count": frames_processed,
    }


def _empty_ocr_result() -> dict:
    """Return an empty OCR result dict."""
    return {
        "extracted_texts": [],
        "combined_text": "",
        "text_density": 0.0,
        "detected_languages": [],
        "hashtags": [],
        "frame_count": 0,
    }


def _get_reel_scene(reel: dict, session: dict, data_dir: Path) -> dict | None:
    """Get scene start/end timestamps for a reel.

    Checks session JSON for precise scene data, falls back to cumulative
    duration approximation.
    """
    # Try session JSON first
    sessions_dir = data_dir / "sessions"
    if sessions_dir.exists():
        session_id = session.get("id")
        session_date = session.get("session_date", "")

        # First pass: exact session_id match
        matched_data = None
        for json_file in sessions_dir.glob("session_*.json"):
            try:
                data = json.loads(json_file.read_text())
                if data.get("session_id") == session_id:
                    matched_data = data
                    break
            except (json.JSONDecodeError, OSError):
                continue

        # Second pass: date prefix fallback
        if matched_data is None:
            for json_file in sessions_dir.glob("session_*.json"):
                try:
                    data = json.loads(json_file.read_text())
                    if data.get("session_date", "").startswith(session_date[:10]):
                        matched_data = data
                        break
                except (json.JSONDecodeError, OSError):
                    continue

        if matched_data is not None:
            for jr in matched_data.get("reels", []):
                if jr.get("reel_index") == reel.get("reel_index"):
                    scene = jr.get("scene")
                    if scene and "start_sec" in scene and "end_sec" in scene:
                        return scene

    # Fallback: use duration_viewed_sec as an approximation
    dwell = reel.get("duration_viewed_sec") or 0
    if dwell > 0:
        return {"start_sec": 0, "end_sec": dwell}

    return None


def ocr_session(session_id: int, force: bool = False, show_zones: bool = False,
                db_path: Path = None, data_dir: Path = None) -> dict:
    """Run OCR on all reels in a session.

    Args:
        session_id: Database session ID.
        force: Re-run OCR even if reel_ocr rows exist.
        show_zones: Save debug images with exclusion zones drawn.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Stats dict with counts.
    """
    from mirror.db.models import (
        get_connection, get_session_reels, get_reel_ocr, add_reel_ocr,
    )
    from mirror.utils.embeddings import embed_text

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    zones = load_zones()

    with get_connection(db_path) as conn:
        session = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if not session:
            console.print(f"[red]Session {session_id} not found.[/red]")
            return {}
        session = dict(session)

        reels = get_session_reels(conn, session_id)
        if not reels:
            console.print(f"[yellow]Session {session_id} has no reels.[/yellow]")
            return {}

    console.print(f"\n[bold green]Mirror[/bold green] OCR processing session {session_id}")
    console.print(f"  Reels: {len(reels)}")

    source_file = session.get("source_file")
    if source_file and Path(source_file).exists():
        console.print(f"  Video: {Path(source_file).name}")
    else:
        console.print("  [yellow]Original video not found — thumbnail-only OCR.[/yellow]")

    # Debug: save zone visualization for the first reel's thumbnail
    if show_zones:
        _save_zone_debug(reels, zones, data_dir, session_id)

    stats = {"processed": 0, "skipped": 0, "failed": 0, "with_text": 0}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("OCR processing reels", total=len(reels))

        for reel in reels:
            reel_id = reel["id"]

            # Skip if already processed (unless force)
            if not force:
                with get_connection(db_path) as conn:
                    existing = get_reel_ocr(conn, reel_id)
                if existing:
                    stats["skipped"] += 1
                    progress.advance(task)
                    continue

            # Run OCR
            try:
                from mirror.db.models import get_reel_comments
                with get_connection(db_path) as conn:
                    reel = dict(reel, _comment_sheet=get_reel_comments(conn, reel_id))
                result = ocr_reel(reel, session, data_dir, zones)
            except Exception as e:
                logger.warning(f"OCR failed for reel {reel['reel_index']}: {e}")
                stats["failed"] += 1
                progress.advance(task)
                continue

            # Handles never reach the database: motifs, not individual people
            from mirror.utils.privacy import scrub_handles
            result["combined_text"] = scrub_handles(result["combined_text"]) or ""

            # Generate embedding for combined text
            ocr_embedding = None
            if result["combined_text"]:
                try:
                    ocr_embedding = embed_text(result["combined_text"]).tolist()
                except Exception:
                    pass

            # Store in DB
            with get_connection(db_path) as conn:
                add_reel_ocr(
                    conn,
                    reel_id=reel_id,
                    combined_text=result["combined_text"],
                    text_density=result["text_density"],
                    detected_languages=",".join(result["detected_languages"]),
                    hashtags_extracted=",".join(result["hashtags"]),
                    ocr_embedding=ocr_embedding,
                    frame_count=result["frame_count"],
                )

            stats["processed"] += 1
            if result["combined_text"]:
                stats["with_text"] += 1

            progress.advance(task)

    # Summary
    console.print(f"\n  Processed: {stats['processed']}")
    console.print(f"  With text: {stats['with_text']}")
    console.print(f"  Skipped (existing): {stats['skipped']}")
    if stats["failed"]:
        console.print(f"  Failed: {stats['failed']}")

    return stats


def _save_zone_debug(reels: list[dict], zones: list[dict],
                     data_dir: Path, session_id: int):
    """Save a debug image showing exclusion zones on the first reel's thumbnail."""
    for reel in reels:
        thumb_path = reel.get("thumbnail_path")
        if thumb_path and Path(thumb_path).exists():
            frame = cv2.imread(str(thumb_path))
            if frame is not None:
                debug_dir = data_dir / "debug"
                debug_path = debug_dir / f"ocr_zones_session_{session_id}.jpg"
                draw_zones_debug(frame, zones, debug_path)
                console.print(f"  [dim]Zone debug image: {debug_path}[/dim]")
                return


def ocr_all_sessions(participant_id: str = None, force: bool = False,
                     db_path: Path = None, data_dir: Path = None) -> dict:
    """Run OCR on all sessions, optionally filtered by participant.

    Args:
        participant_id: If provided, only process this participant's sessions.
        force: Re-run OCR even if reel_ocr rows exist.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Aggregate stats dict.
    """
    from mirror.db.models import get_connection, get_all_sessions

    with get_connection(db_path) as conn:
        sessions = get_all_sessions(conn, participant_id)

    if not sessions:
        who = f"for {participant_id}" if participant_id else ""
        console.print(f"[yellow]No sessions found {who}.[/yellow]")
        return {}

    console.print(f"\n[bold green]Mirror[/bold green] OCR processing all sessions")
    if participant_id:
        console.print(f"  Participant: {participant_id}")
    console.print(f"  Sessions: {len(sessions)}\n")

    total_stats = {"processed": 0, "skipped": 0, "failed": 0,
                   "with_text": 0, "sessions_done": 0}

    for session in sessions:
        stats = ocr_session(
            session["id"],
            force=force,
            db_path=db_path,
            data_dir=data_dir,
        )
        if stats:
            total_stats["processed"] += stats.get("processed", 0)
            total_stats["skipped"] += stats.get("skipped", 0)
            total_stats["failed"] += stats.get("failed", 0)
            total_stats["with_text"] += stats.get("with_text", 0)
            total_stats["sessions_done"] += 1

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Sessions processed: {total_stats['sessions_done']}")
    console.print(f"  Total reels OCR'd: {total_stats['processed']}")
    console.print(f"  Reels with text: {total_stats['with_text']}")
    if total_stats["failed"]:
        console.print(f"  Total failed: {total_stats['failed']}")
    console.print(
        "\n  OCR complete. Run [bold]mirror analyze profile[/bold] to update "
        "your profile with text overlay data."
    )

    return total_stats
