"""
Engagement metrics OCR extraction.

Extracts visible engagement counts (likes, comments) from reel frames using
targeted OCR on platform-specific screen regions. Classifies counts into
popularity tiers to analyze what caliber of content the algorithm serves you.

"Your political content averages 'large' tier" is a different insight than
"your feed has political content."
"""

import logging
import re
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mirror.enrich.ocr import _extract_frame_at, _load_ocr_reader, _get_reel_scene
from mirror.enrich.ui_zones import load_engagement_regions

console = Console()
logger = logging.getLogger(__name__)


ENGAGEMENT_TIERS = {
    "micro":  (0, 1_000),
    "small":  (1_000, 10_000),
    "medium": (10_000, 100_000),
    "large":  (100_000, 1_000_000),
    "viral":  (1_000_000, float("inf")),
}

TIER_SCORES = {"micro": 1, "small": 2, "medium": 3, "large": 4, "viral": 5}

# Abbreviation regex: "1.2K", "3.4M", "100K", "1.2B"
_ABBREV_RE = re.compile(r"^([\d.]+)\s*([KMBkmb])$")

# Plain integer with optional commas: "892", "1,234"
_PLAIN_INT_RE = re.compile(r"^[\d,]+$")

# "and X others" pattern: "Liked by user and 5,432 others"
_AND_OTHERS_RE = re.compile(r"and\s+([\d,.]+[KMBkmb]?)\s+others")

_MULTIPLIERS = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def parse_engagement_count(text: str) -> int | None:
    """Parse a human-readable engagement count into an integer.

    Handles abbreviations (1.2K, 3.4M), plain numbers (892, 1,234),
    and "and X others" formats. Returns None for unrecognizable input.
    """
    if text is None or not isinstance(text, str) or not text.strip():
        return None

    cleaned = text.strip().replace(",", "")

    # Try abbreviation first: "1.2K", "100M", etc.
    m = _ABBREV_RE.match(cleaned)
    if m:
        num_str, suffix = m.group(1), m.group(2).lower()
        try:
            return round(float(num_str) * _MULTIPLIERS[suffix])
        except (ValueError, KeyError):
            pass

    # Try plain integer: "892", "1234"
    if _PLAIN_INT_RE.match(cleaned):
        try:
            return int(cleaned)
        except ValueError:
            pass

    # Try "and X others" secondary path
    m = _AND_OTHERS_RE.search(text)
    if m:
        return parse_engagement_count(m.group(1))

    return None


def classify_engagement_tier(like_count: int | None) -> str:
    """Classify a like count into an engagement tier."""
    if like_count is None:
        return "unknown"
    for tier, (low, high) in ENGAGEMENT_TIERS.items():
        if low <= like_count < high:
            return tier
    return "unknown"


def _crop_engagement_region(frame: np.ndarray, platform: str,
                            metric: str = "like_count") -> np.ndarray | None:
    """Crop a frame to the engagement metric region for a platform.

    Args:
        frame: BGR numpy array (full-res).
        platform: Platform name (instagram, tiktok, youtube_shorts).
        metric: Metric name (like_count, comment_count).

    Returns:
        Cropped BGR numpy array, or None if region not defined.
    """
    regions = load_engagement_regions()
    platform_regions = regions.get(platform)
    if not platform_regions:
        return None

    metric_region = platform_regions.get(metric)
    if not metric_region:
        return None

    h, w = frame.shape[:2]
    x_pct = metric_region.get("x_pct", [0, 100])
    y_pct = metric_region.get("y_pct", [0, 100])

    x1 = int(x_pct[0] / 100.0 * w)
    x2 = int(x_pct[1] / 100.0 * w)
    y1 = int(y_pct[0] / 100.0 * h)
    y2 = int(y_pct[1] / 100.0 * h)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2]


def _extract_like_count(frame: np.ndarray, platform: str) -> tuple[int | None, float]:
    """Extract a like count from a frame using OCR on the engagement region.

    Args:
        frame: Full-res BGR numpy array.
        platform: Platform name.

    Returns:
        Tuple of (like_count_or_None, best_ocr_confidence).
    """
    crop = _crop_engagement_region(frame, platform, "like_count")
    if crop is None:
        return None, 0.0

    reader = _load_ocr_reader()
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    results = reader.readtext(rgb, detail=1)

    # Filter by confidence
    filtered = [(text, conf) for (_, text, conf) in results if conf >= 0.5]

    if not filtered:
        return None, 0.0

    best_conf = max(conf for _, conf in filtered)
    combined_text = " ".join(text.strip() for text, _ in filtered)

    like_count = parse_engagement_count(combined_text)
    return like_count, best_conf


def extract_engagement_session(session_id: int, platform: str = "instagram",
                               force: bool = False, db_path: Path = None,
                               data_dir: Path = None) -> dict:
    """Extract engagement metrics for all reels in a session.

    Args:
        session_id: Database session ID.
        platform: Social media platform (for region lookup).
        force: Re-extract even if engagement data exists.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Stats dict: {extracted, null_count, skipped, failed}.
    """
    from mirror.db.models import (
        get_connection, get_session_reels, get_reel_engagement, add_reel_engagement,
    )

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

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

    # Source video is required for engagement OCR
    source_file = session.get("source_file")
    if not source_file or not Path(source_file).exists():
        console.print(
            "[yellow]Original video not found — engagement OCR requires full-res frames.[/yellow]\n"
            "  Re-ingest the video to enable engagement extraction."
        )
        return {}

    video_path = Path(source_file)

    console.print(f"\n[bold green]Mirror[/bold green] Engagement OCR — session {session_id}")
    console.print(f"  Reels: {len(reels)}")
    console.print(f"  Platform: {platform}")
    console.print(f"  Video: {video_path.name}")

    stats = {"extracted": 0, "null_count": 0, "skipped": 0, "failed": 0}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Extracting engagement metrics", total=len(reels))

        for reel in reels:
            reel_id = reel["id"]

            # Skip if already processed (unless force)
            if not force:
                with get_connection(db_path) as conn:
                    existing = get_reel_engagement(conn, reel_id)
                if existing:
                    stats["skipped"] += 1
                    progress.advance(task)
                    continue

            try:
                scene = _get_reel_scene(reel, session, data_dir)
                if not scene:
                    stats["failed"] += 1
                    progress.advance(task)
                    continue

                start_sec = scene["start_sec"]
                end_sec = scene["end_sec"]
                duration = end_sec - start_sec

                # Never read a like count off the comment sheet (it would be a comment's)
                from mirror.db.models import get_reel_comments
                from mirror.ingest.comment_sheet import spans_to_avoid, sheet_free
                with get_connection(db_path) as conn:
                    spans = spans_to_avoid(get_reel_comments(conn, reel_id))

                # Primary attempt: start + 1.0s (UI render delay)
                like_count, confidence = None, 0.0
                t1 = sheet_free(start_sec + 1.0, start_sec, end_sec, spans)
                frame = _extract_frame_at(video_path, t1) if t1 is not None else None

                if frame is not None:
                    like_count, confidence = _extract_like_count(frame, platform)

                # Fallback: mid-point of the reel
                if like_count is None and duration > 0:
                    t2 = sheet_free(start_sec + duration / 2, start_sec, end_sec, spans)
                    frame2 = _extract_frame_at(video_path, t2) if t2 is not None else None
                    if frame2 is not None:
                        like_count, confidence = _extract_like_count(frame2, platform)

                tier = classify_engagement_tier(like_count)

                with get_connection(db_path) as conn:
                    add_reel_engagement(
                        conn, reel_id, like_count, tier, platform, confidence,
                    )

                if like_count is not None:
                    stats["extracted"] += 1
                else:
                    stats["null_count"] += 1

            except Exception as e:
                logger.warning(f"Engagement extraction failed for reel {reel.get('reel_index')}: {e}")
                stats["failed"] += 1

            progress.advance(task)

    # Summary
    console.print(f"\n  Extracted: {stats['extracted']}")
    console.print(f"  Null (OCR failed / hidden): {stats['null_count']}")
    console.print(f"  Skipped (existing): {stats['skipped']}")
    if stats["failed"]:
        console.print(f"  Failed: {stats['failed']}")

    console.print(
        "\n  Run [bold]mirror analyze profile[/bold] to update your profile "
        "with engagement data."
    )

    return stats


def extract_engagement_all_sessions(participant_id: str = None,
                                    platform: str = "instagram",
                                    force: bool = False,
                                    db_path: Path = None,
                                    data_dir: Path = None) -> dict:
    """Extract engagement metrics for all sessions.

    Args:
        participant_id: If provided, only process this participant's sessions.
        platform: Social media platform.
        force: Re-extract even if data exists.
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

    console.print(f"\n[bold green]Mirror[/bold green] Engagement OCR — all sessions")
    if participant_id:
        console.print(f"  Participant: {participant_id}")
    console.print(f"  Sessions: {len(sessions)}")
    console.print(f"  Platform: {platform}\n")

    total_stats = {"extracted": 0, "null_count": 0, "skipped": 0,
                   "failed": 0, "sessions_done": 0}

    for session in sessions:
        stats = extract_engagement_session(
            session["id"],
            platform=platform,
            force=force,
            db_path=db_path,
            data_dir=data_dir,
        )
        if stats:
            total_stats["extracted"] += stats.get("extracted", 0)
            total_stats["null_count"] += stats.get("null_count", 0)
            total_stats["skipped"] += stats.get("skipped", 0)
            total_stats["failed"] += stats.get("failed", 0)
            total_stats["sessions_done"] += 1

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Sessions processed: {total_stats['sessions_done']}")
    console.print(f"  Total extracted: {total_stats['extracted']}")
    console.print(f"  Total null: {total_stats['null_count']}")
    if total_stats["failed"]:
        console.print(f"  Total failed: {total_stats['failed']}")
    console.print(
        "\n  Engagement OCR complete. Run [bold]mirror analyze profile[/bold] "
        "to update your profile with engagement data."
    )

    return total_stats
