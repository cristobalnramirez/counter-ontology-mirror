"""
Sponsored content detection for reel frames.

Detects platform-labeled ads ("Sponsored", "Paid partnership with [brand]")
and CTA buttons ("Shop Now", "Learn More") using OCR on targeted screen
regions. Separates the organic algorithmic profile from the paid advertising
profile — these are two different models of you.

IMPORTANT: This module works on RAW frames. It does NOT use mask_frame()
from ui_zones.py because that function blacks out the account_info region
where "Sponsored" text appears.
"""

import json
import logging
import re
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mirror.enrich.ocr import _extract_frame_at, _load_ocr_reader, _get_reel_scene
from mirror.enrich.ui_zones import load_ad_detection_regions

console = Console()
logger = logging.getLogger(__name__)


# CLIP content_type tag -> ad category mapping.
# Based on the current classify.py vocabulary. If classify.py's tag
# vocabulary changes, this dict must be manually updated.
CLIP_TAG_TO_AD_CATEGORY = {
    "fashion": "fashion",
    "beauty": "beauty",
    "tech_gadget": "tech",
    "food": "food_drink",
    "finance": "finance",
    "gaming": "gaming",
    "education": "education",
    "health": "health_wellness",
    "fitness": "health_wellness",
    "travel": "travel",
    "spirituality": "health_wellness",
    "automotive": "automotive",
    "parenting": "family",
    "diy": "home",
    "lifestyle": "lifestyle",
    "music": "entertainment",
    "comedy": "entertainment",
    "dance": "entertainment",
    "sports": "sports",
    "art": "entertainment",
    "pets": "lifestyle",
    "nature": "lifestyle",
    "motivation": "self_improvement",
    "relationship": "lifestyle",
    "news_politics": "media",
    "meme": "entertainment",
    "asmr": "entertainment",
}

# Regex for extracting brand from "Paid partnership with [brand]"
_PAID_PARTNERSHIP_RE = re.compile(
    r"paid\s+partnership\s+with\s+(.+)", re.IGNORECASE
)

# Default config path for ad strings YAML
_AD_STRINGS_PATH = Path(__file__).parent / "config" / "ad_strings.yaml"


def _load_ad_strings(config_path: Path = None) -> dict:
    """Load ad detection target strings from YAML config.

    Returns dict with 'sponsored_labels' and 'cta_strings' lists.
    Falls back to hardcoded defaults if YAML is missing.
    """
    config_path = Path(config_path) if config_path else _AD_STRINGS_PATH

    try:
        import yaml
    except ImportError:
        return _default_ad_strings()

    if not config_path.exists():
        return _default_ad_strings()

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return {
        "sponsored_labels": data.get("sponsored_labels", _default_ad_strings()["sponsored_labels"]),
        "cta_strings": data.get("cta_strings", _default_ad_strings()["cta_strings"]),
    }


def _default_ad_strings() -> dict:
    """Hardcoded fallback ad strings if YAML config is missing."""
    return {
        "sponsored_labels": [
            "Sponsored", "Paid partnership", "Publicidad", "Gesponsert",
            "Sponsorisé", "Patrocinado", "Sponsorizzato", "Gesponsord",
        ],
        "cta_strings": [
            "Shop Now", "Learn More", "Install", "Sign Up", "Book Now",
            "Subscribe", "Get Offer", "Contact Us", "Download", "Apply Now",
        ],
    }


def classify_ad_category(reel: dict) -> str:
    """Map a reel's CLIP content_type tag to an ad category.

    Uses the first (highest-confidence) content_type tag.
    Returns "other" if unmapped.
    """
    tags = reel.get("corrected_tags") or reel.get("raw_tags") or {}
    if isinstance(tags, str):
        tags = json.loads(tags)
    content_type = tags.get("content_type", "")
    return CLIP_TAG_TO_AD_CATEGORY.get(content_type, "other")


def _crop_region(frame: np.ndarray, platform: str,
                 region_name: str) -> np.ndarray | None:
    """Crop a raw frame to a named ad detection region.

    Args:
        frame: BGR numpy array (full-res, NOT masked).
        platform: Platform name (instagram, tiktok, youtube_shorts).
        region_name: Region name (account_info, cta_region).

    Returns:
        Cropped BGR numpy array, or None if region not defined.
    """
    regions = load_ad_detection_regions()
    platform_regions = regions.get(platform)
    if not platform_regions:
        return None

    region = platform_regions.get(region_name)
    if not region:
        return None

    h, w = frame.shape[:2]
    x_pct = region.get("x_pct", [0, 100])
    y_pct = region.get("y_pct", [0, 100])

    x1 = int(x_pct[0] / 100.0 * w)
    x2 = int(x_pct[1] / 100.0 * w)
    y1 = int(y_pct[0] / 100.0 * h)
    y2 = int(y_pct[1] / 100.0 * h)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2]


def _ocr_region(crop: np.ndarray) -> list[tuple[str, float]]:
    """Run easyocr on a cropped region.

    Returns list of (text, confidence) tuples.
    """
    if crop is None:
        return []

    reader = _load_ocr_reader()
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    results = reader.readtext(rgb, detail=1)

    return [(text.strip(), conf) for (_, text, conf) in results if text.strip()]


def _check_sponsored(ocr_results: list[tuple[str, float]],
                     ad_strings: dict) -> tuple[bool, str, str | None, float]:
    """Check OCR results for sponsored labels.

    Returns:
        (is_sponsored, ad_type, ad_brand, best_confidence)
    """
    sponsored_labels = ad_strings.get("sponsored_labels", [])

    best_conf = 0.0
    is_sponsored = False
    ad_type = "organic"
    ad_brand = None

    for text, conf in ocr_results:
        text_lower = text.lower()

        for label in sponsored_labels:
            if label.lower() in text_lower and conf > 0.7:
                is_sponsored = True
                best_conf = max(best_conf, conf)

                # Check for "Paid partnership with [brand]"
                if "paid partnership" in label.lower() or "paid partnership" in text_lower:
                    ad_type = "paid_partnership"
                    match = _PAID_PARTNERSHIP_RE.search(text)
                    if match:
                        ad_brand = match.group(1).strip()
                    else:
                        # Store full text as brand if regex doesn't match cleanly
                        ad_brand = text
                else:
                    # Only upgrade to "sponsored" if not already "paid_partnership"
                    if ad_type != "paid_partnership":
                        ad_type = "sponsored"

    return is_sponsored, ad_type, ad_brand, best_conf


def _check_cta(ocr_results: list[tuple[str, float]],
               ad_strings: dict) -> str | None:
    """Check OCR results for CTA button text.

    Returns the matched CTA string, or None.
    """
    cta_strings = ad_strings.get("cta_strings", [])

    for text, conf in ocr_results:
        text_lower = text.lower()
        for cta in cta_strings:
            if cta.lower() in text_lower and conf > 0.5:
                return cta

    return None


def detect_ads_frame(frame: np.ndarray, platform: str,
                     ad_strings: dict = None) -> dict:
    """Detect ad signals in a single raw frame.

    Args:
        frame: Full-res BGR numpy array (RAW, not masked).
        platform: Platform name.
        ad_strings: Pre-loaded ad strings dict. Loaded from YAML if None.

    Returns:
        Dict with: is_sponsored, ad_type, ad_brand, ad_cta, confidence.
    """
    if ad_strings is None:
        ad_strings = _load_ad_strings()

    # OCR on account info region (where "Sponsored" appears)
    account_crop = _crop_region(frame, platform, "account_info")
    account_ocr = _ocr_region(account_crop)

    is_sponsored, ad_type, ad_brand, sponsored_conf = _check_sponsored(
        account_ocr, ad_strings
    )

    # OCR on CTA region (bottom of frame)
    cta_crop = _crop_region(frame, platform, "cta_region")
    cta_ocr = _ocr_region(cta_crop)
    ad_cta = _check_cta(cta_ocr, ad_strings)

    # Reconcile signals
    if is_sponsored and ad_cta:
        # High confidence: both sponsored label and CTA
        pass  # ad_type already set
    elif not is_sponsored and ad_cta:
        # CTA without sponsored label = possible native ad
        ad_type = "possible_native_ad"
    # else: organic (no signals) or sponsored without CTA (still sponsored)

    return {
        "is_sponsored": is_sponsored,
        "ad_type": ad_type,
        "ad_brand": ad_brand,
        "ad_cta": ad_cta,
        "confidence": sponsored_conf,
    }


def detect_ads_reel(reel: dict, session: dict, data_dir: Path,
                    platform: str, ad_strings: dict = None) -> dict:
    """Detect ad signals for a single reel using 2 frame samples.

    Tries OCR on 2 frames (thumbnail timestamp + 25% through the reel)
    and takes the higher-confidence match.

    Args:
        reel: Reel dict from DB.
        session: Session dict from DB.
        data_dir: Project data directory.
        platform: Platform name.
        ad_strings: Pre-loaded ad strings dict.

    Returns:
        Dict with: is_sponsored, ad_type, ad_brand, ad_cta, ad_category, confidence.
    """
    if ad_strings is None:
        ad_strings = _load_ad_strings()

    source_file = session.get("source_file")
    if not source_file or not Path(source_file).exists():
        return _empty_ad_result(reel)

    video_path = Path(source_file)
    scene = _get_reel_scene(reel, session, data_dir)
    if not scene:
        return _empty_ad_result(reel)

    start_sec = scene["start_sec"]
    end_sec = scene["end_sec"]
    duration = end_sec - start_sec

    # Stay off the comment sheet: a comment saying "paid partnership" is not an ad
    from mirror.ingest.comment_sheet import spans_to_avoid, sheet_free
    spans = spans_to_avoid(reel.get("_comment_sheet"))

    best_result = None

    # Frame 1: near the start (thumbnail timestamp + small offset)
    t1 = sheet_free(start_sec + 0.5, start_sec, end_sec, spans)
    frame1 = _extract_frame_at(video_path, t1) if t1 is not None else None
    if frame1 is not None:
        result1 = detect_ads_frame(frame1, platform, ad_strings)
        best_result = result1

    # Frame 2: 25% through the reel
    if duration > 0.5:
        frame2_sec = sheet_free(start_sec + duration * 0.25, start_sec, end_sec, spans)
        frame2 = _extract_frame_at(video_path, frame2_sec) if frame2_sec is not None else None
        if frame2 is not None:
            result2 = detect_ads_frame(frame2, platform, ad_strings)
            # Take higher-confidence result
            if best_result is None or result2["confidence"] > best_result["confidence"]:
                best_result = result2

    if best_result is None:
        return _empty_ad_result(reel)

    # Add ad category from CLIP tags
    best_result["ad_category"] = classify_ad_category(reel) if best_result["is_sponsored"] else None

    return best_result


def _empty_ad_result(reel: dict) -> dict:
    """Return a default organic result when detection can't run."""
    return {
        "is_sponsored": False,
        "ad_type": "organic",
        "ad_brand": None,
        "ad_cta": None,
        "ad_category": None,
        "confidence": 0.0,
    }


def detect_ads_session(session_id: int, platform: str = "instagram",
                       force: bool = False, db_path: Path = None,
                       data_dir: Path = None) -> dict:
    """Detect ads for all reels in a session.

    Args:
        session_id: Database session ID.
        platform: Social media platform.
        force: Re-detect even if ad data exists.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Stats dict: {processed, ads_found, skipped, failed}.
    """
    from mirror.db.models import (
        get_connection, get_session_reels, get_reel_ad, add_reel_ad,
    )

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    ad_strings = _load_ad_strings()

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

    # Source video is required
    source_file = session.get("source_file")
    if not source_file or not Path(source_file).exists():
        console.print(
            "[yellow]Original video not found — ad detection requires full-res frames.[/yellow]\n"
            "  Re-ingest the video to enable ad detection."
        )
        return {}

    console.print(f"\n[bold green]Mirror[/bold green] Ad Detection — session {session_id}")
    console.print(f"  Reels: {len(reels)}")
    console.print(f"  Platform: {platform}")
    console.print(f"  Video: {Path(source_file).name}")

    stats = {"processed": 0, "ads_found": 0, "skipped": 0, "failed": 0}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Detecting ads", total=len(reels))

        for reel in reels:
            reel_id = reel["id"]

            # Skip if already processed (unless force)
            if not force:
                with get_connection(db_path) as conn:
                    existing = get_reel_ad(conn, reel_id)
                if existing:
                    stats["skipped"] += 1
                    progress.advance(task)
                    continue

            try:
                from mirror.db.models import get_reel_comments
                with get_connection(db_path) as conn:
                    reel = dict(reel, _comment_sheet=get_reel_comments(conn, reel_id))
                result = detect_ads_reel(reel, session, data_dir, platform, ad_strings)

                with get_connection(db_path) as conn:
                    add_reel_ad(
                        conn, reel_id,
                        is_sponsored=result["is_sponsored"],
                        ad_type=result["ad_type"],
                        ad_brand=result.get("ad_brand"),
                        ad_cta=result.get("ad_cta"),
                        ad_category=result.get("ad_category"),
                        platform=platform,
                    )

                stats["processed"] += 1
                if result["is_sponsored"]:
                    stats["ads_found"] += 1

            except Exception as e:
                logger.warning(f"Ad detection failed for reel {reel.get('reel_index')}: {e}")
                stats["failed"] += 1

            progress.advance(task)

    # Summary
    console.print(f"\n  Processed: {stats['processed']}")
    console.print(f"  Ads found: {stats['ads_found']}")
    console.print(f"  Skipped (existing): {stats['skipped']}")
    if stats["failed"]:
        console.print(f"  Failed: {stats['failed']}")

    ad_rate = stats["ads_found"] / stats["processed"] * 100 if stats["processed"] else 0
    console.print(f"  Ad rate: {ad_rate:.1f}%")

    console.print(
        "\n  Run [bold]mirror analyze profile[/bold] to update your profile "
        "with ad separation data."
    )

    return stats


def detect_ads_all_sessions(participant_id: str = None,
                            platform: str = "instagram",
                            force: bool = False,
                            db_path: Path = None,
                            data_dir: Path = None) -> dict:
    """Detect ads for all sessions.

    Args:
        participant_id: If provided, only process this participant's sessions.
        platform: Social media platform.
        force: Re-detect even if data exists.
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

    console.print(f"\n[bold green]Mirror[/bold green] Ad Detection — all sessions")
    if participant_id:
        console.print(f"  Participant: {participant_id}")
    console.print(f"  Sessions: {len(sessions)}")
    console.print(f"  Platform: {platform}\n")

    total_stats = {"processed": 0, "ads_found": 0, "skipped": 0,
                   "failed": 0, "sessions_done": 0}

    for session in sessions:
        stats = detect_ads_session(
            session["id"],
            platform=platform,
            force=force,
            db_path=db_path,
            data_dir=data_dir,
        )
        if stats:
            total_stats["processed"] += stats.get("processed", 0)
            total_stats["ads_found"] += stats.get("ads_found", 0)
            total_stats["skipped"] += stats.get("skipped", 0)
            total_stats["failed"] += stats.get("failed", 0)
            total_stats["sessions_done"] += 1

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Sessions processed: {total_stats['sessions_done']}")
    console.print(f"  Total processed: {total_stats['processed']}")
    console.print(f"  Total ads found: {total_stats['ads_found']}")
    if total_stats["failed"]:
        console.print(f"  Total failed: {total_stats['failed']}")
    console.print(
        "\n  Ad detection complete. Run [bold]mirror analyze profile[/bold] "
        "to update your profile with ad separation data."
    )

    return total_stats
