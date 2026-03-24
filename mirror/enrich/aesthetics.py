"""
Visual aesthetic analysis for reel content.

Extracts color palettes, temperature, brightness, saturation, and contrast
from reel thumbnails. Discovers aesthetic clusters in your feed — the visual
style the algorithm has locked you into.

Works from thumbnail JPGs on disk. No source video required.
"""

import json
import logging
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from sklearn.cluster import KMeans

from mirror.enrich.color_utils import rgb_to_hex, hex_to_rgb, rgb_to_lab, lab_distance

console = Console()
logger = logging.getLogger(__name__)

# Conservative content crop defaults (percentages).
# Removes platform UI before color analysis.
_DEFAULT_CROP = {
    "top_pct": 10,
    "bottom_pct": 10,
    "right_pct": 15,
}

# Max LAB distance for normalization (~theoretical max between
# maximally different colors in 8-bit LAB via OpenCV).
_MAX_LAB_DISTANCE = 375.0


def extract_palette(frame: np.ndarray, k: int = 5) -> dict | None:
    """Extract the dominant color palette from a content frame.

    Args:
        frame: BGR numpy array (should be pre-cropped to content area).
        k: Number of dominant colors.

    Returns:
        Dict with dominant_colors, cluster_sizes, and largest_ratio,
        or None if frame is invalid.
    """
    if frame is None or frame.size == 0:
        return None

    # Resize to 150x150 for speed
    small = cv2.resize(frame, (150, 150), interpolation=cv2.INTER_AREA)

    # Convert BGR -> RGB
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3).astype(np.float32)

    # K-means clustering
    kmeans = KMeans(n_clusters=k, n_init=3, max_iter=100, random_state=42)
    kmeans.fit(pixels)

    # Cluster sizes
    labels = kmeans.labels_
    counts = np.bincount(labels, minlength=k)
    total = len(labels)

    # Sort by cluster size (most dominant first)
    order = np.argsort(-counts)
    centers = kmeans.cluster_centers_[order]
    sizes = counts[order]

    # Check for single-color dominance (>85%)
    largest_ratio = sizes[0] / total

    # Convert to hex
    hex_colors = []
    for center in centers:
        r, g, b = int(round(center[0])), int(round(center[1])), int(round(center[2]))
        r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))
        hex_colors.append(rgb_to_hex(r, g, b))

    return {
        "dominant_colors": hex_colors,
        "cluster_sizes": (sizes / total).tolist(),
        "largest_ratio": float(largest_ratio),
    }


def compute_color_metrics(frame: np.ndarray) -> dict:
    """Compute color metrics from a content frame.

    Args:
        frame: BGR numpy array (should be pre-cropped to content area).

    Returns:
        Dict with color_temperature, brightness, saturation, contrast,
        warm_pixel_ratio.
    """
    if frame is None or frame.size == 0:
        return {
            "color_temperature": "neutral",
            "brightness": 0.5,
            "saturation": 0.5,
            "contrast": 0.0,
            "warm_pixel_ratio": 0.0,
        }

    # Resize for speed
    small = cv2.resize(frame, (150, 150), interpolation=cv2.INTER_AREA)

    # Convert to HSV
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    h = hsv[:, :, 0]  # OpenCV hue: 0-179 (half of 0-360°)
    s = hsv[:, :, 1] / 255.0  # Normalize to 0-1
    v = hsv[:, :, 2] / 255.0  # Normalize to 0-1

    # Brightness: mean V
    brightness = float(np.mean(v))

    # Saturation: mean S
    saturation = float(np.mean(s))

    # Contrast: std of V, capped at 1.0
    contrast = min(1.0, float(np.std(v)) * 2.0)  # Scale so 0.5 std = 1.0

    # Color temperature classification
    # OpenCV hue: 0-179 maps to 0-358° (multiply by 2)
    # Warm: 0-60° or 300-360° → OpenCV: 0-30 or 150-179
    # Cool: 180-300° → OpenCV: 90-150
    # Neutral: 60-180° → OpenCV: 30-90
    h_flat = h.flatten()
    warm_mask = (h_flat <= 30) | (h_flat >= 150)
    cool_mask = (h_flat >= 90) & (h_flat < 150)
    # Neutral is everything else: 30 < h < 90

    warm_ratio = float(np.mean(warm_mask))
    cool_ratio = float(np.mean(cool_mask))

    if warm_ratio > cool_ratio and warm_ratio > 0.35:
        temperature = "warm"
    elif cool_ratio > warm_ratio and cool_ratio > 0.35:
        temperature = "cool"
    else:
        temperature = "neutral"

    return {
        "color_temperature": temperature,
        "brightness": round(brightness, 3),
        "saturation": round(saturation, 3),
        "contrast": round(contrast, 3),
        "warm_pixel_ratio": round(warm_ratio, 3),
    }


def compute_color_diversity(hex_colors: list[str]) -> float:
    """Compute color diversity as average pairwise LAB distance, normalized 0-1.

    Args:
        hex_colors: List of hex color strings.

    Returns:
        Diversity score 0-1 (0 = monochromatic, 1 = maximally diverse).
    """
    if len(hex_colors) < 2:
        return 0.0

    labs = []
    for h in hex_colors:
        r, g, b = hex_to_rgb(h)
        labs.append(rgb_to_lab(r, g, b))

    # Average pairwise distance
    total_dist = 0.0
    pairs = 0
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            total_dist += lab_distance(labs[i], labs[j])
            pairs += 1

    avg_dist = total_dist / pairs if pairs > 0 else 0.0

    # Normalize: max practical LAB distance is ~375
    return min(1.0, round(avg_dist / _MAX_LAB_DISTANCE, 3))


def build_aesthetic_vector(metrics: dict, diversity: float) -> list[float]:
    """Build a 6D aesthetic vector for clustering.

    Components: [temperature_numeric, saturation, brightness, contrast,
                 color_diversity, warm_pixel_ratio]
    """
    temp_map = {"warm": 1.0, "neutral": 0.5, "cool": 0.0}
    temp_num = temp_map.get(metrics.get("color_temperature", "neutral"), 0.5)

    return [
        temp_num,
        metrics.get("saturation", 0.5),
        metrics.get("brightness", 0.5),
        metrics.get("contrast", 0.0),
        diversity,
        metrics.get("warm_pixel_ratio", 0.0),
    ]


def _crop_content_area(frame: np.ndarray) -> np.ndarray:
    """Crop a frame to the content area, removing platform UI.

    Uses conservative defaults: top 10%, bottom 10%, right 15%.
    """
    h, w = frame.shape[:2]
    top = int(h * _DEFAULT_CROP["top_pct"] / 100)
    bottom = int(h * (100 - _DEFAULT_CROP["bottom_pct"]) / 100)
    right = int(w * (100 - _DEFAULT_CROP["right_pct"]) / 100)

    return frame[top:bottom, 0:right]


def _name_aesthetic_cluster(centroid: np.ndarray) -> str:
    """Auto-name an aesthetic cluster from its 6D centroid.

    Format: "{temperature}_{brightness}_{saturation}"
    Centroid order: [temp, sat, bright, contrast, diversity, warm_ratio]
    """
    temp_val = centroid[0]
    sat_val = centroid[1]
    bright_val = centroid[2]

    # Temperature
    if temp_val > 0.65:
        temp = "warm"
    elif temp_val < 0.35:
        temp = "cool"
    else:
        temp = "neutral"

    # Brightness
    if bright_val > 0.65:
        bright = "bright"
    elif bright_val < 0.35:
        bright = "dark"
    else:
        bright = "dim"

    # Saturation
    if sat_val > 0.55:
        sat = "vivid"
    elif sat_val < 0.25:
        sat = "muted"
    else:
        sat = "saturated"

    return f"{temp}_{bright}_{sat}"


def cluster_aesthetics(aesthetic_vectors: list[list[float]],
                       min_cluster_size: int = 5) -> dict:
    """Cluster aesthetic vectors using HDBSCAN.

    Args:
        aesthetic_vectors: List of 6D vectors.
        min_cluster_size: Minimum cluster size for HDBSCAN.

    Returns:
        Dict with labels, n_clusters, cluster_names.
    """
    if len(aesthetic_vectors) < min_cluster_size:
        return {
            "labels": [-1] * len(aesthetic_vectors),
            "n_clusters": 0,
            "cluster_names": {},
        }

    vectors = np.array(aesthetic_vectors, dtype=np.float32)

    try:
        import hdbscan
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=2,
            metric="euclidean",
        )
        labels = clusterer.fit_predict(vectors)
    except ImportError:
        logger.warning("hdbscan not installed — skipping aesthetic clustering.")
        return {
            "labels": [-1] * len(aesthetic_vectors),
            "n_clusters": 0,
            "cluster_names": {},
        }

    unique_labels = set(labels)
    unique_labels.discard(-1)
    n_clusters = len(unique_labels)

    # Auto-name clusters from centroids
    cluster_names = {}
    for cid in unique_labels:
        mask = labels == cid
        centroid = vectors[mask].mean(axis=0)
        cluster_names[int(cid)] = _name_aesthetic_cluster(centroid)

    return {
        "labels": labels.tolist(),
        "n_clusters": n_clusters,
        "cluster_names": cluster_names,
    }


def analyze_reel_aesthetics(thumbnail_path: str) -> dict | None:
    """Analyze the visual aesthetics of a single reel from its thumbnail.

    Args:
        thumbnail_path: Path to the reel's thumbnail JPG.

    Returns:
        Dict with palette, metrics, diversity, aesthetic_vector, aesthetic_valid.
        None if thumbnail can't be read.
    """
    path = Path(thumbnail_path)
    if not path.exists():
        return None

    frame = cv2.imread(str(path))
    if frame is None:
        return None

    # Crop to content area (remove UI)
    content = _crop_content_area(frame)
    if content.size == 0:
        return None

    # Extract palette
    palette = extract_palette(content)
    if palette is None:
        return None

    # Check for transition/loading frames
    aesthetic_valid = palette["largest_ratio"] <= 0.85

    # Compute metrics
    metrics = compute_color_metrics(content)

    # Color diversity
    diversity = compute_color_diversity(palette["dominant_colors"])

    # Aesthetic vector
    vector = build_aesthetic_vector(metrics, diversity)

    return {
        "dominant_colors": palette["dominant_colors"],
        "color_temperature": metrics["color_temperature"],
        "brightness": metrics["brightness"],
        "saturation": metrics["saturation"],
        "contrast": metrics["contrast"],
        "color_diversity": diversity,
        "warm_pixel_ratio": metrics["warm_pixel_ratio"],
        "aesthetic_vector": vector,
        "aesthetic_valid": aesthetic_valid,
    }


def analyze_aesthetics_session(session_id: int, force: bool = False,
                               db_path: Path = None,
                               data_dir: Path = None) -> dict:
    """Analyze aesthetics for all reels in a session.

    Works from thumbnail JPGs on disk — no source video required.

    Args:
        session_id: Database session ID.
        force: Re-analyze even if data exists.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Stats dict: {processed, skipped, failed, invalid_frames}.
    """
    from mirror.db.models import (
        get_connection, get_session_reels, get_reel_aesthetic, add_reel_aesthetic,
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

    console.print(f"\n[bold green]Mirror[/bold green] Aesthetic Analysis — session {session_id}")
    console.print(f"  Reels: {len(reels)}")

    stats = {"processed": 0, "skipped": 0, "failed": 0, "invalid_frames": 0}

    # Phase 1: Extract per-reel aesthetics
    all_vectors = []
    reel_results = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Analyzing aesthetics", total=len(reels))

        for reel in reels:
            reel_id = reel["id"]

            if not force:
                with get_connection(db_path) as conn:
                    existing = get_reel_aesthetic(conn, reel_id)
                if existing:
                    stats["skipped"] += 1
                    progress.advance(task)
                    continue

            thumb = reel.get("thumbnail_path")
            if not thumb or not Path(thumb).exists():
                stats["failed"] += 1
                progress.advance(task)
                continue

            try:
                result = analyze_reel_aesthetics(thumb)
                if result is None:
                    stats["failed"] += 1
                    progress.advance(task)
                    continue

                reel_results.append((reel_id, result))
                if result["aesthetic_valid"]:
                    all_vectors.append(result["aesthetic_vector"])
                else:
                    stats["invalid_frames"] += 1

                stats["processed"] += 1

            except Exception as e:
                logger.warning(f"Aesthetic analysis failed for reel {reel.get('reel_index')}: {e}")
                stats["failed"] += 1

            progress.advance(task)

    # Phase 2: Cluster aesthetic vectors
    cluster_result = {"labels": [], "n_clusters": 0, "cluster_names": {}}
    if len(all_vectors) >= 5:
        cluster_result = cluster_aesthetics(all_vectors)

    # Phase 3: Store results
    valid_idx = 0
    with get_connection(db_path) as conn:
        for reel_id, result in reel_results:
            cluster_id = None
            if result["aesthetic_valid"] and valid_idx < len(cluster_result["labels"]):
                label = cluster_result["labels"][valid_idx]
                cluster_id = label if label >= 0 else None
                valid_idx += 1

            add_reel_aesthetic(
                conn, reel_id,
                dominant_colors=result["dominant_colors"],
                color_temperature=result["color_temperature"],
                brightness=result["brightness"],
                saturation=result["saturation"],
                contrast=result["contrast"],
                color_diversity=result["color_diversity"],
                aesthetic_cluster_id=cluster_id,
                aesthetic_valid=result["aesthetic_valid"],
            )

    # Summary
    console.print(f"\n  Processed: {stats['processed']}")
    console.print(f"  Skipped (existing): {stats['skipped']}")
    console.print(f"  Invalid frames: {stats['invalid_frames']}")
    if stats["failed"]:
        console.print(f"  Failed: {stats['failed']}")
    if cluster_result["n_clusters"] > 0:
        console.print(f"  Aesthetic clusters: {cluster_result['n_clusters']}")
        for cid, name in cluster_result["cluster_names"].items():
            console.print(f"    Cluster {cid}: {name}")

    console.print(
        "\n  Run [bold]mirror analyze profile[/bold] to update your profile "
        "with aesthetic data."
    )

    return stats


def analyze_aesthetics_all_sessions(participant_id: str = None,
                                     force: bool = False,
                                     db_path: Path = None,
                                     data_dir: Path = None) -> dict:
    """Analyze aesthetics for all sessions.

    Args:
        participant_id: If provided, only process this participant's sessions.
        force: Re-analyze even if data exists.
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

    console.print(f"\n[bold green]Mirror[/bold green] Aesthetic Analysis — all sessions")
    if participant_id:
        console.print(f"  Participant: {participant_id}")
    console.print(f"  Sessions: {len(sessions)}\n")

    total_stats = {"processed": 0, "skipped": 0, "failed": 0,
                   "invalid_frames": 0, "sessions_done": 0}

    for session in sessions:
        stats = analyze_aesthetics_session(
            session["id"],
            force=force,
            db_path=db_path,
            data_dir=data_dir,
        )
        if stats:
            total_stats["processed"] += stats.get("processed", 0)
            total_stats["skipped"] += stats.get("skipped", 0)
            total_stats["failed"] += stats.get("failed", 0)
            total_stats["invalid_frames"] += stats.get("invalid_frames", 0)
            total_stats["sessions_done"] += 1

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Sessions processed: {total_stats['sessions_done']}")
    console.print(f"  Total processed: {total_stats['processed']}")
    if total_stats["failed"]:
        console.print(f"  Total failed: {total_stats['failed']}")
    console.print(
        "\n  Aesthetic analysis complete. Run [bold]mirror analyze profile[/bold] "
        "to update your profile with aesthetic data."
    )

    return total_stats
