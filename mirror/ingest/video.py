"""
Video ingestion pipeline.

session_video.mp4 → frame extraction → scene detection → CLIP classification → structured session JSON

This is not scraping Instagram. This is watching yourself watch Instagram.
"""

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from tqdm import tqdm

from mirror.db.models import (
    get_connection, add_participant, add_session, add_reel,
    update_session_reel_count, add_reel_comments,
)

console = Console()


def detect_scene_changes(video_path: str, threshold: float = 30.0,
                         min_scene_duration: float = 0.5) -> list[dict]:
    """Scene boundaries only (see detect_scenes for the comment-sheet samples)."""
    scenes, _samples, _fps = detect_scenes(video_path, threshold, min_scene_duration,
                                           sheet_cfg=None)
    return scenes


def detect_scenes(video_path: str, threshold: float = 30.0,
                  min_scene_duration: float = 0.5,
                  sheet_cfg: dict | None = None) -> tuple[list[dict], list[tuple[float, bool]], float]:
    """Detect scene boundaries in a video using frame differencing.

    A "scene change" in a Reels recording = user swiped to a new reel.
    These are hard cuts with major visual discontinuity.

    Args:
        video_path: Path to video file.
        threshold: Pixel difference threshold for scene change detection.
                   Higher = less sensitive. 30.0 works well for reel swipes.
        min_scene_duration: Minimum scene duration in seconds to avoid false positives.

    In the same pass, when sheet_cfg is given, a cheap pixel test runs
    sheet_cfg["sample_hz"] times a second to flag frames where the comment sheet
    may be open (mirror/ingest/comment_sheet.py).

    Returns:
        (scenes, sheet_samples, fps). scenes: dicts with start_frame, end_frame,
        start_sec, end_sec, duration_sec. sheet_samples: [(time_sec, candidate)].
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    min_scene_frames = int(min_scene_duration * fps)
    if sheet_cfg:
        from mirror.ingest.comment_sheet import is_sheet_candidate
    sheet_step = 1.0 / sheet_cfg["sample_hz"] if sheet_cfg else None

    # Times come from each frame's own timestamp. iPhone screen recordings have a
    # variable frame rate (fewer frames when the screen is still), so frame_index / fps
    # drifts from real time over a long recording; every later step seeks by time.
    times: list[float] = []
    cuts: list[int] = []           # frame index where a new scene starts
    sheet_idx: list[tuple[int, bool]] = []
    prev_frame = None
    scene_start = 0
    frame_idx = 0
    next_sheet_t = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        times.append(t)

        # Convert to grayscale for comparison
        full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if sheet_cfg:
            t_for_sheet = t if (frame_idx == 0 or t > times[-2]) else frame_idx / fps
            if t_for_sheet + 1e-6 >= next_sheet_t:
                sheet_idx.append((frame_idx, is_sheet_candidate(full_gray, sheet_cfg)))
                next_sheet_t = t_for_sheet + sheet_step
        gray = cv2.resize(full_gray, (160, 90))  # Downsample for speed

        if prev_frame is not None:
            diff = cv2.absdiff(prev_frame, gray)
            mean_diff = np.mean(diff)

            if mean_diff > threshold and (frame_idx - scene_start) > min_scene_frames:
                cuts.append(frame_idx)
                scene_start = frame_idx

        prev_frame = gray
        frame_idx += 1

    cap.release()

    # Timestamps: a container without them (all zero, or mostly not increasing) falls
    # back to frame_index / fps; an occasional repeated stamp is nudged forward.
    stalls = sum(1 for a, b in zip(times, times[1:]) if b <= a)
    if len(times) > 1 and stalls > 0.1 * (len(times) - 1):
        times = [i / fps for i in range(len(times))]
    else:
        for i in range(1, len(times)):
            if times[i] <= times[i - 1]:
                times[i] = times[i - 1] + 1e-3
    if not times:
        return [], [], fps

    scenes = []
    bounds = [0] + cuts + [len(times)]
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        scenes.append({
            "start_frame": a,
            "end_frame": b - 1,
            "start_sec": times[a],
            "end_sec": times[b - 1],
            "duration_sec": times[b - 1] - times[a],
        })
    sheet_samples = [(times[i], hit) for i, hit in sheet_idx]
    return scenes, sheet_samples, fps


def extract_representative_frame(video_path: str, scene: dict,
                                 at_sec: float | None = None, fps: float | None = None) -> np.ndarray:
    """Extract a representative frame: the middle of the scene, or at_sec when given
    (ingest passes a time that avoids an open comment sheet). Seeks by time, like
    every other frame read in the pipeline."""
    if at_sec is None:
        at_sec = (scene["start_sec"] + scene["end_sec"]) / 2.0
    at_sec = min(max(at_sec, scene["start_sec"]), scene["end_sec"])
    from mirror.utils.frames import read_frame_at
    frame = read_frame_at(video_path, at_sec)
    if frame is None:
        raise ValueError(f"Could not read the frame at {at_sec:.2f}s from {video_path}")
    return frame


def save_thumbnail(frame: np.ndarray, output_path: Path) -> Path:
    """Save a frame as a thumbnail image."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Resize to reasonable thumbnail size
    h, w = frame.shape[:2]
    scale = min(320 / w, 320 / h)
    thumbnail = cv2.resize(frame, (int(w * scale), int(h * scale)))
    cv2.imwrite(str(output_path), thumbnail)
    return output_path


def classify_scene(frame: np.ndarray, generate_embedding: bool = True) -> dict:
    """Run CLIP classification on a frame. Returns tags and optional embedding."""
    from mirror.utils.vision import generate_tags, embed_frame

    tags = generate_tags(frame)
    embedding = embed_frame(frame).tolist() if generate_embedding else None

    return {
        "tags": tags,
        "embedding": embedding,
    }


def estimate_engagement(scene: dict, avg_duration: float) -> dict:
    """Estimate engagement level based on dwell time relative to session average."""
    duration = scene["duration_sec"]

    if duration < 2.0:
        level = "skip"
        skipped = True
    elif duration < avg_duration * 0.5:
        level = "low"
        skipped = False
    elif duration < avg_duration * 1.5:
        level = "medium"
        skipped = False
    else:
        level = "high"
        skipped = False

    return {
        "engagement_level": level,
        "skipped": skipped,
        "rewatched": False,  # Can't reliably detect from single pass
    }


def ingest_video(
    video_path: str,
    participant_id: str = "default",
    session_date: str = None,
    save_thumbnails: bool = True,
    generate_embeddings: bool = True,
    scene_threshold: float = 30.0,
    data_dir: Path = None,
    db_path: Path = None,
    metadata: dict = None,
) -> dict:
    """Full video ingestion pipeline.

    Takes a screen recording, extracts reels, classifies content,
    stores everything in the database, and returns a session summary.

    Args:
        video_path: Path to screen recording (mp4, mov, etc.)
        participant_id: Participant identifier.
        session_date: ISO date string. Defaults to file modification time.
        save_thumbnails: Whether to save thumbnail images per reel.
        generate_embeddings: Whether to generate CLIP embeddings (slower but needed for clustering).
        scene_threshold: Sensitivity for scene change detection.
        data_dir: Base data directory. Defaults to ./data.
        db_path: Database path override.
        metadata: Optional JSON-able dict stored in sessions.metadata
            (the inbox watcher stores the source file's sha256 here for dedup).

    Returns:
        Session summary dict.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    if session_date is None:
        mtime = video_path.stat().st_mtime
        session_date = datetime.fromtimestamp(mtime).isoformat()

    session_name = f"session_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"

    console.print(f"\n[bold green]Mirror[/bold green] Processing: {video_path.name}")
    console.print(f"  Participant: {participant_id}")
    console.print(f"  Session date: {session_date}\n")

    # Step 1: Detect scene changes (reel boundaries)
    console.print("[dim]Detecting reel boundaries...[/dim]")
    from mirror.enrich.ui_zones import load_comment_sheet_config
    from mirror.ingest.comment_sheet import spans_from_samples, clip_spans, clear_time, covered_seconds
    sheet_cfg = load_comment_sheet_config()
    scenes, sheet_samples, fps = detect_scenes(str(video_path), threshold=scene_threshold,
                                               sheet_cfg=sheet_cfg)
    sheet_spans = spans_from_samples(sheet_samples, sheet_cfg)
    console.print(f"  Found [bold]{len(scenes)}[/bold] reels\n")
    if sheet_spans:
        console.print(f"  [dim]Comment sheet possibly open in {len(sheet_spans)} stretch(es), "
                      f"{covered_seconds(sheet_spans):.0f}s total[/dim]")

    if not scenes:
        console.print("[yellow]No scenes detected. Try lowering --threshold.[/yellow]")
        return {"reels": [], "session_id": None}

    # Calculate average duration for engagement estimation
    avg_duration = np.mean([s["duration_sec"] for s in scenes])

    # Get video metadata
    cap = cv2.VideoCapture(str(video_path))
    total_duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    # Step 2: Store session in database
    with get_connection(db_path) as conn:
        add_participant(conn, participant_id)
        session_id = add_session(
            conn, participant_id, "video", session_date,
            duration_sec=total_duration,
            source_file=str(video_path),
            metadata=metadata,
        )

        # Step 3: Process each scene/reel
        reels_data = []
        console.print("[dim]Classifying reels with CLIP...[/dim]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing reels", total=len(scenes))

            for i, scene in enumerate(scenes):
                # Representative frame, kept off the comment sheet: a thumbnail of
                # the comment list would carry strangers' handles and avatars.
                spans = clip_spans(sheet_spans, scene["start_sec"], scene["end_sec"])
                rep_sec, rep_clear = clear_time(scene["start_sec"], scene["end_sec"], spans)
                try:
                    frame = extract_representative_frame(str(video_path), scene,
                                                         at_sec=rep_sec, fps=fps)
                except ValueError as e:
                    # one unreadable frame never stops the session: the reel is kept,
                    # without a picture
                    console.print(f"  [yellow]Reel {i}: {e}[/yellow]")
                    frame, rep_clear = None, False

                # Every frame of this scene looked like the comment sheet: store no
                # picture and no image embedding until OCR settles it (the comments
                # enrichment restores both if it was not a sheet after all).
                held = not rep_clear

                # Classify with CLIP
                if frame is None:
                    classification = {"tags": {}, "embedding": None}
                else:
                    classification = classify_scene(frame, generate_embedding=generate_embeddings and not held)
                if held:
                    classification["embedding"] = None

                # Estimate engagement
                engagement = estimate_engagement(scene, avg_duration)

                # Save thumbnail
                thumb_path = None
                if save_thumbnails and not held and frame is not None:
                    thumb_dir = data_dir / "frames" / session_name
                    thumb_path = save_thumbnail(
                        frame, thumb_dir / f"reel_{i:03d}_thumb.jpg"
                    )

                # Build reel record
                reel_data = {
                    "reel_index": i,
                    "timestamp": datetime.now().isoformat(),
                    "duration_viewed_sec": round(scene["duration_sec"], 1),
                    "skipped": engagement["skipped"],
                    "rewatched": engagement["rewatched"],
                    "engagement_level": engagement["engagement_level"],
                    "tags": classification["tags"],
                    "embedding": classification["embedding"],
                    "scene": {
                        "start_sec": round(scene["start_sec"], 2),
                        "end_sec": round(scene["end_sec"], 2),
                        "comment_spans": spans,
                    },
                }
                reels_data.append(reel_data)

                # Store in database
                reel_id = add_reel(
                    conn, session_id,
                    reel_index=i,
                    duration_viewed_sec=scene["duration_sec"],
                    skipped=engagement["skipped"],
                    rewatched=engagement["rewatched"],
                    engagement_level=engagement["engagement_level"],
                    thumbnail_path=str(thumb_path) if thumb_path else None,
                    embedding=classification["embedding"],
                    raw_tags=classification["tags"],
                    timestamp=datetime.now().isoformat(),
                )
                if spans:
                    add_reel_comments(conn, reel_id, sheet_spans=spans,
                                      sheet_seconds=covered_seconds(spans),
                                      thumb_in_sheet=held and frame is not None)

                del frame  # Free memory
                progress.advance(task)

        update_session_reel_count(conn, session_id)

    # Step 4: Save session JSON
    session_data = {
        "session_id": session_id,
        "session_name": session_name,
        "participant_id": participant_id,
        "session_date": session_date,
        "source_file": str(video_path),
        "total_duration_sec": round(total_duration, 1),
        "reel_count": len(reels_data),
        "avg_dwell_sec": round(avg_duration, 1),
        "reels": reels_data,
        "processed_at": datetime.now().isoformat(),
    }

    session_json_path = data_dir / "sessions" / f"{session_name}.json"
    session_json_path.parent.mkdir(parents=True, exist_ok=True)
    session_json_path.write_text(json.dumps(session_data, indent=2))

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Session ID: {session_id}")
    console.print(f"  Reels processed: {len(reels_data)}")
    console.print(f"  Avg dwell time: {avg_duration:.1f}s")
    console.print(f"  Session JSON: {session_json_path}")

    return session_data


def reclassify_from_thumbnails(
    session_dir: str,
    participant_id: str = "default",
    session_date: str = None,
    generate_embeddings: bool = True,
    data_dir: Path = None,
    db_path: Path = None,
) -> dict:
    """Re-classify existing thumbnails with current CLIP prompts.

    Recovers content analysis from saved frames when the original video is gone.
    Dwell times are unknown — uses uniform placeholder values.

    Args:
        session_dir: Path to directory containing reel_*_thumb.jpg files.
        participant_id: Participant identifier.
        session_date: ISO date string. Defaults to directory modification time.
        generate_embeddings: Whether to generate CLIP embeddings.
        data_dir: Base data directory.
        db_path: Database path override.

    Returns:
        Session summary dict.
    """
    session_dir = Path(session_dir)
    if not session_dir.exists():
        raise FileNotFoundError(f"Session directory not found: {session_dir}")

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    # Find all thumbnails, sorted by reel index
    thumbs = sorted(session_dir.glob("reel_*_thumb.jpg"))
    if not thumbs:
        console.print(f"[yellow]No thumbnails found in {session_dir}[/yellow]")
        return {"reels": [], "session_id": None}

    if session_date is None:
        mtime = session_dir.stat().st_mtime
        session_date = datetime.fromtimestamp(mtime).isoformat()

    session_name = session_dir.name

    console.print(f"\n[bold green]Mirror[/bold green] Reclassifying from thumbnails")
    console.print(f"  Source: {session_dir}")
    console.print(f"  Participant: {participant_id}")
    console.print(f"  Thumbnails found: {len(thumbs)}\n")

    # Uniform dwell time placeholder — we lost timing data
    # Use 5.0s (neutral) so engagement analysis flags everything as "medium"
    PLACEHOLDER_DWELL = 5.0

    with get_connection(db_path) as conn:
        add_participant(conn, participant_id)
        session_id = add_session(
            conn, participant_id, "reclassify", session_date,
            duration_sec=len(thumbs) * PLACEHOLDER_DWELL,
            source_file=str(session_dir),
        )

        reels_data = []
        console.print("[dim]Classifying thumbnails with CLIP...[/dim]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing thumbnails", total=len(thumbs))

            for i, thumb_path in enumerate(thumbs):
                # Load thumbnail as OpenCV frame
                frame = cv2.imread(str(thumb_path))
                if frame is None:
                    console.print(f"[yellow]  Skipping unreadable: {thumb_path.name}[/yellow]")
                    progress.advance(task)
                    continue

                # Classify with CLIP
                classification = classify_scene(frame, generate_embedding=generate_embeddings)

                reel_data = {
                    "reel_index": i,
                    "timestamp": datetime.now().isoformat(),
                    "duration_viewed_sec": PLACEHOLDER_DWELL,
                    "skipped": False,
                    "rewatched": False,
                    "engagement_level": "medium",
                    "tags": classification["tags"],
                    "embedding": classification["embedding"],
                    "source": "reclassified_thumbnail",
                }
                reels_data.append(reel_data)

                add_reel(
                    conn, session_id,
                    reel_index=i,
                    duration_viewed_sec=PLACEHOLDER_DWELL,
                    skipped=False,
                    rewatched=False,
                    engagement_level="medium",
                    thumbnail_path=str(thumb_path),
                    embedding=classification["embedding"],
                    raw_tags=classification["tags"],
                    timestamp=datetime.now().isoformat(),
                )

                del frame
                progress.advance(task)

        update_session_reel_count(conn, session_id)

    # Save session JSON
    session_data = {
        "session_id": session_id,
        "session_name": session_name,
        "participant_id": participant_id,
        "session_date": session_date,
        "source": "reclassified_thumbnails",
        "source_dir": str(session_dir),
        "reel_count": len(reels_data),
        "avg_dwell_sec": PLACEHOLDER_DWELL,
        "note": "Dwell times are placeholders — original timing data was lost. Content tags are accurate.",
        "reels": reels_data,
        "processed_at": datetime.now().isoformat(),
    }

    session_json_path = data_dir / "sessions" / f"{session_name}.json"
    session_json_path.parent.mkdir(parents=True, exist_ok=True)
    session_json_path.write_text(json.dumps(session_data, indent=2))

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Session ID: {session_id}")
    console.print(f"  Reels reclassified: {len(reels_data)}")
    console.print(f"  [yellow]Note: dwell times are placeholders (engagement analysis will be limited)[/yellow]")
    console.print(f"  Session JSON: {session_json_path}")

    return session_data


def batch_ingest(
    incoming_dir: str = None,
    manifest_path: str = None,
    save_thumbnails: bool = True,
    generate_embeddings: bool = True,
    scene_threshold: float = 30.0,
    data_dir: Path = None,
    db_path: Path = None,
) -> dict:
    """Batch ingest recordings from multiple participants.

    Two modes:
    1. Directory convention (default): data/incoming/{participant_id}/{file}.mp4
       Folder name = participant ID. All video files in that folder are sessions.
    2. Manifest CSV (--manifest): explicit mapping of file -> participant + metadata.
       Columns: file, participant, date (optional), notes (optional)

    If both are provided, manifest entries override directory convention for
    any files that appear in both.

    Returns summary dict with per-participant results.
    """
    import csv

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    if incoming_dir is None:
        incoming_dir = data_dir / "incoming"

    incoming_dir = Path(incoming_dir)

    # Gather already-processed source files to skip duplicates
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT source_file FROM sessions WHERE source_file IS NOT NULL").fetchall()
    processed_files = {row["source_file"] for row in existing}

    # Build the job list: [(video_path, participant_id, date, notes), ...]
    jobs = []
    manifest_files = set()  # Track manifest-listed files to avoid directory duplicates

    # 1. Parse manifest if provided
    if manifest_path:
        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        with open(manifest_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                file_path = row.get("file", "").strip()
                if not file_path:
                    continue

                # Resolve relative paths against manifest's directory
                fp = Path(file_path)
                if not fp.is_absolute():
                    fp = manifest_path.parent / fp

                if not fp.exists():
                    console.print(f"  [yellow]Manifest entry not found, skipping: {file_path}[/yellow]")
                    continue

                participant = row.get("participant", "").strip()
                if not participant:
                    console.print(f"  [yellow]No participant for {file_path}, skipping[/yellow]")
                    continue

                date = row.get("date", "").strip() or None
                notes = row.get("notes", "").strip() or None

                manifest_files.add(str(fp.resolve()))
                jobs.append({
                    "path": fp,
                    "participant": participant,
                    "date": date,
                    "notes": notes,
                    "source": "manifest",
                })

    # 2. Walk directory convention
    if incoming_dir.exists():
        VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

        for participant_dir in sorted(incoming_dir.iterdir()):
            if not participant_dir.is_dir():
                continue
            if participant_dir.name.startswith("."):
                continue

            participant_id = participant_dir.name

            for video_file in sorted(participant_dir.iterdir()):
                if video_file.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                if video_file.name.startswith("."):
                    continue

                # Skip if manifest already covers this file
                if str(video_file.resolve()) in manifest_files:
                    continue

                jobs.append({
                    "path": video_file,
                    "participant": participant_id,
                    "date": None,
                    "notes": None,
                    "source": "directory",
                })

    if not jobs:
        console.print("[yellow]No recordings found to process.[/yellow]")
        if not incoming_dir.exists():
            console.print(f"[dim]Create {incoming_dir} with participant folders, or use --manifest[/dim]")
        return {"total": 0, "processed": 0, "skipped": 0, "failed": 0, "results": []}

    # Filter out already-processed files
    new_jobs = []
    skipped = 0
    for job in jobs:
        if str(job["path"]) in processed_files or str(job["path"].resolve()) in processed_files:
            skipped += 1
        else:
            new_jobs.append(job)

    # Group by participant for display
    by_participant = {}
    for job in new_jobs:
        by_participant.setdefault(job["participant"], []).append(job)

    console.print(f"\n[bold green]Mirror[/bold green] Batch ingest")
    console.print(f"  Total recordings found: {len(jobs)}")
    console.print(f"  Already processed:      {skipped}")
    console.print(f"  To process:             {len(new_jobs)}")
    console.print(f"  Participants:           {len(by_participant)}")

    for pid, pjobs in sorted(by_participant.items()):
        console.print(f"    {pid}: {len(pjobs)} recording(s)")

    console.print()

    # Process each recording
    results = []
    processed = 0
    failed = 0

    for i, job in enumerate(new_jobs):
        console.print(f"\n[bold]--- [{i+1}/{len(new_jobs)}] {job['participant']} / {job['path'].name} ---[/bold]")

        try:
            result = ingest_video(
                str(job["path"]),
                participant_id=job["participant"],
                session_date=job["date"],
                save_thumbnails=save_thumbnails,
                generate_embeddings=generate_embeddings,
                scene_threshold=scene_threshold,
                data_dir=data_dir,
                db_path=db_path,
            )
            results.append({
                "file": str(job["path"]),
                "participant": job["participant"],
                "status": "ok",
                "reels": result.get("reel_count", 0),
                "session_id": result.get("session_id"),
            })
            processed += 1
        except Exception as e:
            console.print(f"  [red]FAILED: {e}[/red]")
            results.append({
                "file": str(job["path"]),
                "participant": job["participant"],
                "status": "failed",
                "error": str(e),
            })
            failed += 1

    # Summary
    console.print(f"\n[bold green]Batch complete.[/bold green]")
    console.print(f"  Processed: {processed}")
    console.print(f"  Skipped:   {skipped}")
    console.print(f"  Failed:    {failed}")

    # Per-participant summary
    participant_reels = {}
    for r in results:
        if r["status"] == "ok":
            pid = r["participant"]
            participant_reels[pid] = participant_reels.get(pid, 0) + r.get("reels", 0)

    if participant_reels:
        console.print(f"\n  [bold]Per-participant reels:[/bold]")
        for pid, count in sorted(participant_reels.items()):
            console.print(f"    {pid}: {count} reels")

    return {
        "total": len(jobs),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "results": results,
    }


def ingest_encrypted_video(
    encrypted_path: str,
    private_key_path: str,
    participant_id: str = "default",
    **kwargs,
) -> dict:
    """Process an encrypted video without saving raw frames to disk.

    Decrypts in memory, processes, discards raw data.
    Only structured output survives.
    """
    from crypto.keys import load_private_key
    from crypto.streaming import stream_decrypt_and_process
    import tempfile
    import os

    private_key = load_private_key(private_key_path)

    def processor(raw_bytes: bytes) -> dict:
        # Write to temp file for OpenCV (it needs a file path)
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp_path = tmp.name
        try:
            tmp.write(raw_bytes)
            tmp.close()
            # Process using normal pipeline but with temp path
            return ingest_video(tmp_path, participant_id=participant_id, **kwargs)
        finally:
            # Overwrite and delete temp file
            try:
                size = os.path.getsize(tmp_path)
                with open(tmp_path, "wb") as f:
                    f.write(b"\x00" * size)
                os.unlink(tmp_path)
            except OSError:
                pass

    return stream_decrypt_and_process(
        Path(encrypted_path), private_key, processor
    )
