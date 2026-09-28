"""
Whisper-based audio transcription for screen recordings.

Captures what content creators are *saying* — a second dimension of
algorithmic profiling beyond CLIP's visual classification.

Uses faster-whisper (CTranslate2 backend) for efficient local inference.
No API calls. No cloud. All local.
"""

import json
import logging
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mirror.enrich.audio_utils import check_ffmpeg, ensure_session_audio, load_session_audio, slice_reel_audio

console = Console()
logger = logging.getLogger(__name__)

_whisper_model = None
_whisper_model_size = None


def _load_whisper(model_size: str = "base"):
    """Lazy-load faster-whisper model. Singleton — only loads once per size."""
    global _whisper_model, _whisper_model_size

    if _whisper_model is not None and _whisper_model_size == model_size:
        return _whisper_model

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        console.print(
            "[bold red]faster-whisper not installed.[/bold red]\n"
            '  Install it: pip install -e ".[transcribe]"\n'
            "  Or: pip install faster-whisper>=1.0"
        )
        raise

    console.print(f"  Loading Whisper model: {model_size}...")
    device = "cuda"
    compute_type = "float16"

    # Fall back to CPU if CUDA not available
    try:
        import torch
        if not torch.cuda.is_available():
            device = "cpu"
            compute_type = "int8"
    except ImportError:
        device = "cpu"
        compute_type = "int8"

    _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    _whisper_model_size = model_size
    console.print(f"  Whisper ready ({device}, {compute_type})")
    return _whisper_model


def transcribe_audio_segment(audio_array: np.ndarray, model_size: str = "base") -> dict:
    """Transcribe a single audio segment via faster-whisper.

    Args:
        audio_array: float32 numpy array (16kHz mono).
        model_size: Whisper model size.

    Returns:
        Dict with transcript text, language, segments, audio stats.
    """
    audio_duration_sec = len(audio_array) / 16000.0

    # Skip very short audio (< 100ms)
    if audio_duration_sec < 0.1:
        return {
            "text": "",
            "language": None,
            "language_probability": 0.0,
            "segments": [],
            "word_count": 0,
            "audio_duration_sec": audio_duration_sec,
            "speech_duration_sec": 0.0,
            "speech_ratio": 0.0,
            "audio_type": "silence",
        }

    model = _load_whisper(model_size)
    segments_iter, info = model.transcribe(
        audio_array,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    # Collect segments
    segments = []
    full_text_parts = []
    speech_duration = 0.0

    for seg in segments_iter:
        segments.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text.strip(),
        })
        full_text_parts.append(seg.text.strip())
        speech_duration += seg.end - seg.start

    full_text = " ".join(full_text_parts)
    word_count = len(full_text.split()) if full_text else 0
    speech_ratio = speech_duration / audio_duration_sec if audio_duration_sec > 0 else 0.0

    # Classify audio type
    if word_count == 0:
        audio_type = "silence"
    elif speech_ratio > 0.5:
        audio_type = "speech"
    elif speech_ratio > 0.1:
        audio_type = "mixed"
    else:
        audio_type = "music"

    return {
        "text": full_text,
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "segments": segments,
        "word_count": word_count,
        "audio_duration_sec": round(audio_duration_sec, 2),
        "speech_duration_sec": round(speech_duration, 2),
        "speech_ratio": round(speech_ratio, 3),
        "audio_type": audio_type,
    }


def transcribe_session(session_id: int, model_size: str = "base", force: bool = False,
                       db_path: Path = None, data_dir: Path = None,
                       _shared_audio: np.ndarray = None,
                       _shared_wav_path: Path = None) -> dict:
    """Transcribe all reels in a session.

    Extracts audio once from the source video, loads scene timestamps
    from the session JSON, slices per-reel, transcribes each, and
    stores results in the database.

    Args:
        session_id: Database session ID.
        model_size: Whisper model size.
        force: Re-transcribe even if transcripts exist.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Dict with session stats.
    """
    from mirror.db.models import (
        get_connection, get_session_reels, get_reel_transcript,
        add_reel_transcript, get_all_sessions,
    )
    from mirror.utils.embeddings import embed_text

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    with get_connection(db_path) as conn:
        # Get session info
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

    # Find source video
    source_file = session.get("source_file")
    if not source_file or not Path(source_file).exists():
        console.print(f"[red]Source video not found: {source_file}[/red]")
        console.print("  Transcription requires the original video file.")
        return {}

    video_path = Path(source_file)
    console.print(f"\n[bold green]Mirror[/bold green] Transcribing session {session_id}")
    console.print(f"  Video: {video_path.name}")
    console.print(f"  Reels: {len(reels)}")

    # Check ffmpeg
    if not check_ffmpeg():
        return {}

    # Extract audio once (or reuse shared audio from orchestrator)
    if _shared_audio is not None and _shared_wav_path is not None:
        wav_path = _shared_wav_path
        full_audio = _shared_audio
    else:
        audio_dir = data_dir / "audio"
        console.print("  Extracting audio...")
        wav_path = ensure_session_audio(video_path, audio_dir)
        console.print(f"  Audio saved: {wav_path.name}")
        full_audio = load_session_audio(wav_path)
    total_audio_sec = len(full_audio) / 16000.0
    console.print(f"  Audio duration: {total_audio_sec:.1f}s")

    # Load scene timestamps from session JSON
    session_json = _find_session_json(session, data_dir)
    reel_scenes = _load_reel_scenes(session_json, reels, total_audio_sec)

    # Transcribe each reel
    stats = {"transcribed": 0, "skipped": 0, "failed": 0, "audio_types": {}}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Transcribing reels", total=len(reels))

        for reel in reels:
            reel_id = reel["id"]
            reel_idx = reel["reel_index"]

            # Skip if already transcribed (unless force)
            if not force:
                with get_connection(db_path) as conn:
                    existing = get_reel_transcript(conn, reel_id)
                if existing:
                    stats["skipped"] += 1
                    progress.advance(task)
                    continue

            # Get audio slice for this reel
            scene = reel_scenes.get(reel_idx)
            if scene is None:
                logger.warning(f"No scene timing for reel {reel_idx}, skipping")
                stats["failed"] += 1
                progress.advance(task)
                continue

            audio_slice = slice_reel_audio(full_audio, scene["start_sec"], scene["end_sec"])

            if len(audio_slice) == 0:
                stats["failed"] += 1
                progress.advance(task)
                continue

            # Transcribe
            try:
                result = transcribe_audio_segment(audio_slice, model_size)
            except Exception as e:
                logger.warning(f"Transcription failed for reel {reel_idx}: {e}")
                stats["failed"] += 1
                progress.advance(task)
                continue

            # Handles never reach the database: motifs, not individual people
            from mirror.utils.privacy import scrub_handles
            result["text"] = scrub_handles(result["text"]) or ""

            # Generate embedding for transcript text
            transcript_embedding = None
            if result["text"]:
                try:
                    transcript_embedding = embed_text(result["text"]).tolist()
                except Exception:
                    pass

            # Store in DB
            with get_connection(db_path) as conn:
                add_reel_transcript(
                    conn,
                    reel_id=reel_id,
                    transcript_text=result["text"],
                    detected_language=result["language"],
                    language_confidence=result["language_probability"],
                    word_count=result["word_count"],
                    transcription_model=model_size,
                    audio_duration_sec=result["audio_duration_sec"],
                    speech_duration_sec=result["speech_duration_sec"],
                    audio_type=result["audio_type"],
                    transcript_embedding=transcript_embedding,
                )

            stats["transcribed"] += 1
            audio_type = result["audio_type"]
            stats["audio_types"][audio_type] = stats["audio_types"].get(audio_type, 0) + 1

            progress.advance(task)

    # Summary
    console.print(f"\n  Transcribed: {stats['transcribed']}")
    console.print(f"  Skipped (existing): {stats['skipped']}")
    if stats["failed"]:
        console.print(f"  Failed: {stats['failed']}")
    if stats["audio_types"]:
        types_str = ", ".join(f"{k}: {v}" for k, v in stats["audio_types"].items())
        console.print(f"  Audio types: {types_str}")

    return stats


def _find_session_json(session: dict, data_dir: Path) -> dict | None:
    """Find and load the session JSON file for scene timestamps."""
    sessions_dir = data_dir / "sessions"
    if not sessions_dir.exists():
        return None

    session_id = session.get("id")
    session_date = session.get("session_date", "")

    # First pass: exact session_id match
    for json_file in sessions_dir.glob("session_*.json"):
        try:
            data = json.loads(json_file.read_text())
            if data.get("session_id") == session_id:
                return data
        except (json.JSONDecodeError, OSError):
            continue

    # Second pass: date prefix fallback (only if no ID match found)
    for json_file in sessions_dir.glob("session_*.json"):
        try:
            data = json.loads(json_file.read_text())
            if data.get("session_date", "").startswith(session_date[:10]):
                return data
        except (json.JSONDecodeError, OSError):
            continue

    return None


def _load_reel_scenes(session_json: dict | None, reels: list[dict],
                      total_audio_sec: float) -> dict:
    """Extract scene start_sec/end_sec per reel index.

    If session JSON has scene data, use it. Otherwise fall back to
    cumulative-duration approximation from reel dwell times.

    Returns:
        Dict mapping reel_index -> {"start_sec": float, "end_sec": float}.
    """
    scenes = {}

    if session_json and session_json.get("reels"):
        json_reels = session_json["reels"]
        for jr in json_reels:
            scene = jr.get("scene")
            if scene and "start_sec" in scene and "end_sec" in scene:
                scenes[jr["reel_index"]] = {
                    "start_sec": scene["start_sec"],
                    "end_sec": scene["end_sec"],
                }

    if scenes:
        return scenes

    # Fallback: cumulative duration approximation
    cumulative = 0.0
    for reel in reels:
        dwell = reel.get("duration_viewed_sec") or 0
        if dwell <= 0:
            dwell = 3.0  # default fallback
        start = cumulative
        end = min(cumulative + dwell, total_audio_sec)
        scenes[reel["reel_index"]] = {"start_sec": start, "end_sec": end}
        cumulative = end
        if cumulative >= total_audio_sec:
            break

    return scenes


def transcribe_all_sessions(participant_id: str, model_size: str = "base",
                            force: bool = False, db_path: Path = None,
                            data_dir: Path = None) -> dict:
    """Transcribe all sessions for a participant.

    Args:
        participant_id: Participant ID.
        model_size: Whisper model size.
        force: Re-transcribe even if transcripts exist.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Aggregate stats dict.
    """
    from mirror.db.models import get_connection, get_all_sessions

    with get_connection(db_path) as conn:
        sessions = get_all_sessions(conn, participant_id)

    if not sessions:
        console.print(f"[yellow]No sessions found for {participant_id}.[/yellow]")
        return {}

    console.print(f"\n[bold green]Mirror[/bold green] Transcribing all sessions for {participant_id}")
    console.print(f"  Sessions: {len(sessions)}\n")

    total_stats = {"transcribed": 0, "skipped": 0, "failed": 0, "sessions_processed": 0}

    for session in sessions:
        stats = transcribe_session(
            session["id"],
            model_size=model_size,
            force=force,
            db_path=db_path,
            data_dir=data_dir,
        )
        if stats:
            total_stats["transcribed"] += stats.get("transcribed", 0)
            total_stats["skipped"] += stats.get("skipped", 0)
            total_stats["failed"] += stats.get("failed", 0)
            total_stats["sessions_processed"] += 1

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Sessions processed: {total_stats['sessions_processed']}")
    console.print(f"  Total transcribed: {total_stats['transcribed']}")
    console.print(f"  Total skipped: {total_stats['skipped']}")
    if total_stats["failed"]:
        console.print(f"  Total failed: {total_stats['failed']}")
    console.print(
        "\n  Run [bold]mirror analyze profile[/bold] to update profiles with transcript data."
    )

    return total_stats
