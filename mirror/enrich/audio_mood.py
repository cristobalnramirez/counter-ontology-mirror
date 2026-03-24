"""
Audio mood classification for reel content.

Extracts spectral features from per-reel audio segments using librosa,
then classifies audio type (speech/music/silence/etc.) and mood
(chill/hype/melancholic/etc.) via rule-based heuristics.

What does your feed SOUND like? Beyond song identification — the vibe.

Works from source video WAV. Requires librosa (optional dependency).
"""

import json
import logging
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mirror.enrich.audio_utils import (
    check_ffmpeg, ensure_session_audio, load_session_audio, slice_reel_audio,
)

console = Console()
logger = logging.getLogger(__name__)

# Sample rate used by audio_utils (16 kHz mono)
_SAMPLE_RATE = 16000

# Lazy-loaded librosa module (import takes ~2-3 seconds)
_librosa = None


def _load_librosa():
    """Lazy-load librosa. Raises ImportError with install instructions."""
    global _librosa
    if _librosa is not None:
        return _librosa
    try:
        import librosa
        _librosa = librosa
        return _librosa
    except ImportError:
        raise ImportError(
            "Audio mood analysis requires librosa.\n"
            "  Install with: pip install counter-ontology-mirror[audio-mood]\n"
            "  Or: pip install librosa>=0.10"
        )


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_audio_features(audio_segment: np.ndarray,
                           sample_rate: int = _SAMPLE_RATE) -> dict | None:
    """Extract spectral features from a single reel's audio segment.

    Args:
        audio_segment: float32 numpy array of audio samples.
        sample_rate: Sample rate in Hz.

    Returns:
        Dict with rms_energy, zero_crossing_rate, spectral_centroid,
        spectral_rolloff, spectral_flatness, tempo_bpm, tempo_confident,
        mfcc (list of 13 floats), or None if segment is too short.
    """
    librosa = _load_librosa()

    if audio_segment is None or len(audio_segment) < sample_rate * 0.5:
        return None  # Less than 0.5s — too short

    y = audio_segment.astype(np.float32)

    # RMS energy (raw — normalized later against session max)
    rms = librosa.feature.rms(y=y)[0]
    rms_energy = float(np.mean(rms))

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    zero_crossing_rate = float(np.mean(zcr))

    # Spectral centroid (Hz)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sample_rate)[0]
    spectral_centroid = float(np.mean(centroid))

    # Spectral rolloff (85th percentile frequency)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sample_rate, roll_percent=0.85)[0]
    spectral_rolloff = float(np.mean(rolloff))

    # Spectral flatness (tonal vs noisy — 6th mood vector dimension)
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    spectral_flatness = float(np.mean(flatness))

    # Tempo (BPM)
    duration_sec = len(y) / sample_rate
    tempo_confident = duration_sec >= 10.0
    try:
        tempo = librosa.beat.tempo(y=y, sr=sample_rate)
        tempo_bpm = float(tempo[0]) if len(tempo) > 0 else None
    except Exception:
        tempo_bpm = None
        tempo_confident = False

    # MFCCs (13 coefficients, mean across time)
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1).tolist()

    return {
        "rms_energy": rms_energy,
        "zero_crossing_rate": zero_crossing_rate,
        "spectral_centroid": spectral_centroid,
        "spectral_rolloff": spectral_rolloff,
        "spectral_flatness": spectral_flatness,
        "tempo_bpm": tempo_bpm,
        "tempo_confident": tempo_confident,
        "mfcc": mfcc_means,
    }


# ---------------------------------------------------------------------------
# Classification (rule-based)
# ---------------------------------------------------------------------------

def classify_audio_type(features: dict) -> str:
    """Classify audio type from spectral features.

    Returns one of: silence, speech_only, music_only, speech_over_music,
    asmr_ambient, hype_loud.
    """
    energy = features["rms_energy"]
    zcr = features["zero_crossing_rate"]
    centroid = features["spectral_centroid"]
    tempo = features.get("tempo_bpm")
    tempo_conf = features.get("tempo_confident", False)

    # silence
    if energy < 0.05:
        return "silence"

    # hype_loud (check early — overrides other classifications)
    if energy > 0.7 and (
        (tempo is not None and tempo > 120) or centroid > 4000
    ):
        return "hype_loud"

    # asmr_ambient
    if energy < 0.15 and centroid < 1500 and not tempo_conf:
        return "asmr_ambient"

    # speech_over_music (both speech features + confident tempo)
    if zcr > 0.08 and tempo_conf and tempo is not None:
        return "speech_over_music"

    # speech_only
    if zcr > 0.08 and centroid < 3000 and not tempo_conf:
        return "speech_only"

    # music_only
    if tempo_conf and zcr < 0.06:
        return "music_only"

    # Fallback — use best guess from strongest signal
    if tempo_conf:
        return "music_only"
    if zcr > 0.06:
        return "speech_only"

    return "music_only"


def classify_mood(features: dict) -> str:
    """Classify audio mood from spectral features.

    Returns one of: chill, hype, melancholic, aggressive, ambient,
    upbeat, neutral.
    """
    energy = features["rms_energy"]
    centroid = features["spectral_centroid"]
    tempo = features.get("tempo_bpm")
    tempo_conf = features.get("tempo_confident", False)

    # ambient
    if energy < 0.2 and not tempo_conf:
        return "ambient"

    # melancholic
    if energy < 0.35 and centroid < 2500:
        return "melancholic"

    # chill
    if energy < 0.4 and (tempo is None or not tempo_conf or tempo < 100):
        return "chill"

    # aggressive
    if energy > 0.6 and centroid > 3500:
        return "aggressive"

    # hype
    if energy > 0.5 and tempo_conf and tempo is not None and tempo > 120:
        return "hype"

    # upbeat
    if (0.3 <= energy <= 0.6 and tempo_conf and tempo is not None
            and tempo > 100 and centroid > 2000):
        return "upbeat"

    return "neutral"


# ---------------------------------------------------------------------------
# Mood vector
# ---------------------------------------------------------------------------

def build_mood_vector(features: dict, normalized_energy: float) -> list[float]:
    """Build a 6D mood vector for clustering.

    Components: [energy, zcr, centroid_norm, rolloff_norm,
                 tempo_norm, spectral_flatness]

    Centroid and rolloff are normalized by Nyquist frequency (8000 Hz for 16kHz).
    Tempo normalized by 200 BPM (practical max).
    """
    nyquist = _SAMPLE_RATE / 2.0
    tempo = features.get("tempo_bpm") or 0.0
    tempo_norm = min(1.0, tempo / 200.0) if features.get("tempo_confident") else 0.0

    return [
        normalized_energy,
        min(1.0, features.get("zero_crossing_rate", 0.0) / 0.2),  # Normalize ZCR
        min(1.0, features.get("spectral_centroid", 0.0) / nyquist),
        min(1.0, features.get("spectral_rolloff", 0.0) / nyquist),
        tempo_norm,
        features.get("spectral_flatness", 0.0),
    ]


# ---------------------------------------------------------------------------
# Session orchestration
# ---------------------------------------------------------------------------

def _find_session_json(session: dict, data_dir: Path) -> dict | None:
    """Find and load the session JSON file for scene timestamps."""
    sessions_dir = data_dir / "sessions"
    if not sessions_dir.exists():
        return None

    session_date = session.get("session_date", "")
    for json_file in sessions_dir.glob("session_*.json"):
        try:
            data = json.loads(json_file.read_text())
            if data.get("session_id") == session.get("id"):
                return data
            if data.get("session_date", "").startswith(session_date[:10]):
                return data
        except (json.JSONDecodeError, OSError):
            continue
    return None


def _load_reel_scenes(session_json: dict | None, reels: list[dict],
                      total_audio_sec: float) -> dict:
    """Extract scene start_sec/end_sec per reel index.

    Same logic as transcribe._load_reel_scenes — duplicated to avoid
    circular imports (transcribe imports from audio_utils, not the reverse).
    """
    scenes = {}

    if session_json and session_json.get("reels"):
        for jr in session_json["reels"]:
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
            dwell = 3.0
        start = cumulative
        end = min(cumulative + dwell, total_audio_sec)
        scenes[reel["reel_index"]] = {"start_sec": start, "end_sec": end}
        cumulative = end
        if cumulative >= total_audio_sec:
            break

    return scenes


def classify_audio_mood_session(session_id: int, force: bool = False,
                                db_path: Path = None,
                                data_dir: Path = None,
                                _shared_audio: np.ndarray = None,
                                _shared_wav_path: Path = None) -> dict:
    """Classify audio mood for all reels in a session.

    Extracts spectral features from per-reel audio segments, classifies
    audio type and mood, stores in reel_audio_mood table.

    Args:
        session_id: Database session ID.
        force: Re-classify even if data exists.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Stats dict: {classified, skipped, failed, silence_count}.
    """
    from mirror.db.models import (
        get_connection, get_session_reels,
        get_reel_audio_mood, add_reel_audio_mood,
    )

    # Check librosa availability early
    _load_librosa()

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

    # Find source video
    source_file = session.get("source_file")
    if not source_file or not Path(source_file).exists():
        console.print(f"[red]Source video not found: {source_file}[/red]")
        console.print("  Audio mood analysis requires the original video file.")
        return {}

    video_path = Path(source_file)
    console.print(f"\n[bold green]Mirror[/bold green] Audio Mood — session {session_id}")
    console.print(f"  Video: {video_path.name}")
    console.print(f"  Reels: {len(reels)}")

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
        full_audio = load_session_audio(wav_path)
    total_audio_sec = len(full_audio) / float(_SAMPLE_RATE)
    console.print(f"  Audio duration: {total_audio_sec:.1f}s")

    # Load scene timestamps
    session_json = _find_session_json(session, data_dir)
    reel_scenes = _load_reel_scenes(session_json, reels, total_audio_sec)

    # Phase 1: Extract raw features for all reels (need session max for normalization)
    raw_results = []  # (reel, features_dict)
    stats = {"classified": 0, "skipped": 0, "failed": 0, "silence_count": 0}

    reels_to_process = []
    for reel in reels:
        if not force:
            with get_connection(db_path) as conn:
                existing = get_reel_audio_mood(conn, reel["id"])
            if existing:
                stats["skipped"] += 1
                continue
        reels_to_process.append(reel)

    if not reels_to_process:
        console.print("  All reels already classified. Use --force to re-classify.")
        return stats

    console.print(f"  Processing {len(reels_to_process)} reels...")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Extracting audio features", total=len(reels_to_process))

        for reel in reels_to_process:
            reel_idx = reel.get("reel_index", 0)
            scene = reel_scenes.get(reel_idx)

            if not scene:
                stats["failed"] += 1
                progress.advance(task)
                continue

            try:
                segment = slice_reel_audio(
                    full_audio, scene["start_sec"], scene["end_sec"],
                    sample_rate=_SAMPLE_RATE,
                )
                if segment is None or len(segment) < _SAMPLE_RATE * 0.5:
                    stats["failed"] += 1
                    progress.advance(task)
                    continue

                features = extract_audio_features(segment, _SAMPLE_RATE)
                if features is None:
                    stats["failed"] += 1
                    progress.advance(task)
                    continue

                raw_results.append((reel, features))
            except Exception as e:
                logger.warning(f"Audio mood extraction failed for reel {reel_idx}: {e}")
                stats["failed"] += 1

            progress.advance(task)

    # Phase 2: Normalize energy against session max
    if raw_results:
        max_energy = max(f["rms_energy"] for _, f in raw_results)
        if max_energy < 1e-6:
            max_energy = 1.0  # Avoid division by zero for silent sessions
    else:
        max_energy = 1.0

    # Phase 3: Classify and store
    with get_connection(db_path) as conn:
        for reel, features in raw_results:
            normalized_energy = features["rms_energy"] / max_energy

            # Use normalized energy for classification
            class_features = dict(features)
            class_features["rms_energy"] = normalized_energy

            audio_type = classify_audio_type(class_features)
            mood_label = classify_mood(class_features)
            mood_vector = build_mood_vector(features, normalized_energy)

            if audio_type == "silence":
                stats["silence_count"] += 1

            add_reel_audio_mood(
                conn,
                reel_id=reel["id"],
                audio_type=audio_type,
                mood_label=mood_label,
                energy=round(normalized_energy, 4),
                tempo_bpm=round(features["tempo_bpm"], 1) if features["tempo_bpm"] else None,
                tempo_confident=features["tempo_confident"],
                spectral_centroid=round(features["spectral_centroid"], 1),
                mood_vector=mood_vector,
            )
            stats["classified"] += 1

    # Summary
    console.print(f"\n  Classified: {stats['classified']}")
    console.print(f"  Skipped (existing): {stats['skipped']}")
    if stats["silence_count"]:
        console.print(f"  Silent reels: {stats['silence_count']}")
    if stats["failed"]:
        console.print(f"  Failed: {stats['failed']}")

    # Audio type breakdown
    if raw_results:
        from collections import Counter
        type_counts = Counter()
        for reel, features in raw_results:
            norm_e = features["rms_energy"] / max_energy
            cf = dict(features)
            cf["rms_energy"] = norm_e
            type_counts[classify_audio_type(cf)] += 1
        types_str = ", ".join(f"{t}: {c}" for t, c in type_counts.most_common())
        console.print(f"  Audio types: {types_str}")

    console.print(
        "\n  Run [bold]mirror analyze profile[/bold] to update your profile "
        "with audio mood data."
    )

    return stats


def classify_audio_mood_all_sessions(participant_id: str = None,
                                      force: bool = False,
                                      db_path: Path = None,
                                      data_dir: Path = None) -> dict:
    """Classify audio mood for all sessions.

    Args:
        participant_id: If provided, only process this participant's sessions.
        force: Re-classify even if data exists.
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

    console.print(f"\n[bold green]Mirror[/bold green] Audio Mood — all sessions")
    if participant_id:
        console.print(f"  Participant: {participant_id}")
    console.print(f"  Sessions: {len(sessions)}\n")

    total_stats = {"classified": 0, "skipped": 0, "failed": 0,
                   "silence_count": 0, "sessions_done": 0}

    for session in sessions:
        stats = classify_audio_mood_session(
            session["id"],
            force=force,
            db_path=db_path,
            data_dir=data_dir,
        )
        if stats:
            total_stats["classified"] += stats.get("classified", 0)
            total_stats["skipped"] += stats.get("skipped", 0)
            total_stats["failed"] += stats.get("failed", 0)
            total_stats["silence_count"] += stats.get("silence_count", 0)
            total_stats["sessions_done"] += 1

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Sessions processed: {total_stats['sessions_done']}")
    console.print(f"  Total classified: {total_stats['classified']}")
    if total_stats["failed"]:
        console.print(f"  Total failed: {total_stats['failed']}")
    console.print(
        "\n  Audio mood analysis complete. Run [bold]mirror analyze profile[/bold] "
        "to update your profile with soundscape data."
    )

    return total_stats
