"""
Audio fingerprinting and song identification for screen recordings.

Detects audio reuse across reels — one of the strongest signals of
algorithmic nicheness. Same trending audio in 15 reels = deep in a
content cluster. Cross-category reuse reveals algorithmic bundling.

Two backends:
  - chromaprint/fpcalc (local, default) — fingerprint + cluster
  - shazamio (network, opt-in) — song identification with consent

Uses fpcalc directly via subprocess rather than pyacoustid's Python
bindings to avoid needing chromaprint C extension for decode.
"""

import asyncio
import json
import logging
import shutil
import struct
import tempfile
import wave
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mirror.enrich.audio_utils import check_ffmpeg, ensure_session_audio, load_session_audio, slice_reel_audio

console = Console()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# fpcalc check
# ---------------------------------------------------------------------------

def _check_fpcalc() -> bool:
    """Check if fpcalc (Chromaprint CLI) is available."""
    if shutil.which("fpcalc") is None:
        console.print(
            "[bold red]fpcalc not found.[/bold red]\n"
            "  Install Chromaprint:\n"
            "    macOS:   brew install chromaprint\n"
            "    Ubuntu:  sudo apt install libchromaprint-tools\n"
            "    Windows: download from https://acoustid.org/chromaprint\n"
            "             and add fpcalc.exe to your PATH\n"
            "  Then retry."
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Fingerprint computation via fpcalc
# ---------------------------------------------------------------------------

def _write_temp_wav(audio_array: np.ndarray, sample_rate: int = 16000) -> Path:
    """Write audio array to a temporary WAV file. Caller must delete."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    int16_data = (audio_array * 32768.0).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())

    return tmp_path


def _compute_fingerprint(audio_array: np.ndarray, sample_rate: int = 16000):
    """Compute chromaprint fingerprint via fpcalc -raw.

    Args:
        audio_array: float32 audio samples.
        sample_rate: Sample rate.

    Returns:
        (list[int], float) — integer fingerprint array and duration,
        or None if audio too short or fpcalc fails.
    """
    duration_sec = len(audio_array) / sample_rate
    if duration_sec < 5.0:
        return None

    tmp_path = _write_temp_wav(audio_array, sample_rate)
    try:
        import subprocess
        result = subprocess.run(
            ["fpcalc", "-raw", str(tmp_path)],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 0:
            logger.warning(f"fpcalc failed: {result.stderr[:200]}")
            return None

        # Parse output: DURATION=xx.xx\nFINGERPRINT=123,456,...
        fp_ints = []
        fp_duration = 0.0
        for line in result.stdout.strip().split("\n"):
            if line.startswith("DURATION="):
                fp_duration = float(line.split("=", 1)[1])
            elif line.startswith("FINGERPRINT="):
                raw = line.split("=", 1)[1]
                if raw:
                    fp_ints = [int(x) for x in raw.split(",")]

        if not fp_ints:
            return None

        return (fp_ints, fp_duration)
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Fingerprint similarity
# ---------------------------------------------------------------------------

def _popcount(x: int) -> int:
    """Count set bits in a 32-bit integer."""
    return bin(x & 0xFFFFFFFF).count("1")


def _fingerprint_similarity(fp1: list[int], fp2: list[int]) -> float:
    """Compute similarity between two chromaprint fingerprint arrays.

    Uses sliding-window alignment with Hamming distance on XOR'd integers.
    Returns best similarity across all offsets, range [0.0, 1.0].
    """
    if not fp1 or not fp2:
        return 0.0

    shorter, longer = (fp1, fp2) if len(fp1) <= len(fp2) else (fp2, fp1)
    best_sim = 0.0

    # Slide shorter over longer, checking both positive and negative offsets
    max_offset = len(longer) - len(shorter) + 1
    if max_offset <= 0:
        max_offset = 1

    for offset in range(max_offset):
        overlap = min(len(shorter), len(longer) - offset)
        if overlap < 10:
            continue

        total_bits = overlap * 32
        hamming = 0
        for i in range(overlap):
            hamming += _popcount(shorter[i] ^ longer[offset + i])

        sim = 1.0 - (hamming / total_bits)
        if sim > best_sim:
            best_sim = sim

    return best_sim


# ---------------------------------------------------------------------------
# Union-Find for clustering
# ---------------------------------------------------------------------------

class _UnionFind:
    """Path-compressed union-find with rank."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _cluster_fingerprints(audio_rows: list[dict], threshold: float = 0.80):
    """Cluster fingerprinted reels by audio similarity.

    O(n^2) pairwise comparison — fine for <1000 reels.
    # TODO: LSH pre-filtering for >5000 reels as future optimization.

    Args:
        audio_rows: List of dicts with 'id' and 'fingerprint' keys.
        threshold: Minimum similarity to consider same cluster.

    Returns:
        (cluster_map, sim_map) where:
        - cluster_map: {reel_audio_id: cluster_id}
        - sim_map: {reel_audio_id: best_similarity}
    """
    n = len(audio_rows)
    if n == 0:
        return {}, {}

    uf = _UnionFind(n)
    best_sims = [0.0] * n

    for i in range(n):
        fp_i = audio_rows[i].get("fingerprint")
        if not fp_i:
            continue
        for j in range(i + 1, n):
            fp_j = audio_rows[j].get("fingerprint")
            if not fp_j:
                continue
            sim = _fingerprint_similarity(fp_i, fp_j)
            if sim >= threshold:
                uf.union(i, j)
            if sim > best_sims[i]:
                best_sims[i] = sim
            if sim > best_sims[j]:
                best_sims[j] = sim

    # Build cluster_map with stable cluster IDs from root indices
    cluster_map = {}
    sim_map = {}
    for i in range(n):
        row_id = audio_rows[i]["id"]
        cluster_map[row_id] = uf.find(i)
        sim_map[row_id] = round(best_sims[i], 4)

    return cluster_map, sim_map


# ---------------------------------------------------------------------------
# Session fingerprinting
# ---------------------------------------------------------------------------

def fingerprint_session(session_id: int, threshold: float = 0.80, force: bool = False,
                        db_path: Path = None, data_dir: Path = None,
                        _shared_audio: np.ndarray = None,
                        _shared_wav_path: Path = None) -> dict:
    """Fingerprint all reels in a session and cluster by audio similarity.

    Args:
        session_id: Database session ID.
        threshold: Similarity threshold for clustering.
        force: Re-fingerprint even if data exists.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Stats dict.
    """
    from mirror.db.models import (
        get_connection, get_session_reels, get_reel_audio, add_reel_audio,
    )
    from mirror.enrich.transcribe import _find_session_json, _load_reel_scenes

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    if not check_ffmpeg():
        return {}
    if not _check_fpcalc():
        return {}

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
        return {}

    video_path = Path(source_file)
    console.print(f"\n[bold green]Mirror[/bold green] Fingerprinting session {session_id}")
    console.print(f"  Video: {video_path.name}")
    console.print(f"  Reels: {len(reels)}")

    # Extract audio (or reuse shared audio from orchestrator)
    if _shared_audio is not None and _shared_wav_path is not None:
        wav_path = _shared_wav_path
        full_audio = _shared_audio
    else:
        audio_dir = data_dir / "audio"
        wav_path = ensure_session_audio(video_path, audio_dir)
        full_audio = load_session_audio(wav_path)
    total_audio_sec = len(full_audio) / 16000.0
    console.print(f"  Audio duration: {total_audio_sec:.1f}s")

    # Load scene timestamps
    session_json = _find_session_json(session, data_dir)
    reel_scenes = _load_reel_scenes(session_json, reels, total_audio_sec)

    stats = {"fingerprinted": 0, "skipped_short": 0, "skipped_existing": 0, "failed": 0}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Fingerprinting reels", total=len(reels))

        for reel in reels:
            reel_id = reel["id"]
            reel_idx = reel["reel_index"]

            # Skip if already fingerprinted (unless force)
            if not force:
                with get_connection(db_path) as conn:
                    existing = get_reel_audio(conn, reel_id)
                if existing and existing.get("fingerprint"):
                    stats["skipped_existing"] += 1
                    progress.advance(task)
                    continue

            # Get audio slice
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

            duration = len(audio_slice) / 16000.0
            if duration < 5.0:
                stats["skipped_short"] += 1
                progress.advance(task)
                continue

            # Compute fingerprint
            try:
                result = _compute_fingerprint(audio_slice)
            except Exception as e:
                logger.warning(f"Fingerprint failed for reel {reel_idx}: {e}")
                stats["failed"] += 1
                progress.advance(task)
                continue

            if result is None:
                stats["skipped_short"] += 1
                progress.advance(task)
                continue

            fp_ints, fp_duration = result

            # Store in DB
            with get_connection(db_path) as conn:
                add_reel_audio(
                    conn,
                    reel_id=reel_id,
                    fingerprint=fp_ints,
                    fingerprint_duration_sec=fp_duration,
                )

            stats["fingerprinted"] += 1
            progress.advance(task)

    # Cluster across participant
    participant_id = session.get("participant_id")
    if participant_id:
        _recompute_clusters(participant_id, threshold, db_path)

    # Summary
    console.print(f"\n  Fingerprinted: {stats['fingerprinted']}")
    console.print(f"  Skipped (short): {stats['skipped_short']}")
    console.print(f"  Skipped (existing): {stats['skipped_existing']}")
    if stats["failed"]:
        console.print(f"  Failed: {stats['failed']}")

    return stats


def _recompute_clusters(participant_id: str, threshold: float = 0.80, db_path: Path = None):
    """Recompute audio clusters across ALL reels for a participant.

    Cluster IDs are NOT stable — recomputed on every new session.
    This is correct behavior: clusters are a snapshot, not persistent identities.
    """
    from mirror.db.models import get_connection, get_participant_audio, update_reel_audio_cluster

    with get_connection(db_path) as conn:
        audio_rows = get_participant_audio(conn, participant_id)

    # Filter to rows with fingerprints
    fp_rows = [r for r in audio_rows if r.get("fingerprint")]
    if len(fp_rows) < 2:
        return

    cluster_map, sim_map = _cluster_fingerprints(fp_rows, threshold)

    with get_connection(db_path) as conn:
        for row in fp_rows:
            row_id = row["id"]
            update_reel_audio_cluster(
                conn, row_id,
                cluster_id=cluster_map.get(row_id, 0),
                best_similarity=sim_map.get(row_id, 0.0),
            )

    n_clusters = len(set(cluster_map.values()))
    reuse_count = sum(1 for rid, cid in cluster_map.items()
                      if list(cluster_map.values()).count(cid) > 1)
    console.print(f"  Clusters: {n_clusters} | Reels in shared clusters: {reuse_count}")


def fingerprint_all_sessions(participant_id: str = None, threshold: float = 0.80,
                             force: bool = False, db_path: Path = None,
                             data_dir: Path = None) -> dict:
    """Fingerprint all sessions for a participant (or all participants).

    Args:
        participant_id: Participant ID (None = all participants).
        threshold: Similarity threshold for clustering.
        force: Re-fingerprint even if data exists.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Aggregate stats dict.
    """
    from mirror.db.models import get_connection, get_all_sessions, get_participants

    if participant_id:
        with get_connection(db_path) as conn:
            sessions = get_all_sessions(conn, participant_id)
    else:
        with get_connection(db_path) as conn:
            participants = get_participants(conn)
            sessions = []
            for p in participants:
                sessions.extend(get_all_sessions(conn, p["id"]))

    if not sessions:
        console.print("[yellow]No sessions found.[/yellow]")
        return {}

    console.print(f"\n[bold green]Mirror[/bold green] Fingerprinting sessions")
    console.print(f"  Sessions: {len(sessions)}\n")

    total_stats = {"fingerprinted": 0, "skipped_short": 0, "skipped_existing": 0,
                   "failed": 0, "sessions_processed": 0}

    for session in sessions:
        stats = fingerprint_session(
            session["id"], threshold=threshold, force=force,
            db_path=db_path, data_dir=data_dir,
        )
        if stats:
            total_stats["fingerprinted"] += stats.get("fingerprinted", 0)
            total_stats["skipped_short"] += stats.get("skipped_short", 0)
            total_stats["skipped_existing"] += stats.get("skipped_existing", 0)
            total_stats["failed"] += stats.get("failed", 0)
            total_stats["sessions_processed"] += 1

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Sessions processed: {total_stats['sessions_processed']}")
    console.print(f"  Total fingerprinted: {total_stats['fingerprinted']}")
    if total_stats["failed"]:
        console.print(f"  Total failed: {total_stats['failed']}")
    console.print(
        "\n  Run [bold]mirror analyze profile[/bold] to update profiles with audio data."
    )

    return total_stats


# ---------------------------------------------------------------------------
# Shazam identification (network — opt-in with consent)
# ---------------------------------------------------------------------------

async def _identify_reel(audio_path: Path) -> dict | None:
    """Identify a single audio file via Shazam."""
    from shazamio import Shazam
    shazam = Shazam()
    result = await shazam.recognize(str(audio_path))

    track = result.get("track")
    if not track:
        return None

    return {
        "title": track.get("title"),
        "artist": track.get("subtitle"),
        "genre": (track.get("genres", {}).get("primary") or
                  next(iter(track.get("genres", {}).values()), None)),
        "shazam_id": track.get("key"),
        "shazam_url": track.get("url"),
        "album": track.get("sections", [{}])[0].get("metadata", [{}])[0].get("text")
                 if track.get("sections") else None,
    }


def identify_session(session_id: int, force: bool = False,
                     db_path: Path = None, data_dir: Path = None) -> dict:
    """Identify songs in session reels via Shazam (network call — consent required).

    Args:
        session_id: Database session ID.
        force: Re-identify even if Shazam data exists.
        db_path: Database path override.
        data_dir: Data directory override.

    Returns:
        Stats dict.
    """
    try:
        import shazamio  # noqa: F401
    except ImportError:
        console.print(
            '[bold red]shazamio not installed.[/bold red]\n'
            '  Install it: pip install "counter-ontology-mirror[shazam]"\n'
            '  Or: pip install shazamio>=0.6'
        )
        return {}

    from rich.prompt import Confirm
    consent = Confirm.ask(
        "[bold yellow]Shazam identification requires network access.[/bold yellow]\n"
        "  Audio snippets will be sent to Shazam's servers for identification.\n"
        "  No personal data is attached. Proceed?"
    )
    if not consent:
        console.print("[dim]Cancelled.[/dim]")
        return {}

    from mirror.db.models import (
        get_connection, get_session_reels, get_reel_audio, add_reel_audio,
    )
    from mirror.enrich.transcribe import _find_session_json, _load_reel_scenes

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data"

    if not check_ffmpeg():
        return {}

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

    source_file = session.get("source_file")
    if not source_file or not Path(source_file).exists():
        console.print(f"[red]Source video not found: {source_file}[/red]")
        return {}

    video_path = Path(source_file)
    console.print(f"\n[bold green]Mirror[/bold green] Identifying songs in session {session_id}")

    audio_dir = data_dir / "audio"
    wav_path = ensure_session_audio(video_path, audio_dir)
    full_audio = load_session_audio(wav_path)
    total_audio_sec = len(full_audio) / 16000.0

    session_json = _find_session_json(session, data_dir)
    reel_scenes = _load_reel_scenes(session_json, reels, total_audio_sec)

    stats = {"identified": 0, "not_found": 0, "skipped": 0, "failed": 0}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Identifying songs", total=len(reels))

        for reel in reels:
            reel_id = reel["id"]
            reel_idx = reel["reel_index"]

            # Skip if already identified (unless force)
            if not force:
                with get_connection(db_path) as conn:
                    existing = get_reel_audio(conn, reel_id)
                if existing and existing.get("shazam_track"):
                    stats["skipped"] += 1
                    progress.advance(task)
                    continue

            scene = reel_scenes.get(reel_idx)
            if scene is None:
                stats["failed"] += 1
                progress.advance(task)
                continue

            audio_slice = slice_reel_audio(full_audio, scene["start_sec"], scene["end_sec"])
            if len(audio_slice) < 16000 * 3:  # need at least 3s
                stats["failed"] += 1
                progress.advance(task)
                continue

            # Write temp WAV for Shazam
            tmp_path = _write_temp_wav(audio_slice)
            try:
                track_info = asyncio.run(_identify_reel(tmp_path))
            except Exception as e:
                logger.warning(f"Shazam failed for reel {reel_idx}: {e}")
                stats["failed"] += 1
                progress.advance(task)
                continue
            finally:
                tmp_path.unlink(missing_ok=True)

            if track_info is None:
                stats["not_found"] += 1
                progress.advance(task)
                continue

            # Update or insert
            with get_connection(db_path) as conn:
                existing = get_reel_audio(conn, reel_id)
                if existing:
                    conn.execute(
                        "UPDATE reel_audio SET shazam_track = ? WHERE id = ?",
                        (json.dumps(track_info), existing["id"]),
                    )
                else:
                    add_reel_audio(conn, reel_id=reel_id, shazam_track=track_info)

            stats["identified"] += 1
            progress.advance(task)

    console.print(f"\n  Identified: {stats['identified']}")
    console.print(f"  Not found: {stats['not_found']}")
    console.print(f"  Skipped (existing): {stats['skipped']}")
    if stats["failed"]:
        console.print(f"  Failed: {stats['failed']}")

    return stats
