"""
Inbox watcher: monitors a folder and auto-ingests whatever lands in it.

Phone recordings (.mp4/.mov/.m4v), usually synced by iCloud for Windows:
    ingest -> enrich (OCR, Whisper, engagement, ads, aesthetics, audio mood)
           -> text-clip (CLIP text embeddings of OCR + transcript)
           -> delete the source video
Deletion comes last because OCR needs full-resolution frames from the video. It only
happens when ingest and text-clip succeeded and enrichment had no errors; otherwise
the video is kept in the archive and the reason is printed. --keep-video always keeps it.

MirrorGlass exports (.zip/.json) go to `ingest_browser_session()`, the same function
`mirror ingest browser` uses.

Usage:
    mirror watch -p me                      # Windows: iCloudDrive/Mirror/inbox by default
    mirror watch -p me --inbox ~/mirror-inbox/
"""

import hashlib
import json
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console

console = Console()

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}
BROWSER_EXTENSIONS = {".zip", ".json"}  # MirrorGlass exports
WATCHED_EXTENSIONS = VIDEO_EXTENSIONS | BROWSER_EXTENSIONS
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Text-producing features: their output feeds visual waves and cannot be
# recomputed once the video is gone, so a skip blocks deletion too.
_TEXT_FEATURES = ("ocr", "transcribe")
# Share of a session's reels that must have stored rows before the video can go.
# Features catch errors per reel and still report "success", so the status string
# alone cannot be trusted (a model that fails to load fails every reel).
MIN_TEXT_COVERAGE = 0.9

_MIRROR_SESSION_RE = re.compile(
    r"^mirror_session_(\d{4}-\d{2}-\d{2})[T_ ](\d{2})[-:.](\d{2})[-:.](\d{2})"
    r"(?:[.,]\d+)?(Z|[+-]\d{2}[-:]?\d{2})?", re.IGNORECASE)
_RPREPLAY_RE = re.compile(r"^RPReplay_Final(\d{9,11})", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Paths, dates, hashes
# ---------------------------------------------------------------------------

def windows_inbox_candidates(home: Path = None) -> list[Path]:
    """Where iCloud for Windows puts iCloud Drive, newest layout first."""
    home = Path(home) if home else Path.home()
    return [home / "iCloudDrive" / "Mirror" / "inbox",
            home / "iCloud Drive" / "Mirror" / "inbox"]


def default_inbox(platform: str = None, home: Path = None) -> Path:
    """Default inbox for this platform. Raises FileNotFoundError with the candidates."""
    platform = platform or sys.platform
    home = Path(home) if home else Path.home()
    if platform == "win32":
        candidates = windows_inbox_candidates(home)
        for c in candidates:
            if c.is_dir():
                return c
        for c in candidates:  # iCloud Drive is there but Mirror/inbox is not yet
            if c.parent.parent.is_dir():
                c.mkdir(parents=True, exist_ok=True)
                return c
        raise FileNotFoundError(
            "iCloud Drive not found. Install iCloud for Windows and turn on iCloud Drive, "
            "or pass --inbox. Looked for:\n  " + "\n  ".join(str(c) for c in candidates)
        )
    if platform == "darwin":
        return home / "Library" / "Mobile Documents" / "com~apple~CloudDocs" / "Mirror" / "inbox"
    raise FileNotFoundError("No default inbox on this platform; pass --inbox.")


def parse_session_date(filename: str) -> str | None:
    """Session start from the filename (iCloud sync rewrites mtime, so mtime lies).

    mirror_session_2026-09-27T20-15-03.mp4   Shortcut 2 (dashes: Windows-safe)
    mirror_session_2026-09-27T20:15:03-05:00 ISO 8601 with colons and offset
    RPReplay_Final1695846000.mp4             iOS default, unix seconds
    Returns local wall time as an ISO string, or None.
    """
    name = Path(filename).name
    m = _MIRROR_SESSION_RE.match(name)
    if m:
        date, hh, mm, ss, tz = m.groups()
        try:
            dt = datetime.fromisoformat(f"{date}T{hh}:{mm}:{ss}")
            if tz:
                tz = "+00:00" if tz.upper() == "Z" else tz
                sign, digits = tz[0], re.sub(r"\D", "", tz)
                dt = datetime.fromisoformat(f"{date}T{hh}:{mm}:{ss}{sign}{digits[:2]}:{digits[2:4]}")
                dt = dt.astimezone().replace(tzinfo=None)
            return dt.isoformat(timespec="seconds")
        except ValueError:
            return None
    m = _RPREPLAY_RE.match(name)
    if m:
        try:
            return datetime.fromtimestamp(int(m.group(1))).isoformat(timespec="seconds")
        except (OverflowError, OSError, ValueError):
            return None
    return None


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _wait_for_stable(path: Path, poll_interval: float = 1.0, stable_seconds: float = 2.0):
    """Wait for a file to stop growing (iCloud sync / AirDrop may still be writing)."""
    prev_size = -1
    stable_elapsed = 0.0
    while stable_elapsed < stable_seconds:
        try:
            size = path.stat().st_size
        except OSError:
            return False
        if size == prev_size and size > 0:
            stable_elapsed += poll_interval
        else:
            stable_elapsed = 0.0
            prev_size = size
        time.sleep(poll_interval)
    return True


def _archive(path: Path, archive_dir: Path) -> Path:
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / path.name
    counter = 1
    while target.exists():
        target = archive_dir / f"{path.stem}_{counter}{path.suffix}"
        counter += 1
    shutil.move(str(path), str(target))
    return target


def deletion_blockers(enrich_results: dict | None, coverage: dict | None = None) -> list[str]:
    """Reasons the source video must be kept after enrichment.

    coverage: {"reels": n, "ocr": rows, "transcribe": rows} from the database. A text
    feature that reported success but stored rows for too few reels also blocks.
    """
    if enrich_results is None:
        return ["enrichment did not run"]
    if coverage is not None and not coverage.get("reels"):
        return ["the session has no reels in the database"]
    reasons = []
    if coverage and coverage.get("reels"):
        n = coverage["reels"]
        for feature in _TEXT_FEATURES:
            status = str(enrich_results.get(feature, ""))
            if status == "success" and coverage.get(feature, 0) < MIN_TEXT_COVERAGE * n:
                reasons.append(f"{feature} stored results for only {coverage.get(feature, 0)}/{n} reels")
    for feature, status in enrich_results.items():
        status = str(status)
        if status.startswith("error"):
            reasons.append(f"{feature} failed ({status[len('error: '):]})")
        elif feature in _TEXT_FEATURES and status.startswith("skipped"):
            reasons.append(f"{feature} was skipped and needs the video to run later")
    return reasons


def _session_wav(path: Path, data_dir: Path) -> Path:
    return Path(data_dir) / "audio" / f"{path.stem}.wav"


def _delete_source(path: Path, data_dir: Path):
    """Delete the session WAV extracted from a recording, then the recording.

    WAV first: if the video is locked (Windows) the audio is still gone, and a later
    duplicate pass removes the video.
    """
    wav = _session_wav(path, data_dir)
    if wav.exists():
        wav.unlink()
    path.unlink()


def _discard_session(conn, session_id: int, data_dir: Path):
    """Delete a session row and the files an interrupted run left behind for it:
    its thumbnail folder and its session JSON (both only inside data_dir)."""
    from mirror.db.models import delete_session

    data_dir = Path(data_dir).resolve()
    dirs = set()
    for (thumb,) in conn.execute(
            "SELECT thumbnail_path FROM reels WHERE session_id = ? AND thumbnail_path IS NOT NULL",
            (session_id,)):
        folder = Path(thumb).resolve().parent
        if data_dir in folder.parents:
            dirs.add(folder)
    delete_session(conn, session_id)
    for folder in dirs:
        shutil.rmtree(folder, ignore_errors=True)
        session_json = data_dir / "sessions" / f"{folder.name}.json"
        if session_json.exists():
            session_json.unlink()


def acquire_watch_lock(data_dir: Path):
    """Allow one watcher per data folder. Two watchers on the same inbox would each
    treat the other's in-progress session as unfinished.

    Uses an OS lock, which the OS releases if the process dies, so a crash never
    leaves a stale lock. Returns the open handle (keep it for the process lifetime),
    or None if another watcher holds the lock.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    handle = open(data_dir / "watch.lock", "a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def _process_browser_export(path: Path, participant_id: str = "default",
                            force: bool = False, archive_dir: Path = None) -> dict | None:
    """Ingest a MirrorGlass ZIP/JSON via the same core function as `mirror ingest browser`.

    On success the export is deleted: Mirror keeps screenshots, embeddings, and
    text in its own store, and the export's manifest still holds plaintext handles.
    """
    console.print(f"\n[bold green]Mirror[/bold green] New browser export: {path.name}")
    console.print("  [dim]Waiting for file to stabilize...[/dim]")
    if not _wait_for_stable(path):
        console.print(f"  [red]File disappeared: {path.name}[/red]")
        return None

    try:
        from mirror.ingest.browser import ingest_browser_session
        result = ingest_browser_session(path, participant_id, force=force, data_dir=DATA_DIR)
    except Exception as e:
        console.print(f"  [red]Browser ingest failed, keeping {path.name}: {e}[/red]")
        return None

    if result.get("skipped"):
        # Not deleted: a skipped export may be the better copy (use --force to replace)
        target = _archive(path, archive_dir) if archive_dir else path
        console.print(f"  [yellow]Not re-ingested; kept the export as {target.name}. "
                      f"Use --force to replace the earlier ingest.[/yellow]")
        return result

    console.print(
        "  [dim]Annotation skipped for browser sessions "
        "(annotation context does not read captions yet).[/dim]"
    )
    if result.get("screenshot_failures"):
        target = _archive(path, archive_dir) if archive_dir else path
        console.print(f"  [yellow]{result['screenshot_failures']} screenshots could not be "
                      f"processed; kept the export as {target.name} to re-ingest with --force.[/yellow]")
        return result
    path.unlink()
    console.print(f"  [dim]Removed export {path.name} (ingested).[/dim]")
    return result


def _process_video(path: Path, archive_dir: Path, participant_id: str = "default",
                   annotate: bool = False, model: str = "ollama:llama3.1:70b",
                   keep_video: bool = False, force: bool = False) -> dict | None:
    """ingest -> enrich (incl. comments) -> text-clip -> discourse -> (annotate) ->
    delete or archive the video."""
    from mirror.db.models import get_connection, find_session_by_metadata

    console.print(f"\n[bold green]Mirror[/bold green] New recording: {path.name}")
    console.print("  [dim]Waiting for file to stabilize...[/dim]")
    if not _wait_for_stable(path):
        console.print(f"  [red]File disappeared: {path.name}[/red]")
        return None
    console.print(f"  Size: {path.stat().st_size / (1024 * 1024):.1f} MB")

    digest = file_sha256(path)
    with get_connection() as conn:
        existing = find_session_by_metadata(conn, participant_id, "video", "source_sha256", digest)
        complete = False
        if existing:
            try:
                complete = json.loads(existing.get("metadata") or "{}").get("pipeline") == "complete"
            except ValueError:
                complete = False
        if existing and (force or not complete):
            # --force, or a previous run that never finished (watcher stopped mid-way,
            # enrichment failed): start this recording over rather than trusting it.
            # A WAV from an interrupted ffmpeg run may be truncated, so it goes too.
            _discard_session(conn, existing["id"], DATA_DIR)
            wav = _session_wav(path, DATA_DIR)
            if wav.exists():
                wav.unlink()
            why = "--force" if force else "previous run did not finish"
            console.print(f"  [dim]{why}: reprocessing (replaces session {existing['id']})[/dim]")
    if existing and complete and not force:
        console.print(
            f"  [yellow]Already processed as session {existing['id']} (same file hash); "
            f"skipping. Use --force to re-ingest.[/yellow]"
        )
        if keep_video:
            _archive(path, archive_dir)
        else:
            _delete_source(path, DATA_DIR)  # byte-identical copy of a processed recording
            console.print(f"  [dim]Removed duplicate {path.name}.[/dim]")
        return {"skipped": True, "session_id": existing["id"]}

    # 1. Ingest
    session_date = parse_session_date(path.name)
    try:
        from mirror.ingest.video import ingest_video
        result = ingest_video(
            str(path),
            participant_id=participant_id,
            session_date=session_date,
            save_thumbnails=True,
            generate_embeddings=True,
            scene_threshold=30.0,
            data_dir=DATA_DIR,
            metadata={"source_sha256": digest, "source_name": path.name},
        )
    except Exception as e:
        console.print(f"  [red]Ingestion failed, keeping {path.name}: {e}[/red]")
        return None
    if not result or not isinstance(result, dict) or not result.get("session_id"):
        console.print(f"  [red]Ingestion returned no session; keeping {path.name}[/red]")
        return None
    session_id = result["session_id"]
    console.print(f"  Session {session_id}: {result.get('reel_count', '?')} reels detected")

    # 2. Enrich (OCR needs the full-resolution video, so this runs before any deletion)
    console.print("  [bold]Enriching...[/bold]")
    try:
        from mirror.enrich import enrich_session
        enrich_results = enrich_session(session_id, features=["all"], data_dir=DATA_DIR)
    except Exception as e:
        console.print(f"  [yellow]Enrichment error: {e}[/yellow]")
        enrich_results = None

    # 3. Text-clip: CLIP text embeddings of OCR + transcript (after the phases, CLIP only)
    text_ok, text_counts = False, {}
    try:
        from mirror.enrich.text_clip import embed_reel_texts
        text_counts = embed_reel_texts(session_id)
        text_ok = True
        console.print(f"  Text embedded: {text_counts.get('ocr', 0)} OCR, "
                      f"{text_counts.get('transcript', 0)} transcript")
    except Exception as e:
        console.print(f"  [yellow]Text embedding failed: {e}[/yellow]")

    # 3b. Discourse: full-length multilingual embeddings of what the reel says, and of
    # the comments. Reads only the database, so a failure never keeps the video.
    discourse_status = "ok"
    try:
        from mirror.enrich.discourse import embed_discourse_session
        dcounts = embed_discourse_session(session_id)
        console.print(f"  Discourse embedded: {dcounts.get('spoken', 0)} spoken, "
                      f"{dcounts.get('onscreen', 0)} on-screen, "
                      f"{dcounts.get('comments', 0)} with comments")
    except Exception as e:
        discourse_status = "failed"
        console.print(f"  [yellow]Discourse embedding failed ({e}). Rerun later: "
                      f"mirror enrich discourse --session {session_id}[/yellow]")

    # 4. Annotate (off by default for phone sessions in this build)
    if annotate:
        console.print(f"  [bold]Annotating with {model}...[/bold]")
        try:
            from mirror.db.models import get_connection as _gc
            from mirror.interpret.annotate import annotate_session
            with _gc() as conn:
                annotate_session(conn, session_id, model=model)
        except Exception as e:
            console.print(f"  [yellow]Annotation error (continuing): {e}[/yellow]")

    # 5. Discard or keep the raw video, judged on what the database actually holds
    from mirror.db.models import get_session_text_coverage, update_session_metadata
    with get_connection() as conn:
        coverage = get_session_text_coverage(conn, session_id)
    reasons = deletion_blockers(enrich_results, coverage)
    if not text_ok:
        reasons.append("text embedding failed")
    with get_connection() as conn:
        update_session_metadata(conn, session_id, {
            "pipeline": "incomplete" if reasons else "complete",
            "kept_reasons": reasons,
            "discourse": discourse_status,
        })
    deleted = False
    if keep_video:
        target = _archive(path, archive_dir)
        console.print(f"  Kept video (--keep-video): {target.name}")
    elif reasons:
        target = _archive(path, archive_dir)
        console.print(f"  [yellow]Kept video in archive ({target.name}) because: "
                      f"{'; '.join(reasons)}[/yellow]")
    else:
        _delete_source(path, DATA_DIR)
        deleted = True
        console.print(f"  Deleted source video {path.name}; kept thumbnails, embeddings, and text.")

    console.print(f"  [bold green]Done:[/bold green] session {session_id}. "
                  f"[dim]Next: mirror waves compute -p {participant_id}[/dim]")
    return {"skipped": False, "session_id": session_id, "deleted": deleted,
            "kept_reasons": reasons, "text_counts": text_counts}


def _process_file(path: Path, archive_dir: Path, annotate: bool = False,
                  model: str = "ollama:llama3.1:70b", participant_id: str = "default",
                  keep_video: bool = False, force: bool = False):
    """Route one inbox file: browser exports to browser ingest, videos to the video pipeline."""
    suffix = path.suffix.lower()
    if suffix in BROWSER_EXTENSIONS:
        return _process_browser_export(path, participant_id, force=force,
                                       archive_dir=archive_dir)
    if suffix in VIDEO_EXTENSIONS:
        return _process_video(path, archive_dir, participant_id=participant_id,
                              annotate=annotate, model=model, keep_video=keep_video, force=force)
    return None


def safe_process_file(path: Path, archive_dir: Path, **kwargs):
    """_process_file that never raises.

    watchdog's observer thread dies on any uncaught exception, which would stop all
    later processing silently (e.g. a Windows file lock when deleting a recording).
    """
    try:
        return _process_file(path, archive_dir, **kwargs)
    except Exception as e:
        console.print(f"  [red]Error processing {path.name}: {e}. "
                      f"The file is left in place; the watcher keeps running.[/red]")
        return None


def watch_inbox(
    inbox: Path,
    archive: Path | None = None,
    annotate: bool = False,
    model: str = "ollama:llama3.1:70b",
    participant_id: str = "default",
    keep_video: bool = False,
    force: bool = False,
):
    """Watch a folder for new recordings and exports and auto-ingest them."""
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError:
        console.print(
            "[red]watchdog not installed.[/red]\n"
            "  pip install 'counter-ontology-mirror[tools]'\n"
            "  or: pip install watchdog"
        )
        sys.exit(1)

    lock = acquire_watch_lock(DATA_DIR)
    if lock is None:
        console.print(f"[red]Another `mirror watch` is already running for {DATA_DIR}. "
                      f"Stop it first: two watchers would process the same files.[/red]")
        sys.exit(1)

    inbox = inbox.resolve()
    archive_dir = (archive or inbox.parent / "archive").resolve()

    if not inbox.exists():
        inbox.mkdir(parents=True, exist_ok=True)
        console.print(f"[dim]Created inbox: {inbox}[/dim]")

    console.print(f"[bold green]Mirror[/bold green] Watching: {inbox}")
    console.print(f"  Participant: {participant_id}")
    console.print(f"  Archive: {archive_dir}")
    console.print(f"  Raw video: {'kept' if keep_video else 'deleted after processing'}")
    console.print(f"  Annotate: {'yes (' + model + ')' if annotate else 'no'}")
    console.print("  Press Ctrl+C to stop.\n")

    kwargs = dict(annotate=annotate, model=model, participant_id=participant_id,
                  keep_video=keep_video, force=force)

    def safe_process(path: Path):
        return safe_process_file(path, archive_dir, **kwargs)

    existing = [f for f in inbox.iterdir() if f.suffix.lower() in WATCHED_EXTENSIONS]
    if existing:
        console.print(f"[dim]Found {len(existing)} existing file(s) in inbox[/dim]")
        for f in sorted(existing):
            safe_process(f)

    class Handler(FileSystemEventHandler):
        def on_created(self, event):
            if event.is_directory:
                return
            path = Path(event.src_path)
            if path.suffix.lower() in WATCHED_EXTENSIONS:
                safe_process(path)

        def on_moved(self, event):
            # iCloud may create a temp file and rename it
            if event.is_directory:
                return
            path = Path(event.dest_path)
            if path.suffix.lower() in WATCHED_EXTENSIONS:
                safe_process(path)

    observer = Observer()
    observer.schedule(Handler(), str(inbox), recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopping watcher...[/dim]")
        observer.stop()
    observer.join()
