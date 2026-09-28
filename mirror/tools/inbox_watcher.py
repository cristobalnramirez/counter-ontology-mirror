"""
Inbox watcher — monitors a folder for new video files and auto-ingests them.

Closes the MirrorLite loop: record on phone → iCloud sync → auto-ingest → enrich → annotate.
Zero manual steps after the initial recording.

Usage:
    mirror watch --inbox ~/Library/Mobile\ Documents/iCloud~com~mirror~lite/Documents/Mirror/inbox/
    mirror watch --inbox ~/mirror-inbox/
"""

import shutil
import sys
import time
from pathlib import Path

from rich.console import Console

console = Console()

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}
BROWSER_EXTENSIONS = {".zip", ".json"}  # MirrorGlass exports
WATCHED_EXTENSIONS = VIDEO_EXTENSIONS | BROWSER_EXTENSIONS
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"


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


def _process_browser_export(path: Path, participant_id: str = "default") -> dict | None:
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
        result = ingest_browser_session(path, participant_id, data_dir=DATA_DIR)
    except Exception as e:
        console.print(f"  [red]Browser ingest failed, keeping {path.name}: {e}[/red]")
        return None

    console.print(
        "  [dim]Annotation skipped for browser sessions "
        "(annotation context does not read captions yet).[/dim]"
    )
    try:
        path.unlink()
        console.print(f"  [dim]Removed export {path.name} (ingested).[/dim]")
    except OSError as e:
        console.print(f"  [yellow]Could not remove {path.name}: {e}[/yellow]")
    return result


def _process_file(
    path: Path,
    archive_dir: Path,
    annotate: bool = True,
    model: str = "ollama:llama3.1:70b",
    participant_id: str = "default",
):
    """Route one inbox file: browser exports to browser ingest, videos to the video pipeline."""
    if path.suffix.lower() in BROWSER_EXTENSIONS:
        _process_browser_export(path, participant_id)
        return
    console.print(f"\n[bold green]Mirror[/bold green] New recording: {path.name}")

    # Wait for file to finish writing
    console.print("  [dim]Waiting for file to stabilize...[/dim]")
    if not _wait_for_stable(path):
        console.print(f"  [red]File disappeared: {path.name}[/red]")
        return

    file_size_mb = path.stat().st_size / (1024 * 1024)
    console.print(f"  Size: {file_size_mb:.1f} MB")

    # 1. Ingest
    console.print("  [bold]Ingesting...[/bold]")
    try:
        from mirror.ingest.video import ingest_video

        result = ingest_video(
            str(path),
            participant_id=participant_id,
            save_thumbnails=True,
            generate_embeddings=True,
            scene_threshold=30.0,
            data_dir=DATA_DIR,
        )
    except Exception as e:
        console.print(f"  [red]Ingestion failed: {e}[/red]")
        return

    if not result or not isinstance(result, dict) or not result.get("session_id"):
        console.print("  [red]Ingestion returned no session[/red]")
        return

    session_id = result["session_id"]
    reel_count = result.get("reel_count", "?")
    console.print(f"  Session {session_id}: {reel_count} reels detected")

    # 2. Enrich
    console.print("  [bold]Enriching...[/bold]")
    try:
        from mirror.enrich import enrich_session

        enrich_session(session_id, features=["all"], data_dir=DATA_DIR)
    except Exception as e:
        console.print(f"  [yellow]Enrichment error (continuing): {e}[/yellow]")

    # 3. Annotate (if enabled and interpret module is available)
    ann_count = 0
    if annotate:
        console.print(f"  [bold]Annotating with {model}...[/bold]")
        try:
            from mirror.db.models import get_connection
            from mirror.interpret.annotate import annotate_session

            with get_connection() as conn:
                ann_count = annotate_session(conn, session_id, model=model)
        except ImportError:
            console.print("  [yellow]Interpret module not available — skipping annotation[/yellow]")
        except Exception as e:
            console.print(f"  [yellow]Annotation error (continuing): {e}[/yellow]")

    # 4. Archive the processed file
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_path = archive_dir / path.name
    # Handle name collision
    if archive_path.exists():
        stem = path.stem
        suffix = path.suffix
        counter = 1
        while archive_path.exists():
            archive_path = archive_dir / f"{stem}_{counter}{suffix}"
            counter += 1
    shutil.move(str(path), str(archive_path))
    console.print(f"  Archived to: {archive_path.name}")

    # 5. Summary
    ann_str = f", {ann_count} annotations" if annotate and ann_count else ""
    console.print(
        f"  [bold green]Done:[/bold green] Session {session_id} — "
        f"{reel_count} reels{ann_str}"
    )


def watch_inbox(
    inbox: Path,
    archive: Path | None = None,
    annotate: bool = True,
    model: str = "ollama:llama3.1:70b",
    participant_id: str = "default",
):
    """Watch a folder for new video files and auto-ingest them."""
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

    inbox = inbox.resolve()
    archive_dir = (archive or inbox.parent / "archive").resolve()

    if not inbox.exists():
        inbox.mkdir(parents=True, exist_ok=True)
        console.print(f"[dim]Created inbox: {inbox}[/dim]")

    console.print(f"[bold green]Mirror[/bold green] Watching: {inbox}")
    console.print(f"  Archive: {archive_dir}")
    console.print(f"  Annotate: {'yes (' + model + ')' if annotate else 'no'}")
    console.print(f"  Press Ctrl+C to stop.\n")

    # Process any existing files in the inbox
    existing = [f for f in inbox.iterdir() if f.suffix.lower() in WATCHED_EXTENSIONS]
    if existing:
        console.print(f"[dim]Found {len(existing)} existing file(s) in inbox[/dim]")
        for f in sorted(existing):
            _process_file(f, archive_dir, annotate=annotate, model=model,
                          participant_id=participant_id)

    class Handler(FileSystemEventHandler):
        def on_created(self, event):
            if event.is_directory:
                return
            path = Path(event.src_path)
            if path.suffix.lower() in WATCHED_EXTENSIONS:
                _process_file(path, archive_dir, annotate=annotate, model=model,
                              participant_id=participant_id)

        def on_moved(self, event):
            # iCloud may create a temp file and rename it
            if event.is_directory:
                return
            path = Path(event.dest_path)
            if path.suffix.lower() in WATCHED_EXTENSIONS:
                _process_file(path, archive_dir, annotate=annotate, model=model,
                              participant_id=participant_id)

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
