"""
Google Takeout YouTube data parser.

Parses watch-history.json, search-history.json from Google Takeout export.
Classifies videos by category and clusters viewing patterns.

"You watched 47 videos about philosophy at 2am last month. The algorithm knows this."
"""

import json
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mirror.db.models import (
    get_connection, add_participant, add_import, add_import_item,
)

console = Console()


def parse_watch_history(takeout_path: str, participant_id: str = "default",
                        db_path: Path = None) -> dict:
    """Parse YouTube watch history from Google Takeout.

    Expected path structure:
        takeout_path/
            YouTube and YouTube Music/
                history/
                    watch-history.json
                    search-history.json

    Or direct path to watch-history.json.
    """
    takeout_path = Path(takeout_path)

    # Find watch history file
    watch_file = _find_file(takeout_path, "watch-history.json")
    if not watch_file:
        raise FileNotFoundError(
            f"Could not find watch-history.json in {takeout_path}. "
            "Expected inside YouTube and YouTube Music/history/"
        )

    console.print(f"\n[bold green]Mirror[/bold green] Importing YouTube watch history")
    console.print(f"  File: {watch_file}")

    raw = json.loads(watch_file.read_text(encoding="utf-8"))

    # YouTube Takeout format: list of objects with title, titleUrl, time, etc.
    items = []
    skipped = 0

    for entry in raw:
        title = entry.get("title", "")
        if title.startswith("Visited"):  # Skip "Visited YouTube" entries
            skipped += 1
            continue
        if title.startswith("Watched a video that has been removed"):
            skipped += 1
            continue

        # Clean title (remove "Watched " prefix)
        if title.startswith("Watched "):
            title = title[8:]

        url = entry.get("titleUrl", "")
        timestamp = entry.get("time", "")
        channel = None
        subtitles = entry.get("subtitles", [])
        if subtitles:
            channel = subtitles[0].get("name", "")

        # Extract video ID from URL
        video_id = _extract_video_id(url)

        items.append({
            "title": title,
            "url": url,
            "video_id": video_id,
            "channel": channel,
            "timestamp": timestamp,
        })

    console.print(f"  Found [bold]{len(items)}[/bold] watch entries ({skipped} skipped)")

    # Store in database
    with get_connection(db_path) as conn:
        add_participant(conn, participant_id)
        import_id = add_import(
            conn, participant_id, "youtube",
            import_path=str(watch_file),
            item_count=len(items),
            metadata={"type": "watch_history"},
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Importing", total=len(items))

            for item in items:
                add_import_item(
                    conn, import_id,
                    item_type="watch",
                    title=item["title"],
                    url=item["url"],
                    timestamp=item["timestamp"],
                    metadata={
                        "channel": item["channel"],
                        "video_id": item["video_id"],
                    },
                )
                progress.advance(task)

    console.print(f"\n[bold green]Done.[/bold green] Import ID: {import_id}")

    # Also parse search history if available
    search_file = _find_file(takeout_path, "search-history.json")
    search_count = 0
    if search_file:
        search_count = _parse_search_history(search_file, participant_id, db_path)

    return {
        "import_id": import_id,
        "watch_count": len(items),
        "search_count": search_count,
        "skipped": skipped,
    }


def _parse_search_history(search_file: Path, participant_id: str,
                          db_path: Path = None) -> int:
    """Parse YouTube search history."""
    console.print(f"\n  Also importing search history: {search_file}")

    raw = json.loads(search_file.read_text(encoding="utf-8"))
    items = []

    for entry in raw:
        title = entry.get("title", "")
        if title.startswith("Searched for "):
            title = title[13:]

        timestamp = entry.get("time", "")
        items.append({"title": title, "timestamp": timestamp})

    with get_connection(db_path) as conn:
        import_id = add_import(
            conn, participant_id, "youtube",
            import_path=str(search_file),
            item_count=len(items),
            metadata={"type": "search_history"},
        )

        for item in items:
            add_import_item(
                conn, import_id,
                item_type="search",
                title=item["title"],
                timestamp=item["timestamp"],
            )

    console.print(f"  Imported [bold]{len(items)}[/bold] search queries")
    return len(items)


def _find_file(base_path: Path, filename: str) -> Path | None:
    """Find a file in the takeout directory structure."""
    base_path = Path(base_path)

    # Direct path
    if base_path.name == filename:
        return base_path if base_path.exists() else None

    # Search common Takeout locations
    candidates = [
        base_path / filename,
        base_path / "YouTube and YouTube Music" / "history" / filename,
        base_path / "Takeout" / "YouTube and YouTube Music" / "history" / filename,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Recursive search (last resort)
    matches = list(base_path.rglob(filename))
    return matches[0] if matches else None


def _extract_video_id(url: str) -> str | None:
    """Extract YouTube video ID from URL."""
    if not url:
        return None
    try:
        parsed = urlparse(url)
        if "youtube.com" in parsed.netloc:
            qs = parse_qs(parsed.query)
            return qs.get("v", [None])[0]
        elif "youtu.be" in parsed.netloc:
            return parsed.path.strip("/")
    except Exception:
        pass
    return None
