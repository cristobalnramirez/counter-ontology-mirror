"""
Music listening history parser.

Supports Apple Music and Spotify data exports.
Genre/mood/era/time-of-day patterns reveal algorithmic identity.

"You listen to corridos at 2am and ambient at 7am. The algorithm knows this."
"""

import csv
import json
from datetime import datetime
from pathlib import Path

from rich.console import Console

from mirror.db.models import (
    get_connection, add_participant, add_import, add_import_item,
)

console = Console()


def parse_apple_music(export_path: str, participant_id: str = "default",
                      db_path: Path = None) -> dict:
    """Parse Apple Music listening history.

    Apple provides listening history via:
    1. Privacy request (privacy.apple.com) → "Apple Media Services" → JSON/CSV
    2. Apple Music Replay data

    Expected formats:
    - Apple_Media_Services/Apple Music Activity/Apple Music - Play History Daily Tracks.csv
    - Apple_Media_Services/Apple Music Activity/Apple Music Play Activity.csv
    - Or JSON variant
    """
    export_path = Path(export_path)

    console.print(f"\n[bold green]Mirror[/bold green] Importing Apple Music history")
    console.print(f"  Path: {export_path}")

    # Try to find the play history file
    play_history = _find_music_file(export_path, [
        "Apple Music Play Activity.csv",
        "Apple Music - Play History Daily Tracks.csv",
        "Play Activity.csv",
        "play_activity.csv",
    ])

    if play_history and play_history.suffix == ".csv":
        return _parse_apple_music_csv(play_history, participant_id, db_path)

    # Try JSON format
    json_file = _find_music_file(export_path, [
        "Apple Music Play Activity.json",
        "play_activity.json",
    ])
    if json_file:
        return _parse_apple_music_json(json_file, participant_id, db_path)

    raise FileNotFoundError(
        f"Could not find Apple Music play history in {export_path}. "
        "Expected .csv or .json file from Apple privacy data export."
    )


def _parse_apple_music_csv(file_path: Path, participant_id: str,
                            db_path: Path = None) -> dict:
    """Parse Apple Music CSV play history."""
    items = []

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Common column names in Apple Music exports
            title = (row.get("Song Name") or row.get("Track Description")
                     or row.get("Title") or "")
            artist = (row.get("Artist Name") or row.get("Artist") or "")
            genre = row.get("Genre") or row.get("Content Type") or ""
            duration = row.get("Play Duration Milliseconds") or row.get("Media Duration In Milliseconds")
            timestamp = (row.get("Event Start Timestamp") or row.get("Date Played")
                         or row.get("Play Date UTC") or "")

            duration_sec = None
            if duration:
                try:
                    duration_sec = float(duration) / 1000.0
                except (ValueError, TypeError):
                    pass

            items.append({
                "title": f"{artist} - {title}" if artist else title,
                "artist": artist,
                "genre": genre,
                "duration_sec": duration_sec,
                "timestamp": timestamp,
            })

    console.print(f"  Found [bold]{len(items)}[/bold] plays")
    return _store_music_items(items, file_path, "apple_music", participant_id, db_path)


def _parse_apple_music_json(file_path: Path, participant_id: str,
                             db_path: Path = None) -> dict:
    """Parse Apple Music JSON play history."""
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    items = []

    entries = raw if isinstance(raw, list) else raw.get("data", raw.get("play_activity", []))

    for entry in entries:
        title = entry.get("title", entry.get("song_name", ""))
        artist = entry.get("artist", entry.get("artist_name", ""))
        genre = entry.get("genre", "")
        duration_sec = entry.get("duration_ms")
        if duration_sec:
            duration_sec = float(duration_sec) / 1000.0
        timestamp = entry.get("timestamp", entry.get("play_date", ""))

        items.append({
            "title": f"{artist} - {title}" if artist else title,
            "artist": artist,
            "genre": genre,
            "duration_sec": duration_sec,
            "timestamp": timestamp,
        })

    console.print(f"  Found [bold]{len(items)}[/bold] plays")
    return _store_music_items(items, file_path, "apple_music", participant_id, db_path)


def parse_spotify(export_path: str, participant_id: str = "default",
                  db_path: Path = None) -> dict:
    """Parse Spotify extended streaming history.

    Request via: Spotify Privacy Settings → Download your data (Extended)

    Expected files:
    - Streaming_History_Audio_*.json (extended format)
    - StreamingHistory*.json (basic format)
    """
    export_path = Path(export_path)

    console.print(f"\n[bold green]Mirror[/bold green] Importing Spotify listening history")
    console.print(f"  Path: {export_path}")

    # Find all streaming history files
    history_files = []
    if export_path.is_file() and export_path.suffix == ".json":
        history_files = [export_path]
    else:
        history_files = sorted(export_path.glob("Streaming_History_Audio_*.json"))
        if not history_files:
            history_files = sorted(export_path.glob("StreamingHistory*.json"))
        if not history_files:
            history_files = sorted(export_path.glob("endsong_*.json"))

    if not history_files:
        raise FileNotFoundError(
            f"Could not find Spotify streaming history in {export_path}. "
            "Expected Streaming_History_Audio_*.json or StreamingHistory*.json"
        )

    console.print(f"  Found {len(history_files)} history file(s)")

    all_items = []
    for hf in history_files:
        raw = json.loads(hf.read_text(encoding="utf-8"))
        for entry in raw:
            # Extended format
            if "master_metadata_track_name" in entry:
                title = entry.get("master_metadata_track_name", "")
                artist = entry.get("master_metadata_album_artist_name", "")
                duration_sec = (entry.get("ms_played", 0) or 0) / 1000.0
                timestamp = entry.get("ts", "")
            # Basic format
            else:
                title = entry.get("trackName", "")
                artist = entry.get("artistName", "")
                duration_sec = (entry.get("msPlayed", 0) or 0) / 1000.0
                timestamp = entry.get("endTime", "")

            if not title:
                continue

            all_items.append({
                "title": f"{artist} - {title}" if artist else title,
                "artist": artist,
                "genre": "",  # Spotify export doesn't include genre
                "duration_sec": duration_sec,
                "timestamp": timestamp,
            })

    console.print(f"  Total plays: [bold]{len(all_items)}[/bold]")
    return _store_music_items(all_items, export_path, "spotify", participant_id, db_path)


def _store_music_items(items: list[dict], source_path: Path, platform: str,
                       participant_id: str, db_path: Path = None) -> dict:
    """Store parsed music items in the database."""
    with get_connection(db_path) as conn:
        add_participant(conn, participant_id)
        import_id = add_import(
            conn, participant_id, platform,
            import_path=str(source_path),
            item_count=len(items),
            metadata={"type": "listening_history"},
        )

        for item in items:
            tags = []
            if item.get("genre"):
                tags.append(item["genre"])

            add_import_item(
                conn, import_id,
                item_type="listen",
                title=item["title"],
                timestamp=item["timestamp"],
                duration_sec=item.get("duration_sec"),
                category=item.get("genre"),
                tags=tags if tags else None,
                metadata={"artist": item.get("artist")} if item.get("artist") else None,
            )

    console.print(f"[bold green]Done.[/bold green] Import ID: {import_id}")

    return {
        "import_id": import_id,
        "platform": platform,
        "item_count": len(items),
    }


def _find_music_file(base_path: Path, candidates: list[str]) -> Path | None:
    """Find a music history file."""
    base_path = Path(base_path)
    if base_path.is_file():
        return base_path

    for candidate in candidates:
        # Check direct path
        full = base_path / candidate
        if full.exists():
            return full
        # Search recursively
        matches = list(base_path.rglob(candidate))
        if matches:
            return matches[0]

    return None
