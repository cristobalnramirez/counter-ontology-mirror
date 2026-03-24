"""
Instagram data download parser.

Parses the data export from Instagram (Settings → Your Activity → Download Your Information).
This is metadata — liked posts, saved posts, accounts followed, search history.
Not the actual feed, but structured and available.

Cross-reference with screen recording data for a more complete picture.
"""

import json
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mirror.db.models import (
    get_connection, add_participant, add_import, add_import_item,
)

console = Console()


def parse_instagram_export(export_path: str, participant_id: str = "default",
                           db_path: Path = None) -> dict:
    """Parse Instagram data download.

    Expected structure (JSON format export):
        export_path/
            your_instagram_activity/
                likes/
                    liked_posts.json
                saved/
                    saved_posts.json
                    saved_collections.json
            connections/
                followers_and_following/
                    following.json
                    followers_1.json
            searches/
                account_searches.json
                word_or_phrase_searches.json
            content/
                posts_1.json
                reels.json

    Or newer format with different directory names.
    """
    export_path = Path(export_path)
    results = {
        "likes": 0,
        "saved": 0,
        "following": 0,
        "searches": 0,
        "imports": [],
    }

    console.print(f"\n[bold green]Mirror[/bold green] Importing Instagram data export")
    console.print(f"  Directory: {export_path}")

    with get_connection(db_path) as conn:
        add_participant(conn, participant_id)

        # Parse liked posts
        liked_file = _find_ig_file(export_path, [
            "your_instagram_activity/likes/liked_posts.json",
            "likes/liked_posts.json",
            "liked_posts.json",
        ])
        if liked_file:
            count = _parse_liked_posts(conn, liked_file, participant_id)
            results["likes"] = count
            console.print(f"  Liked posts: [bold]{count}[/bold]")

        # Parse saved posts
        saved_file = _find_ig_file(export_path, [
            "your_instagram_activity/saved/saved_posts.json",
            "saved/saved_posts.json",
            "saved_posts.json",
        ])
        if saved_file:
            count = _parse_saved_posts(conn, saved_file, participant_id)
            results["saved"] = count
            console.print(f"  Saved posts: [bold]{count}[/bold]")

        # Parse following
        following_file = _find_ig_file(export_path, [
            "connections/followers_and_following/following.json",
            "followers_and_following/following.json",
            "following.json",
        ])
        if following_file:
            count = _parse_following(conn, following_file, participant_id)
            results["following"] = count
            console.print(f"  Following: [bold]{count}[/bold]")

        # Parse searches
        search_file = _find_ig_file(export_path, [
            "searches/word_or_phrase_searches.json",
            "word_or_phrase_searches.json",
            "your_instagram_activity/searches/word_or_phrase_searches.json",
        ])
        if search_file:
            count = _parse_searches(conn, search_file, participant_id)
            results["searches"] = count
            console.print(f"  Searches: [bold]{count}[/bold]")

        # Parse account searches
        acct_search_file = _find_ig_file(export_path, [
            "searches/account_searches.json",
            "account_searches.json",
        ])
        if acct_search_file:
            count = _parse_account_searches(conn, acct_search_file, participant_id)
            results["searches"] += count
            console.print(f"  Account searches: [bold]{count}[/bold]")

    total = sum(v for v in results.values() if isinstance(v, int))
    console.print(f"\n[bold green]Done.[/bold green] Total items imported: {total}")

    return results


def _parse_liked_posts(conn, file_path: Path, participant_id: str) -> int:
    raw = json.loads(file_path.read_text(encoding="utf-8"))

    # Instagram export format: {"likes_media_likes": [{"title": "", "string_list_data": [...]}]}
    items = raw.get("likes_media_likes", raw if isinstance(raw, list) else [])

    import_id = add_import(
        conn, participant_id, "instagram",
        import_path=str(file_path),
        item_count=len(items),
        metadata={"type": "liked_posts"},
    )

    for item in items:
        title = item.get("title", "")
        # Extract timestamp and URL from string_list_data
        data = item.get("string_list_data", [{}])
        timestamp = None
        url = None
        if data:
            timestamp_val = data[0].get("timestamp")
            if timestamp_val:
                timestamp = datetime.fromtimestamp(timestamp_val).isoformat()
            url = data[0].get("href", "")

        add_import_item(
            conn, import_id,
            item_type="like",
            title=title,
            url=url,
            timestamp=timestamp,
        )

    return len(items)


def _parse_saved_posts(conn, file_path: Path, participant_id: str) -> int:
    raw = json.loads(file_path.read_text(encoding="utf-8"))

    items = raw.get("saved_saved_media", raw if isinstance(raw, list) else [])

    import_id = add_import(
        conn, participant_id, "instagram",
        import_path=str(file_path),
        item_count=len(items),
        metadata={"type": "saved_posts"},
    )

    for item in items:
        title = item.get("title", "")
        data = item.get("string_map_data", {})
        timestamp = None
        url = None

        if "Saved on" in data:
            ts = data["Saved on"].get("timestamp")
            if ts:
                timestamp = datetime.fromtimestamp(ts).isoformat()

        add_import_item(
            conn, import_id,
            item_type="save",
            title=title,
            url=url,
            timestamp=timestamp,
        )

    return len(items)


def _parse_following(conn, file_path: Path, participant_id: str) -> int:
    raw = json.loads(file_path.read_text(encoding="utf-8"))

    items = raw.get("relationships_following", raw if isinstance(raw, list) else [])

    import_id = add_import(
        conn, participant_id, "instagram",
        import_path=str(file_path),
        item_count=len(items),
        metadata={"type": "following"},
    )

    for item in items:
        data = item.get("string_list_data", [{}])
        username = ""
        url = ""
        timestamp = None

        if data:
            username = data[0].get("value", "")
            url = data[0].get("href", "")
            ts = data[0].get("timestamp")
            if ts:
                timestamp = datetime.fromtimestamp(ts).isoformat()

        add_import_item(
            conn, import_id,
            item_type="follow",
            title=username,
            url=url,
            timestamp=timestamp,
        )

    return len(items)


def _parse_searches(conn, file_path: Path, participant_id: str) -> int:
    raw = json.loads(file_path.read_text(encoding="utf-8"))

    items = raw.get("searches_keyword", raw if isinstance(raw, list) else [])

    import_id = add_import(
        conn, participant_id, "instagram",
        import_path=str(file_path),
        item_count=len(items),
        metadata={"type": "search_history"},
    )

    for item in items:
        data = item.get("string_map_data", {})
        query = ""
        timestamp = None

        if "Search" in data:
            query = data["Search"].get("value", "")
        if "Time" in data:
            ts = data["Time"].get("timestamp")
            if ts:
                timestamp = datetime.fromtimestamp(ts).isoformat()

        add_import_item(
            conn, import_id,
            item_type="search",
            title=query,
            timestamp=timestamp,
        )

    return len(items)


def _parse_account_searches(conn, file_path: Path, participant_id: str) -> int:
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("searches_user", [])

    import_id = add_import(
        conn, participant_id, "instagram",
        import_path=str(file_path),
        item_count=len(items),
        metadata={"type": "account_search_history"},
    )

    for item in items:
        data = item.get("string_map_data", {})
        query = ""
        timestamp = None

        if "Search" in data:
            query = data["Search"].get("value", "")
        if "Time" in data:
            ts = data["Time"].get("timestamp")
            if ts:
                timestamp = datetime.fromtimestamp(ts).isoformat()

        add_import_item(
            conn, import_id,
            item_type="search",
            title=query,
            timestamp=timestamp,
        )

    return len(items)


def _find_ig_file(base_path: Path, candidates: list[str]) -> Path | None:
    """Find an Instagram export file from candidate paths."""
    for candidate in candidates:
        full = base_path / candidate
        if full.exists():
            return full
    return None
