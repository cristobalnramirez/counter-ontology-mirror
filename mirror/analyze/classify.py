"""
Content classification engine.

Takes raw session data and enriches it with classification labels.
Uses CLIP embeddings for visual content and text embeddings for metadata.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from rich.console import Console

from mirror.db.models import get_connection, get_session_reels, get_all_sessions

console = Console()


def classify_sessions(participant_id: str = "default", db_path: Path = None) -> dict:
    """Run classification on all unprocessed sessions.

    Currently enriches tag data with aggregated statistics.
    Will be extended in Phase 2 with trained classifiers.
    """
    with get_connection(db_path) as conn:
        sessions = get_all_sessions(conn, participant_id)

        if not sessions:
            console.print("[yellow]No sessions found to classify.[/yellow]")
            return {"sessions_processed": 0}

        processed = 0
        for session in sessions:
            reels = get_session_reels(conn, session["id"])
            if not reels:
                continue

            # Aggregate tag statistics for the session
            tag_counts = Counter()
            engagement_by_tag = {}

            for reel in reels:
                tags = reel.get("raw_tags") or reel.get("corrected_tags") or {}
                content_type = tags.get("content_type", "unknown")
                tag_counts[content_type] += 1

                if content_type not in engagement_by_tag:
                    engagement_by_tag[content_type] = []

                dwell = reel.get("duration_viewed_sec", 0) or 0
                engagement_by_tag[content_type].append(dwell)

            # Calculate average engagement per content type
            engagement_avg = {}
            for tag, dwells in engagement_by_tag.items():
                if dwells:
                    engagement_avg[tag] = {
                        "avg_dwell_sec": round(np.mean(dwells), 1),
                        "count": len(dwells),
                        "total_sec": round(sum(dwells), 1),
                    }

            # Update session metadata
            session_meta = json.loads(session.get("metadata") or "{}")
            session_meta["classification"] = {
                "tag_distribution": dict(tag_counts),
                "engagement_by_tag": engagement_avg,
            }
            conn.execute(
                "UPDATE sessions SET metadata = ? WHERE id = ?",
                (json.dumps(session_meta), session["id"]),
            )
            processed += 1

        console.print(f"[bold green]Classified {processed} sessions.[/bold green]")
        return {"sessions_processed": processed}


def get_tag_distribution(participant_id: str, db_path: Path = None) -> dict:
    """Get overall tag distribution across all reels for a participant."""
    with get_connection(db_path) as conn:
        from mirror.db.models import get_all_reels
        reels = get_all_reels(conn, participant_id)

    tag_counts = Counter()
    total = 0

    for reel in reels:
        tags = reel.get("corrected_tags") or reel.get("raw_tags") or {}
        content_type = tags.get("content_type", "unknown")
        tag_counts[content_type] += 1
        total += 1

    # Convert to percentages
    distribution = {}
    for tag, count in tag_counts.most_common():
        distribution[tag] = {
            "count": count,
            "percentage": round(count / total * 100, 1) if total > 0 else 0,
        }

    return distribution
