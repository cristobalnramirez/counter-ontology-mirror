"""
CLIP text embeddings for reel text, so text can join the visual wave space.

Writes reel_text_clip rows in the same 512-dim CLIP space as the image embeddings:
    ocr         from reel_ocr.combined_text           (phone path)
    transcript  from reel_transcripts.transcript_text (phone path)
    caption     fills in browser caption rows that were ingested with --no-embeddings

Core function `embed_reel_texts()` is called by the inbox watcher after enrichment
and by `mirror enrich text-clip`. Run it after the enrichment phases, when only CLIP
is loaded: never alongside Whisper or easyocr.
"""

from pathlib import Path

from rich.console import Console

from mirror.db.models import (
    get_connection, get_session_reels, get_reel_ocr, get_reel_transcript,
    get_reel_text_clip, add_reel_text_clip, get_all_sessions,
)

console = Console()


def embed_reel_texts(session_id: int, force: bool = False, db_path: Path = None) -> dict:
    """Embed OCR and transcript text (and unembedded captions) for one session.

    Returns counts per text source written. Raises if the embedding model fails,
    so callers can tell a real failure apart from "no text to embed".
    """
    from mirror.utils import vision
    from mirror.ingest.browser import scrub_handles

    pending = []  # (reel_id, text_source, text)
    with get_connection(db_path) as conn:
        for reel in get_session_reels(conn, session_id):
            existing = {r["text_source"]: r for r in get_reel_text_clip(conn, reel["id"])}

            def wants(source, text):
                if not text or not text.strip():
                    return False
                row = existing.get(source)
                return force or row is None or row.get("embedding") is None or row["text"] != text

            # @mentions are scrubbed exactly as on the browser path: waves read
            # motifs and discourses, never individual people.
            ocr = get_reel_ocr(conn, reel["id"])
            ocr_text = scrub_handles((ocr or {}).get("combined_text") or "").strip()
            if ocr and wants("ocr", ocr_text):
                pending.append((reel["id"], "ocr", ocr_text))

            tx = get_reel_transcript(conn, reel["id"])
            tx_text = scrub_handles((tx or {}).get("transcript_text") or "").strip()
            if tx and wants("transcript", tx_text):
                pending.append((reel["id"], "transcript", tx_text))

            cap = existing.get("caption")
            if cap and (force or cap.get("embedding") is None) and cap["text"].strip():
                pending.append((reel["id"], "caption", cap["text"]))

    counts = {"ocr": 0, "transcript": 0, "caption": 0}
    if not pending:
        return counts

    embeddings = vision.embed_texts([t for _, _, t in pending])
    with get_connection(db_path) as conn:
        for (reel_id, source, text), emb in zip(pending, embeddings):
            add_reel_text_clip(conn, reel_id, source, text, embedding=emb)
            counts[source] += 1
    return counts


def embed_texts_all_sessions(participant_id: str = None, force: bool = False,
                             db_path: Path = None) -> dict:
    """Run embed_reel_texts over every session (optionally one participant's)."""
    with get_connection(db_path) as conn:
        sessions = get_all_sessions(conn, participant_id)
    totals = {"ocr": 0, "transcript": 0, "caption": 0, "sessions": 0}
    for s in sessions:
        try:
            counts = embed_reel_texts(s["id"], force=force, db_path=db_path)
        except Exception as e:
            console.print(f"  [red]Session {s['id']}: text embedding failed ({e})[/red]")
            continue
        totals["sessions"] += 1
        for k, v in counts.items():
            totals[k] += v
    return totals
