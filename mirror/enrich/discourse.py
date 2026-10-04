"""
Discourse layer: what a reel says, as opposed to what it looks like.

Per reel, up to four text sources are stored in reel_discourse, each embedded
with the multilingual sentence model in mirror/utils/embeddings.py over its full
length:

    spoken     Whisper transcript (phone). Speech or sung lyrics, whatever Whisper
               heard. Whisper's stock hallucinations on music ("Thank you for
               watching", "Subtítulos realizados por...") are dropped.
    onscreen   OCR of text overlays (phone), comment sheet excluded
    caption    the post caption (browser)
    comments   what came back: comments read off the comment sheet (phone)

Discourse waves cluster a reel on spoken + onscreen + caption only. Comments are
kept apart because they are the audience's reply, not the reel's message, and
because mixing them in would split identical reels by whether you opened them.

Every text is handle-scrubbed before storage. Runs after enrichment, needs no
video, and never touches the network beyond the model's one-time download.
Core function `embed_discourse_session()` is called by the inbox watcher and by
`mirror enrich discourse`.
"""

import re
from pathlib import Path

from rich.console import Console

console = Console()

SOURCES = ("spoken", "onscreen", "caption", "comments")
MESSAGE_SOURCES = ("spoken", "onscreen", "caption")   # what the reel itself says
MIN_WORDS = {"spoken": 3, "onscreen": 2, "caption": 2, "comments": 2}

# Whisper fills music and silence with these. Matched after lowercasing and
# stripping punctuation; a transcript that is only these is dropped.
WHISPER_HALLUCINATIONS = [
    "thank you for watching", "thanks for watching", "thank you so much for watching",
    "please subscribe", "like and subscribe", "subscribe to my channel",
    "subtitles by the amara org community", "transcription by castingwords",
    "thank you", "thanks", "bye", "you",
    "gracias por ver el video", "gracias por ver", "gracias",
    "subtítulos realizados por la comunidad de amara org", "suscríbete",
    "music", "música", "applause", "laughter",
]
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")


def _plain(text: str) -> str:
    return _SPACES.sub(" ", _PUNCT.sub(" ", (text or "").lower())).strip()


def _drop_phrase(text: str, phrase: str) -> str:
    return re.sub(rf"(?<!\S){re.escape(phrase)}(?!\S)", " ", text)


def clean_transcript(text: str | None) -> str:
    """The transcript, or "" when it is only Whisper's stock filler.

    Multi-word stock lines ("thanks for watching") are taken out wherever they
    appear; short ones ("thank you", "you", "bye") only count as filler when the
    whole transcript is made of them, so "I love you" survives.
    """
    if not text:
        return ""
    text = text.replace("♪", " ").strip()
    rest = f" {_plain(text)} "
    for phrase in sorted(WHISPER_HALLUCINATIONS, key=len, reverse=True):
        if len(phrase.split()) >= 3:
            rest = _drop_phrase(rest, phrase)
    short = sorted((p for p in WHISPER_HALLUCINATIONS if len(p.split()) < 3), key=len, reverse=True)
    only_filler = rest
    for phrase in short:
        only_filler = _drop_phrase(only_filler, phrase)
    if not only_filler.split() or len(rest.split()) < MIN_WORDS["spoken"]:
        return ""
    return _SPACES.sub(" ", text).strip()


def reel_discourse_texts(conn, reel_id: int) -> dict[str, list[str]]:
    """Source -> list of text pieces for one reel (comments: one piece each).

    Sources with too few words are left out.
    """
    from mirror.db.models import (
        get_reel_transcript, get_reel_ocr, get_reel_dom, get_reel_comments,
    )
    from mirror.utils.privacy import scrub_handles

    out: dict[str, list[str]] = {}

    def put(source, text):
        text = _SPACES.sub(" ", scrub_handles(text) or "").strip()
        if len(text.split()) >= MIN_WORDS[source]:
            out[source] = [text]

    tx = get_reel_transcript(conn, reel_id)
    if tx:
        put("spoken", clean_transcript(tx.get("transcript_text")))
    ocr = get_reel_ocr(conn, reel_id)
    if ocr:
        put("onscreen", ocr.get("combined_text") or "")
    dom = get_reel_dom(conn, reel_id)
    if dom:
        put("caption", dom.get("caption") or "")
    from mirror.enrich.comments import all_comments
    found = all_comments(get_reel_comments(conn, reel_id))
    if found:
        pieces = [_SPACES.sub(" ", scrub_handles(c) or "").strip() for c in found]
        pieces = [c for c in pieces if c]
        if sum(len(c.split()) for c in pieces) >= MIN_WORDS["comments"]:
            out["comments"] = pieces
    return out


def _stored_text(pieces: list[str], source: str) -> str:
    return "\n".join(pieces) if source == "comments" else pieces[0]


def embed_discourse_session(session_id: int, force: bool = False, db_path: Path = None) -> dict:
    """Write reel_discourse rows for one session.

    Unchanged text with an embedding from the current model is skipped; a source
    that disappeared (re-run OCR found nothing, say) has its row removed.
    Returns counts per source written. Raises if the model fails.
    """
    from mirror.db.models import (
        get_connection, get_session_reels, get_reel_discourse, add_reel_discourse,
        delete_reel_discourse,
    )
    from mirror.utils import embeddings

    pending = []  # (reel_id, source, pieces)
    with get_connection(db_path) as conn:
        for reel in get_session_reels(conn, session_id):
            texts = reel_discourse_texts(conn, reel["id"])
            existing = {r["text_source"]: r for r in get_reel_discourse(conn, reel["id"])}
            for source in SOURCES:
                if source not in texts:
                    if source in existing:
                        delete_reel_discourse(conn, reel["id"], source)
                    continue
                row = existing.get(source)
                stored = _stored_text(texts[source], source)
                if (not force and row and row.get("embedding")
                        and row["text"] == stored and row.get("model") == embeddings.DISCOURSE_MODEL):
                    continue
                pending.append((reel["id"], source, texts[source]))

    counts = {s: 0 for s in SOURCES}
    if not pending:
        return counts
    vectors = embeddings.embed_discourse_groups([p for _, _, p in pending])
    with get_connection(db_path) as conn:
        for (reel_id, source, pieces), vec in zip(pending, vectors):
            text = _stored_text(pieces, source)
            add_reel_discourse(conn, reel_id, source, text, embedding=vec,
                               model=embeddings.DISCOURSE_MODEL,
                               word_count=len(text.split()))
            counts[source] += 1
    return counts


def embed_discourse_all(participant_id: str = None, force: bool = False,
                        db_path: Path = None) -> dict:
    from mirror.db.models import get_connection, get_all_sessions

    with get_connection(db_path) as conn:
        sessions = get_all_sessions(conn, participant_id)
    totals = {s: 0 for s in SOURCES}
    totals["sessions"] = 0
    for s in sessions:
        counts = embed_discourse_session(s["id"], force=force, db_path=db_path)
        for k, v in counts.items():
            totals[k] += v
        totals["sessions"] += 1
    return totals
