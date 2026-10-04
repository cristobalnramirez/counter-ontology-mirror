"""
Read comments off the comment sheet, as text, never as people.

Ingest flags stretches of a phone recording where the comment sheet may be open
(reel_comments.sheet_spans, see mirror/ingest/comment_sheet.py). This module:

    1. samples frames inside those stretches (about one per second, capped),
    2. OCRs them and confirms the sheet is really open (a header such as
       "Comments" or an input box such as "Add a comment" must be visible),
    3. drops everything that identifies a commenter: header lines (handle, time
       since posting, badges), interface lines ("Reply", "See translation", like
       counts), and @mentions inside comment text,
    4. stores the remaining comment text on the reel the sheet was opened from.

Frames are held in memory only and never written to disk. A one-word comment
cannot be told apart from a bare handle, so one-word lines are dropped too.

Core function `read_comments_session()` is called by the enrichment orchestrator
(feature "comments", Phase 2 with the shared easyocr reader) and by
`mirror enrich comments`.
"""

import logging
import re
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console

console = Console()
logger = logging.getLogger(__name__)

_HANDLE_RE = re.compile(r"@?[a-z0-9._]{2,30}")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_HEADER_SEP_RE = re.compile(r"\s*[·•|]\s*")


# ---------------------------------------------------------------------------
# Pure parsing (tested without OCR)
# ---------------------------------------------------------------------------

def group_lines(detections: list, line_tol: float = 0.55) -> list[dict]:
    """Group easyocr detections into visual lines.

    detections: [(bbox, text, conf)] with bbox = 4 (x, y) points.
    Returns [{"text", "x0", "x1", "y", "h"}] top to bottom; words on a line joined
    left to right.
    """
    boxes = []
    for bbox, text, _conf in detections:
        text = (text or "").strip()
        if not text:
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        boxes.append({"text": text, "x0": min(xs), "x1": max(xs),
                      "y": (min(ys) + max(ys)) / 2.0, "h": max(1.0, max(ys) - min(ys))})
    if not boxes:
        return []
    med_h = float(np.median([b["h"] for b in boxes]))
    boxes.sort(key=lambda b: (b["y"], b["x0"]))
    lines: list[list[dict]] = []
    for b in boxes:
        if lines and abs(b["y"] - np.mean([x["y"] for x in lines[-1]])) <= line_tol * med_h:
            lines[-1].append(b)
        else:
            lines.append([b])
    out = []
    for group in lines:
        group.sort(key=lambda b: b["x0"])
        out.append({
            "text": " ".join(b["text"] for b in group),
            "x0": min(b["x0"] for b in group),
            "x1": max(b["x1"] for b in group),
            "y": float(np.mean([b["y"] for b in group])),
            "h": float(np.mean([b["h"] for b in group])),
        })
    return out


def _norm(text: str) -> str:
    """Comparison key: lowercase, no punctuation. Emoji-only text keeps its emoji
    (stripping them would leave nothing to compare)."""
    plain = _SPACE_RE.sub(" ", _PUNCT_RE.sub(" ", text.lower())).strip()
    return plain or _SPACE_RE.sub("", text)


_INPUT_HINTS = ("add", "agreg", "añad", "adicione", "ajouter", "conversation")


def marker_kind(line: str, markers: list[str]) -> str | None:
    """'header' or 'input' when a line is the sheet's header or input box, else None.

    A header line must BE the marker, optionally with a count ("1,234 comments"),
    so comment text that merely mentions comments does not count. An input line
    may continue after the marker ("Add a comment for ..."), up to four words.
    """
    t = _SPACE_RE.sub(" ", line.lower()).strip(" .…:")
    for m in markers:
        m = m.lower()
        is_input = any(k in m for k in _INPUT_HINTS)
        if t == m or re.fullmatch(rf"[\d.,]+\s*[kmb]?\s+{re.escape(m)}", t):
            return "input" if is_input else "header"
        if is_input and t.startswith(m + " ") and len(t.split()) <= len(m.split()) + 4:
            return "input"
    return None


def is_ui_line(line: str, ui_patterns: list[re.Pattern]) -> bool:
    t = _SPACE_RE.sub(" ", line.lower()).strip(" .…·•")
    if not t:
        return True
    return any(p.fullmatch(t) for p in ui_patterns)


def compile_time_tokens(patterns: list[str]) -> list[re.Pattern]:
    """Whole-token matchers, so "3 s" never eats the start of "3 sem"."""
    return [re.compile(rf"(?<!\w)(?:{p})(?!\w)") for p in patterns]


def is_handle_line(line: str, time_patterns: list[re.Pattern]) -> bool:
    """A commenter header: a handle, optionally followed only by time-since-posting
    and badge tokens ("maria.lpz 2d", "user_99 · 3h · Author", "@someone").
    A lone handle-shaped word counts too: it may be a handle, so it is dropped."""
    t = _SPACE_RE.sub(" ", line.lower()).strip(" ·•|")
    if not t:
        return False
    parts = _HEADER_SEP_RE.split(t, maxsplit=1)
    first, _, rest = parts[0].partition(" ")
    if len(parts) > 1:
        rest = (rest + " " + parts[1]).strip()
    if not _HANDLE_RE.fullmatch(first):
        return False
    for p in time_patterns:
        rest = p.sub(" ", rest)
    rest = _HEADER_SEP_RE.sub(" ", rest)
    rest = re.sub(r"[^\w]", "", rest, flags=re.UNICODE)
    return len(rest) <= 1  # a stray badge glyph may survive OCR


def comments_from_lines(lines: list[dict], frame_h: float, cfg: dict) -> tuple[bool, list[str]]:
    """Parse one frame's OCR lines into comment strings.

    Returns (sheet_confirmed, comments). Only lines between the sheet header and
    the input box are read; without a header, only the lower part of the frame.
    """
    from mirror.utils.privacy import scrub_handles

    ui = [re.compile(p) for p in cfg["ui_lines"]]
    times = compile_time_tokens(cfg["time_tokens"])
    markers = cfg["markers"]

    header_y = input_y = None
    for ln in lines:
        kind = marker_kind(ln["text"], markers)
        if kind == "header" and header_y is None:
            header_y = ln["y"]
        elif kind == "input":
            input_y = ln["y"] if input_y is None else min(input_y, ln["y"])
    if header_y is None and input_y is None:
        return False, []

    top = header_y if header_y is not None else 0.40 * frame_h
    bottom = input_y if input_y is not None else 0.97 * frame_h

    comments, current = [], []

    def flush():
        if current:
            text = _SPACE_RE.sub(" ", scrub_handles(" ".join(current)) or "").strip()
            emoji_only = bool(text) and not any(c.isalnum() for c in text) \
                and any(ord(c) > 0x2000 for c in text)
            # Keep comments of two or more words, and emoji-only comments. A single
            # word cannot be told apart from a bare handle, so it is dropped.
            if (len(text.split()) >= 2 and len(text) >= 4) or emoji_only:
                comments.append(text)
            current.clear()

    for ln in lines:
        if not (top < ln["y"] < bottom):
            continue
        text = ln["text"].strip()
        if marker_kind(text, markers):
            flush()
        elif is_handle_line(text, times):
            flush()  # a new commenter starts; the header itself is never kept
        elif is_ui_line(text, ui):
            flush()  # "Reply" / "2d ago Reply" lines close a comment
        else:
            current.append(text)
    flush()
    return True, comments


def merge_comments(seen: list[str], new: list[str]) -> list[str]:
    """Add new comments, skipping repeats across frames (scrolling shows the same
    comment several times, sometimes cut off at the sheet's edge)."""
    out = list(seen)
    for c in new:
        n = _norm(c)
        if not n:
            continue
        dup = False
        for i, existing in enumerate(out):
            e = _norm(existing)
            if n == e or n in e:
                dup = True
                break
            if e in n:  # the earlier copy was cut off; keep the fuller one
                out[i] = c
                dup = True
                break
        if not dup:
            out.append(c)
    return out


def sample_times(spans: list[list[float]], interval: float, cap: int) -> list[float]:
    """Frame times inside the sheet spans: a quarter second in, then every interval."""
    times = []
    for a, b in spans:
        t = a + min(0.25, (b - a) / 2.0)
        while t < b and len(times) < cap:
            times.append(round(t, 3))
            t += interval
    return times


# ---------------------------------------------------------------------------
# OCR + storage
# ---------------------------------------------------------------------------

def _ocr_detections(frame: np.ndarray) -> list:
    from mirror.enrich.ocr import _load_ocr_reader
    reader = _load_ocr_reader()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return reader.readtext(rgb, detail=1, paragraph=False)


def read_reel_comments(video_path: Path, spans: list[list[float]], cfg: dict) -> dict:
    """OCR one reel's sheet stretches. Frames stay in memory and are discarded."""
    from mirror.enrich.ocr import _extract_frame_at

    times = sample_times(spans, cfg["ocr_interval_sec"], cfg["ocr_frames_per_reel"])
    comments: list[str] = []
    confirmed_frames = misses = frames_read = 0
    for t in times:
        frame = _extract_frame_at(video_path, t)
        if frame is None:
            continue
        frames_read += 1
        try:
            lines = group_lines(_ocr_detections(frame))
            ok, found = comments_from_lines(lines, frame.shape[0], cfg)
        finally:
            del frame
        if ok:
            confirmed_frames += 1
            comments = merge_comments(comments, found)
        else:
            misses += 1
            if confirmed_frames == 0 and misses >= cfg["ocr_probe_frames"]:
                break  # a false candidate (dark lower half, not a sheet)
    return {"confirmed": confirmed_frames > 0, "comments": comments,
            "frames_read": frames_read}


def read_comments_session(session_id: int, platform: str = "instagram", force: bool = False,
                          db_path: Path = None, data_dir: Path = None) -> dict:
    """Read comments for every reel of a session that had the sheet open.

    platform is accepted for symmetry with the other OCR features; the sheet
    markers in ui_zones.yaml cover Instagram and TikTok.
    """
    from mirror.db.models import (
        get_connection, get_session_reels, get_session_comments, add_reel_comments,
    )
    from mirror.enrich.ui_zones import load_comment_sheet_config

    cfg = load_comment_sheet_config()
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not row:
            console.print(f"[red]Session {session_id} not found.[/red]")
            return {}
        session = dict(row)
        reels = {r["id"]: r for r in get_session_reels(conn, session_id)}
        rows = get_session_comments(conn, session_id)

    stats = {"candidates": len(rows), "confirmed": 0, "comments": 0, "skipped": 0,
             "failed": 0, "sheet_only": 0}
    todo = [r for r in rows if r["sheet_spans"] and (force or r["confirmed"] is None)]
    stats["skipped"] = len(rows) - len(todo)
    if not todo:
        console.print(f"  [dim]Comments: nothing to read in session {session_id}[/dim]")
        return stats

    source = session.get("source_file")
    if not source or not Path(source).exists():
        raise FileNotFoundError(
            f"comments need the original recording, which is gone ({source}); "
            f"{len(todo)} reels with an open comment sheet stay unread")
    video_path = Path(source)

    console.print(f"  Comments: {len(todo)} reel(s) with the comment sheet open")
    by_index = {r["reel_index"]: r for r in reels.values()}
    for crow in sorted(todo, key=lambda r: r["reel_index"]):
        reel = reels.get(crow["reel_id"])
        if reel is None:
            continue
        try:
            result = read_reel_comments(video_path, crow["sheet_spans"], cfg)
        except Exception as e:  # one reel failing never stops the session
            logger.warning(f"Comment OCR failed for reel {crow['reel_index']}: {e}")
            stats["failed"] += 1
            continue

        dwell = reel.get("duration_viewed_sec") or 0.0
        sheet_only = bool(result["confirmed"] and dwell > 0
                          and (crow["sheet_seconds"] or 0) >= cfg["sheet_only_share"] * dwell)
        with get_connection(db_path) as conn:
            add_reel_comments(
                conn, crow["reel_id"], confirmed=result["confirmed"],
                sheet_only=sheet_only, frames_read=result["frames_read"],
                comments=[] if sheet_only else result["comments"],
                comments_seen=0 if sheet_only else len(result["comments"]),
                sheet_seconds=crow["sheet_seconds"] if result["confirmed"] else 0.0,
            )
            if result["confirmed"] and (sheet_only or crow["thumb_in_sheet"]):
                _drop_sheet_thumbnail(conn, reel)
            if sheet_only:
                # A scene cut inside the comments made this a separate "reel". The
                # comments belong to the reel the sheet was opened from.
                prev = by_index.get(reel["reel_index"] - 1)
                if prev is not None:
                    _attach_to_previous(conn, prev["id"], result["comments"],
                                        crow["sheet_seconds"] or 0.0)
        if result["confirmed"]:
            stats["confirmed"] += 1
            stats["comments"] += len(result["comments"])
        stats["sheet_only"] += int(sheet_only)

    console.print(f"  Comments: {stats['confirmed']} sheet(s) confirmed, "
                  f"{stats['comments']} comments read")
    return stats


def _drop_sheet_thumbnail(conn, reel: dict):
    """The thumbnail came from the comment list: delete the file and the image
    embedding, so it never shows in the dashboard or joins a visual wave."""
    path = reel.get("thumbnail_path")
    if path:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError as e:
            logger.warning(f"Could not delete sheet thumbnail {path}: {e}")
    conn.execute("UPDATE reels SET thumbnail_path = NULL, embedding = NULL WHERE id = ?",
                 (reel["id"],))


def _attach_to_previous(conn, prev_reel_id: int, comments: list[str], sheet_seconds: float):
    from mirror.db.models import get_reel_comments, add_reel_comments

    existing = get_reel_comments(conn, prev_reel_id) or {}
    merged = merge_comments(existing.get("comments") or [], comments)
    add_reel_comments(conn, prev_reel_id, comments=merged, comments_seen=len(merged),
                      confirmed=True,
                      sheet_seconds=(existing.get("sheet_seconds") or 0.0) + sheet_seconds)


def read_comments_all_sessions(participant_id: str = None, force: bool = False,
                               db_path: Path = None) -> dict:
    from mirror.db.models import get_connection, get_all_sessions

    with get_connection(db_path) as conn:
        sessions = get_all_sessions(conn, participant_id)
    totals = {"sessions": 0, "confirmed": 0, "comments": 0}
    for s in sessions:
        if s.get("source") != "video":
            continue
        try:
            st = read_comments_session(s["id"], force=force, db_path=db_path)
        except FileNotFoundError as e:
            console.print(f"  [yellow]Session {s['id']}: {e}[/yellow]")
            continue
        totals["sessions"] += 1
        totals["confirmed"] += st.get("confirmed", 0)
        totals["comments"] += st.get("comments", 0)
    return totals
