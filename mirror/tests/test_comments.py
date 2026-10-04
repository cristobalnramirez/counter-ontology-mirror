"""Tests for comment-sheet detection (ingest) and comment reading (enrich)."""

import json

import cv2
import numpy as np
import pytest

from mirror.db.models import (
    get_connection, add_participant, add_session, add_reel, add_reel_comments,
    get_reel_comments, get_session_reels,
)
from mirror.enrich import comments as cm
from mirror.enrich.ui_zones import load_comment_sheet_config
from mirror.ingest import comment_sheet as cs

H, W = 640, 360
CFG = load_comment_sheet_config()


# ---------------------------------------------------------------------------
# Synthetic frames
# ---------------------------------------------------------------------------

def _video_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (H // 16, W // 16, 3), dtype=np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)


def _with_sheet(frame: np.ndarray, top_frac: float = 0.42, bg: int = 38, fg: int = 235) -> np.ndarray:
    out = frame.copy()
    top = int(H * top_frac)
    if top >= H:
        return out
    out[top:] = bg
    for y in range(top + 60, H - 40, 46):
        cv2.putText(out, "user_name 2d", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (fg,) * 3, 1)
        cv2.putText(out, "this is so real", (60, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (fg,) * 3, 1)
    return out


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def test_candidate_detects_dark_and_light_sheets():
    base = _video_frame(1)
    assert cs.is_sheet_candidate(_gray(_with_sheet(base)), CFG)
    assert cs.is_sheet_candidate(_gray(_with_sheet(base, bg=250, fg=20)), CFG)
    assert not cs.is_sheet_candidate(_gray(base), CFG)


def test_candidate_rejects_letterbox_and_full_screen_cards():
    v = _video_frame(2)
    letterbox = np.zeros_like(v)
    letterbox[int(H * 0.34):int(H * 0.66)] = v[int(H * 0.34):int(H * 0.66)]
    cv2.putText(letterbox, "caption text", (20, int(H * 0.85)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)
    assert not cs.is_sheet_candidate(_gray(letterbox), CFG)
    card = np.full_like(v, 250)
    for y in range(80, H - 80, 40):
        cv2.putText(card, "words of wisdom", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    assert not cs.is_sheet_candidate(_gray(card), CFG)


def test_spans_merge_gaps_and_drop_blips():
    cfg = dict(CFG, sample_hz=4, max_gap_sec=0.6, min_span_sec=0.75)
    samples = [(t / 4, False) for t in range(40)]
    hits = {8, 9, 10, 11, 13, 14, 30}        # 2.0-2.75 and 3.25-3.5 merge; 7.5 is a blip
    samples = [(t, (int(t * 4) in hits)) for t, _ in samples]
    assert cs.spans_from_samples(samples, cfg) == [[2.0, 3.75]]


def test_clear_time_moves_off_the_sheet():
    spans = [[2.0, 4.0]]
    assert cs.clear_time(0, 6, [], 0.5) == (3.0, True)
    t, ok = cs.clear_time(0, 6, spans, 0.5)
    assert ok and not cs.in_spans(t, spans)
    t, ok = cs.clear_time(2.0, 4.0, spans, 0.5)
    assert not ok                                # the whole scene is sheet
    assert cs.clip_spans([[1, 3], [5, 9]], 2, 6) == [[2, 3], [5, 6]]
    assert cs.covered_seconds([[2, 3], [5, 6.5]]) == 2.5


# ---------------------------------------------------------------------------
# Ingest: a recording with the comment sheet opened on the first reel
# ---------------------------------------------------------------------------

def _write_recording(path, fps=20):
    """Reel A 0-6s (sheet slides up 2.0-2.5s, open until 4.0s, slides down by 4.5s),
    hard cut, reel B 6-8s."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    a, b = _video_frame(10), _video_frame(20)
    for i in range(8 * fps):
        t = i / fps
        if t < 2.0 or 4.5 <= t < 6.0:
            frame = a
        elif t < 2.5:
            frame = _with_sheet(a, top_frac=1.0 - (t - 2.0) / 0.5 * 0.58)
        elif t < 4.0:
            frame = _with_sheet(a)
        elif t < 4.5:
            frame = _with_sheet(a, top_frac=0.42 + (t - 4.0) / 0.5 * 0.58)
        else:
            frame = b
        writer.write(frame)
    writer.release()
    return a


def test_ingest_keeps_thumbnail_off_the_sheet_and_records_spans(env, mock_clip):
    from mirror.ingest.video import ingest_video

    video = env["tmp"] / "rec.mp4"
    reel_a = _write_recording(video)
    result = ingest_video(str(video), participant_id="me", data_dir=env["data_dir"],
                          db_path=env["db_path"])
    assert result["reel_count"] == 2
    with get_connection(env["db_path"]) as conn:
        reels = get_session_reels(conn, result["session_id"])
        sheet = get_reel_comments(conn, reels[0]["id"])
        assert get_reel_comments(conn, reels[1]["id"]) is None
    assert sheet and len(sheet["sheet_spans"]) == 1
    a, b = sheet["sheet_spans"][0]
    assert 1.9 <= a <= 2.6 and 3.9 <= b <= 4.6
    assert not sheet["thumb_in_sheet"] and sheet["confirmed"] is None
    # the thumbnail is the reel, not the comment list
    thumb = cv2.imread(reels[0]["thumbnail_path"])
    expected = cv2.resize(reel_a, (thumb.shape[1], thumb.shape[0]))
    assert np.abs(thumb.astype(int) - expected.astype(int)).mean() < 12
    # spans travel in the session JSON too, next to the scene times
    js = json.loads(next((env["data_dir"] / "sessions").glob("*.json")).read_text())
    assert js["reels"][0]["scene"]["comment_spans"] == sheet["sheet_spans"]


def test_ocr_skips_sheet_frames(monkeypatch, env):
    from mirror.enrich import ocr

    times, read = [], []
    monkeypatch.setattr(ocr, "_extract_frame_at", lambda p, t: times.append(t) or np.zeros((8, 8, 3), np.uint8))
    monkeypatch.setattr(ocr, "ocr_frame", lambda f, z=None: read.append(1) or ["text"])
    monkeypatch.setattr(ocr, "_get_reel_scene", lambda r, s, d: {"start_sec": 0.0, "end_sec": 6.0})
    video = env["tmp"] / "v.mp4"
    video.write_bytes(b"x")
    thumb = env["tmp"] / "t.jpg"
    cv2.imwrite(str(thumb), np.zeros((8, 8, 3), np.uint8))
    reel = {"id": 1, "reel_index": 0, "thumbnail_path": str(thumb),
            "_comment_sheet": {"sheet_spans": [[2.0, 5.0]], "thumb_in_sheet": True}}
    ocr.ocr_reel(reel, {"source_file": str(video)}, env["data_dir"], zones=[])
    assert times and all(not cs.in_spans(t, [[2.0, 5.0]]) for t in times)
    assert len(read) == len(times)                 # thumbnail (a sheet frame) skipped
    # a reel that is all sheet gets no on-screen OCR from the video at all
    times.clear()
    reel["_comment_sheet"] = {"sheet_spans": [[0.0, 6.0]], "thumb_in_sheet": True}
    ocr.ocr_reel(reel, {"source_file": str(video)}, env["data_dir"], zones=[])
    assert times == []


# ---------------------------------------------------------------------------
# Parsing comment OCR
# ---------------------------------------------------------------------------

def _line(text, y, x=60):
    return {"text": text, "x0": x, "x1": x + 200, "y": y, "h": 14}


SHEET_LINES = [
    _line("POV: you finally get it", 100),           # reel text above the sheet
    _line("1,204 comments", 290),
    _line("maria.lpz 2d", 320), _line("this is literally me", 336), _line("every single day", 350),
    _line("Reply", 366), _line("View 3 more replies", 380),
    _line("joe_99 · 3h · Author", 410), _line("@maria.lpz exactly what i said", 426),
    _line("Reply", 440),
    _line("pedro.r 1d", 470), _line("facts", 486),
    _line("lu_lu 5h", 520), _line("😭😭😭", 536),
    _line("ana.b hace 3 días", 560), _line("¿Y quién paga la renta entonces?", 576),
    _line("1.2K", 590, x=330),
    _line("Add a comment for maria.lpz...", 620),
]


def test_comment_parsing_keeps_text_and_drops_people():
    ok, comments = cm.comments_from_lines(SHEET_LINES, H, CFG)
    assert ok
    assert comments == [
        "this is literally me every single day",
        "@[account] exactly what i said",
        "😭😭😭",
        "¿Y quién paga la renta entonces?",
    ]
    joined = " ".join(comments)
    for handle in ("maria.lpz", "joe_99", "pedro.r", "lu_lu", "ana.b"):
        assert handle not in joined
    assert "POV" not in joined                       # above the sheet header


def test_no_marker_means_no_sheet():
    lines = [_line("this is literally me", 336), _line("comments are wild lol", 360)]
    assert cm.comments_from_lines(lines, H, CFG) == (False, [])


def test_markers_and_handle_lines():
    m = CFG["markers"]
    assert cm.marker_kind("Comments", m) == "header"
    assert cm.marker_kind("3,401 comentarios", m) == "header"
    assert cm.marker_kind("comments are wild", m) is None
    assert cm.marker_kind("Agrega un comentario...", m) == "input"
    times = cm.compile_time_tokens(CFG["time_tokens"])
    for header in ("maria.lpz 2d", "user99 · 3 sem", "x.y hace 3 días", "gabe 12h Author", "@someone"):
        assert cm.is_handle_line(header, times), header
    for text in ("so real 2d", "this is me", "¿quién paga?"):
        assert not cm.is_handle_line(text, times), text


def test_merge_comments_dedupes_across_frames():
    seen = cm.merge_comments([], ["this is literally me every", "lol no way"])
    seen = cm.merge_comments(seen, ["this is literally me every single day", "lol no way", "new one here"])
    assert seen == ["this is literally me every single day", "lol no way", "new one here"]


def test_group_lines_joins_words_on_a_row():
    det = [([[100, 10], [150, 10], [150, 24], [100, 24]], "world", 0.9),
           ([[10, 11], [90, 11], [90, 25], [10, 25]], "hello", 0.9),
           ([[10, 40], [90, 40], [90, 54], [10, 54]], "next", 0.9)]
    lines = cm.group_lines(det)
    assert [l["text"] for l in lines] == ["hello world", "next"]


def test_sample_times_capped():
    assert cm.sample_times([[2.0, 4.0]], 1.0, 8) == [2.25, 3.25]
    assert len(cm.sample_times([[0, 30]], 1.0, 8)) == 8


# ---------------------------------------------------------------------------
# read_comments_session end to end (OCR faked)
# ---------------------------------------------------------------------------

def _detections_from_lines(lines):
    return [([[l["x0"], l["y"] - 7], [l["x1"], l["y"] - 7], [l["x1"], l["y"] + 7],
              [l["x0"], l["y"] + 7]], l["text"], 0.9) for l in lines]


@pytest.fixture
def fake_sheet_ocr(monkeypatch):
    from mirror.enrich import ocr
    state = {"lines": SHEET_LINES}
    monkeypatch.setattr(ocr, "_extract_frame_at", lambda p, t: np.zeros((H, W, 3), np.uint8))
    monkeypatch.setattr(cm, "_ocr_detections", lambda f: _detections_from_lines(state["lines"]))
    return state


def _session_with_sheets(env, spans_by_index, dwell=6.0):
    video = env["tmp"] / "rec.mp4"
    video.write_bytes(b"not decoded: frames are faked")
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-10-03T20:00:00", source_file=str(video))
        ids = []
        for i in range(3):
            thumb = env["data_dir"] / "frames" / f"reel_{i}.jpg"
            thumb.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(thumb), np.zeros((8, 8, 3), np.uint8))
            rid = add_reel(conn, sid, reel_index=i, duration_viewed_sec=dwell,
                           thumbnail_path=str(thumb), embedding=[0.1] * 512)
            ids.append(rid)
            if i in spans_by_index:
                spans = spans_by_index[i]
                add_reel_comments(conn, rid, sheet_spans=spans,
                                  sheet_seconds=cs.covered_seconds(spans),
                                  thumb_in_sheet=cs.covered_seconds(spans) >= dwell)
    return sid, ids


def test_read_comments_session_stores_text_only(env, fake_sheet_ocr):
    sid, ids = _session_with_sheets(env, {0: [[2.0, 4.0]]})
    stats = cm.read_comments_session(sid, db_path=env["db_path"], data_dir=env["data_dir"])
    assert stats["confirmed"] == 1 and stats["comments"] == 4
    with get_connection(env["db_path"]) as conn:
        row = get_reel_comments(conn, ids[0])
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert row["confirmed"] == 1 and row["comments_seen"] == 4 and row["frames_read"] == 2
    for f in env["db_path"].parent.glob("mirror.db*"):
        blob = f.read_bytes()
        for handle in (b"maria.lpz", b"joe_99", b"pedro.r", b"lu_lu", b"ana.b"):
            assert handle not in blob, (handle, f.name)
    # second run skips; --force rereads
    assert cm.read_comments_session(sid, db_path=env["db_path"])["skipped"] == 1


def test_false_candidate_is_marked_and_cheap(env, fake_sheet_ocr):
    fake_sheet_ocr["lines"] = [_line("dark scene text", 400)]
    sid, ids = _session_with_sheets(env, {1: [[0.5, 5.5]]})
    cm.read_comments_session(sid, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        row = get_reel_comments(conn, ids[1])
        reel = conn.execute("SELECT thumbnail_path FROM reels WHERE id = ?", (ids[1],)).fetchone()
    assert row["confirmed"] == 0 and row["comments"] == []
    assert row["frames_read"] == CFG["ocr_probe_frames"]      # gave up early
    assert row["sheet_seconds"] == 0.0
    assert reel["thumbnail_path"]                              # left alone


def test_sheet_only_scene_folds_into_previous_reel(env, fake_sheet_ocr):
    sid, ids = _session_with_sheets(env, {1: [[0.0, 6.0]]})
    with get_connection(env["db_path"]) as conn:
        thumb = conn.execute("SELECT thumbnail_path FROM reels WHERE id = ?", (ids[1],)).fetchone()[0]
    cm.read_comments_session(sid, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        fake = get_reel_comments(conn, ids[1])
        prev = get_reel_comments(conn, ids[0])
        reel = conn.execute("SELECT thumbnail_path, embedding FROM reels WHERE id = ?", (ids[1],)).fetchone()
    assert fake["sheet_only"] == 1 and fake["comments"] == []
    assert prev["confirmed"] == 1 and len(prev["comments"]) == 4
    assert reel["thumbnail_path"] is None and reel["embedding"] is None
    from pathlib import Path
    assert not Path(thumb).exists()                 # the comment-list image is gone


def test_missing_video_raises_so_the_orchestrator_reports_it(env):
    sid, _ = _session_with_sheets(env, {0: [[2.0, 4.0]]})
    (env["tmp"] / "rec.mp4").unlink()
    with pytest.raises(FileNotFoundError):
        cm.read_comments_session(sid, db_path=env["db_path"])


def test_comments_is_an_orchestrated_ocr_feature():
    from mirror import enrich
    assert "comments" in enrich.ALL_FEATURES
    assert enrich._FEATURE_DEPS["comments"][0] == "easyocr"
