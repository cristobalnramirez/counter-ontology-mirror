"""Tests for the phone path: inbox watcher, text-clip, and raw-video deletion."""

from datetime import datetime, timezone
from pathlib import Path

import pytest
from click.testing import CliRunner

from mirror.db.models import (
    get_connection, add_participant, add_session, add_reel, add_reel_ocr,
    add_reel_transcript, get_all_sessions, get_session_text_clips,
)
from mirror.tools import inbox_watcher as w
from mirror.tests.conftest import build_export


@pytest.fixture
def watcher(env, monkeypatch, mock_clip):
    """Watcher wired to the temp DB/data dir, with ingest and enrichment faked."""
    monkeypatch.setattr(w, "DATA_DIR", env["data_dir"])
    monkeypatch.setattr(w, "_wait_for_stable", lambda path, **kw: True)
    calls = {"ingest": [], "enrich": []}
    state = {"enrich_results": None}

    def fake_ingest_video(video_path, participant_id="default", session_date=None,
                          data_dir=None, metadata=None, **kw):
        calls["ingest"].append({"path": video_path, "participant": participant_id,
                                "session_date": session_date, "metadata": metadata})
        with get_connection(env["db_path"]) as conn:
            add_participant(conn, participant_id)
            sid = add_session(conn, participant_id, "video", session_date or "2026-01-01T00:00:00",
                              source_file=str(video_path), metadata=metadata)
            for i in range(2):
                add_reel(conn, sid, reel_index=i, duration_viewed_sec=3.0, embedding=[0.1] * 512)
        return {"session_id": sid, "reel_count": 2}

    def fake_enrich_session(session_id, features=None, data_dir=None, **kw):
        calls["enrich"].append(session_id)
        # the orchestrator extracts a session WAV next to the other data
        with get_connection(env["db_path"]) as conn:
            src = conn.execute("SELECT source_file FROM sessions WHERE id = ?",
                               (session_id,)).fetchone()[0]
            (Path(data_dir) / "audio").mkdir(parents=True, exist_ok=True)
            (Path(data_dir) / "audio" / f"{Path(src).stem}.wav").write_bytes(b"RIFF")
            for (rid,) in conn.execute("SELECT id FROM reels WHERE session_id = ?", (session_id,)):
                add_reel_ocr(conn, rid, combined_text=f"on screen text {rid}")
                add_reel_transcript(conn, rid, transcript_text=f"spoken words {rid}")
        return state["enrich_results"] or {
            "transcribe": "success", "ocr": "success", "engagement": "success",
            "ads": "success", "aesthetics": "success", "audio_mood": "success",
            "audio_id": "skipped: fpcalc not found.",
        }

    import mirror.ingest.video as video_mod
    import mirror.enrich as enrich_mod
    monkeypatch.setattr(video_mod, "ingest_video", fake_ingest_video)
    monkeypatch.setattr(enrich_mod, "enrich_session", fake_enrich_session)
    inbox = env["tmp"] / "inbox"
    inbox.mkdir()
    return {"calls": calls, "state": state, "inbox": inbox, "archive": env["tmp"] / "archive"}


def _video(inbox: Path, name="mirror_session_2026-09-27T20-15-03.mp4", content=b"fake video"):
    p = inbox / name
    p.write_bytes(content)
    return p


def test_session_date_from_mirror_session_filename():
    assert w.parse_session_date("mirror_session_2026-09-27T20-15-03.mp4") == "2026-09-27T20:15:03"
    assert w.parse_session_date("mirror_session_2026-09-27T20:15:03.mp4") == "2026-09-27T20:15:03"
    expected = datetime(2026, 9, 27, 20, 15, 3, tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
    assert w.parse_session_date("mirror_session_2026-09-27T20:15:03Z.mp4") == expected.isoformat()
    assert w.parse_session_date("holiday.mp4") is None


def test_session_date_from_rpreplay_filename():
    expected = datetime.fromtimestamp(1790550000).isoformat(timespec="seconds")
    assert w.parse_session_date("RPReplay_Final1790550000.mp4") == expected
    assert w.parse_session_date("RPReplay_Final1790550000 2.MP4") == expected


def test_filename_date_passed_to_ingest(env, watcher):
    _video(watcher["inbox"], "RPReplay_Final1790550000.mp4")
    w._process_file(watcher["inbox"] / "RPReplay_Final1790550000.mp4", watcher["archive"],
                    participant_id="me")
    call = watcher["calls"]["ingest"][0]
    assert call["session_date"] == datetime.fromtimestamp(1790550000).isoformat(timespec="seconds")
    assert len(call["metadata"]["source_sha256"]) == 64


def test_duplicate_video_hash_skipped(env, watcher):
    first = _video(watcher["inbox"])
    w._process_file(first, watcher["archive"], participant_id="me")
    again = _video(watcher["inbox"], "mirror_session_2026-09-28T09-00-00.mp4")  # same bytes
    result = w._process_file(again, watcher["archive"], participant_id="me")
    assert result["skipped"] is True
    assert len(watcher["calls"]["ingest"]) == 1
    assert not again.exists()
    # --force re-ingests and replaces the old session
    third = _video(watcher["inbox"], "mirror_session_2026-09-28T10-00-00.mp4")
    w._process_file(third, watcher["archive"], participant_id="me", force=True)
    assert len(watcher["calls"]["ingest"]) == 2
    with get_connection(env["db_path"]) as conn:
        assert len(get_all_sessions(conn, "me")) == 1
    # same bytes for a different participant is not a duplicate
    other = _video(watcher["inbox"], "mirror_session_2026-09-28T11-00-00.mp4")
    assert w._process_file(other, watcher["archive"], participant_id="friend")["skipped"] is False


def test_text_clip_rows_from_ocr_and_transcript(env, watcher):
    result = w._process_file(_video(watcher["inbox"]), watcher["archive"], participant_id="me")
    with get_connection(env["db_path"]) as conn:
        rows = get_session_text_clips(conn, result["session_id"])
    sources = sorted(r["text_source"] for r in rows)
    assert sources == ["ocr", "ocr", "transcript", "transcript"]
    assert all(len(r["embedding"]) == 512 for r in rows)
    # standalone entry point is idempotent: nothing new to embed
    from mirror.enrich.text_clip import embed_reel_texts
    assert embed_reel_texts(result["session_id"], db_path=env["db_path"]) == \
        {"ocr": 0, "transcript": 0, "caption": 0}


def test_text_clip_skips_empty_text(env, mock_clip):
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-09-27T20:00:00")
        rid = add_reel(conn, sid, reel_index=0)
        add_reel_ocr(conn, rid, combined_text="   ")
        add_reel_transcript(conn, rid, transcript_text="")
    from mirror.enrich.text_clip import embed_reel_texts
    assert embed_reel_texts(sid, db_path=env["db_path"]) == {"ocr": 0, "transcript": 0, "caption": 0}


def test_video_deleted_only_after_enrichment_succeeds(env, watcher):
    video = _video(watcher["inbox"])
    wav = env["data_dir"] / "audio" / f"{video.stem}.wav"
    result = w._process_file(video, watcher["archive"], participant_id="me")
    assert result["deleted"] is True
    assert not video.exists() and not wav.exists()
    assert not watcher["archive"].exists() or not any(watcher["archive"].iterdir())

    # an enrichment error keeps the video, in the archive, with the reason
    watcher["state"]["enrich_results"] = {"ocr": "error: easyocr crashed", "transcribe": "success"}
    video2 = _video(watcher["inbox"], "mirror_session_2026-09-28T09-00-00.mp4", b"other bytes")
    result2 = w._process_file(video2, watcher["archive"], participant_id="me")
    assert result2["deleted"] is False
    assert any("ocr failed" in r for r in result2["kept_reasons"])
    assert (watcher["archive"] / video2.name).exists()

    # a skipped text feature also keeps it: OCR could never run again without the video
    watcher["state"]["enrich_results"] = {"ocr": "skipped: easyocr not installed", "transcribe": "success"}
    video3 = _video(watcher["inbox"], "mirror_session_2026-09-28T10-00-00.mp4", b"third")
    assert w._process_file(video3, watcher["archive"], participant_id="me")["deleted"] is False


def test_video_kept_when_text_embedding_fails(env, watcher, monkeypatch):
    import mirror.enrich.text_clip as tc
    monkeypatch.setattr(tc, "embed_reel_texts", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no CLIP")))
    result = w._process_file(_video(watcher["inbox"]), watcher["archive"], participant_id="me")
    assert result["deleted"] is False
    assert "text embedding failed" in result["kept_reasons"]


def test_keep_video_flag_retains_source(env, watcher):
    video = _video(watcher["inbox"])
    result = w._process_file(video, watcher["archive"], participant_id="me", keep_video=True)
    assert result["deleted"] is False
    assert (watcher["archive"] / video.name).exists()


def test_deletion_blockers_policy():
    assert w.deletion_blockers({"ocr": "success", "transcribe": "success",
                                "audio_id": "skipped: fpcalc not found."}) == []
    assert w.deletion_blockers(None) == ["enrichment did not run"]
    assert w.deletion_blockers({"aesthetics": "error: boom"}) == ["aesthetics failed (boom)"]


def test_watcher_participant_flag(monkeypatch, tmp_path):
    from mirror.cli import cli
    import mirror.tools.inbox_watcher as mod
    seen = {}
    monkeypatch.setattr(mod, "watch_inbox", lambda inbox, **kw: seen.update(kw, inbox=inbox))
    result = CliRunner().invoke(cli, ["watch", "-p", "me", "--inbox", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert seen["participant_id"] == "me"
    assert seen["annotate"] is False and seen["keep_video"] is False
    CliRunner().invoke(cli, ["watch", "--inbox", str(tmp_path), "--annotate", "--keep-video"])
    assert seen["annotate"] is True and seen["keep_video"] is True


def test_windows_default_inbox_path(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    with pytest.raises(FileNotFoundError) as e:
        w.default_inbox(platform="win32", home=home)
    assert "iCloudDrive" in str(e.value) and "iCloud Drive" in str(e.value)
    # iCloud Drive exists (older "iCloud Drive" layout), inbox not yet: create it
    (home / "iCloud Drive").mkdir()
    inbox = w.default_inbox(platform="win32", home=home)
    assert inbox == home / "iCloud Drive" / "Mirror" / "inbox" and inbox.is_dir()
    # the newer layout wins when present
    (home / "iCloudDrive" / "Mirror" / "inbox").mkdir(parents=True)
    assert w.default_inbox(platform="win32", home=home) == home / "iCloudDrive" / "Mirror" / "inbox"
    assert "Mobile Documents" in str(w.default_inbox(platform="darwin", home=home))


def test_inbox_watcher_routes_zip_to_browser_ingest(env, watcher):
    zip_path = build_export(watcher["inbox"], form="zip")
    result = w._process_file(zip_path, watcher["archive"], participant_id="me")
    assert result["reel_count"] == 3 and result["screenshots"] == 2
    assert watcher["calls"]["ingest"] == []  # not the video pipeline
    assert not zip_path.exists()  # the export (plaintext handles) is not retained
    with get_connection(env["db_path"]) as conn:
        assert [s["source"] for s in get_all_sessions(conn, "me")] == ["browser"]


def test_text_clip_scrubs_mentions(env, mock_clip):
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-09-27T20:00:00")
        rid = add_reel(conn, sid, reel_index=0)
        add_reel_ocr(conn, rid, combined_text="follow @some.creator for more")
    from mirror.enrich.text_clip import embed_reel_texts
    embed_reel_texts(sid, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        text = get_session_text_clips(conn, sid)[0]["text"]
    assert "some.creator" not in text and "@[account]" in text
    # a second run with the same scrubbed text does not re-embed
    assert embed_reel_texts(sid, db_path=env["db_path"])["ocr"] == 0


# --- regressions from the independent review -------------------------------

def test_unfinished_run_is_reprocessed_not_deleted(env, watcher, monkeypatch):
    """Watcher stopped mid-enrichment: the session row (with hash) exists but the
    pipeline never completed. The next run must reprocess, not delete the file."""
    import mirror.enrich as enrich_mod

    def interrupted(*a, **k):
        raise KeyboardInterrupt  # laptop sleeps / Ctrl+C during Whisper
    real = enrich_mod.enrich_session
    monkeypatch.setattr(enrich_mod, "enrich_session", interrupted)
    video = _video(watcher["inbox"])
    with pytest.raises(KeyboardInterrupt):
        w._process_file(video, watcher["archive"], participant_id="me")
    assert video.exists()

    monkeypatch.setattr(enrich_mod, "enrich_session", real)
    result = w._process_file(video, watcher["archive"], participant_id="me")
    assert result["skipped"] is False and result["deleted"] is True
    assert len(watcher["calls"]["ingest"]) == 2
    with get_connection(env["db_path"]) as conn:
        sessions = get_all_sessions(conn, "me")
    assert len(sessions) == 1 and '"pipeline": "complete"' in sessions[0]["metadata"]


def test_archived_failure_moved_back_is_retried(env, watcher):
    watcher["state"]["enrich_results"] = {"ocr": "error: boom", "transcribe": "success"}
    video = _video(watcher["inbox"])
    w._process_file(video, watcher["archive"], participant_id="me")
    archived = watcher["archive"] / video.name
    assert archived.exists()
    watcher["state"]["enrich_results"] = None  # fixed; move it back to retry
    retry = watcher["inbox"] / video.name
    archived.rename(retry)
    result = w._process_file(retry, watcher["archive"], participant_id="me")
    assert result["skipped"] is False and result["deleted"] is True


def test_success_status_without_stored_rows_keeps_video(env, watcher, monkeypatch):
    """Features report "success" even when every reel failed (e.g. the Whisper model
    could not download). Deletion is judged on rows actually stored."""
    import mirror.enrich as enrich_mod

    def success_but_nothing_stored(session_id, **kw):
        return {"ocr": "success", "transcribe": "success"}
    monkeypatch.setattr(enrich_mod, "enrich_session", success_but_nothing_stored)
    video = _video(watcher["inbox"])
    result = w._process_file(video, watcher["archive"], participant_id="me")
    assert result["deleted"] is False
    assert any("ocr stored results for only 0/2" in r for r in result["kept_reasons"])
    assert (watcher["archive"] / video.name).exists()


def test_skipped_browser_export_is_kept(env, watcher):
    first = build_export(watcher["inbox"] / "a", form="zip")
    w._process_file(first, watcher["archive"], participant_id="me")
    again = build_export(watcher["inbox"] / "b", form="zip")  # same session_start
    result = w._process_file(again, watcher["archive"], participant_id="me")
    assert result["skipped"] is True
    assert not again.exists() and (watcher["archive"] / again.name).exists()


def test_json_ingest_is_upgraded_by_later_zip(env, watcher):
    j = build_export(watcher["inbox"] / "a", form="json")
    assert w._process_file(j, watcher["archive"], participant_id="me")["screenshots"] == 0
    z = build_export(watcher["inbox"] / "b", form="zip")
    result = w._process_file(z, watcher["archive"], participant_id="me")
    assert result["skipped"] is False and result["screenshots"] == 2
    with get_connection(env["db_path"]) as conn:
        assert len(get_all_sessions(conn, "me")) == 1


def test_non_mirrorglass_json_is_rejected_and_kept(env, watcher):
    stray = watcher["inbox"] / "liked_posts.json"
    stray.write_text('{"likes_media_likes": [1, 2, 3]}')
    assert w._process_file(stray, watcher["archive"], participant_id="me") is None
    assert stray.exists()
    with get_connection(env["db_path"]) as conn:
        assert get_all_sessions(conn, "me") == []


def test_file_error_does_not_escape_the_watcher(env, watcher, monkeypatch):
    video = _video(watcher["inbox"])

    def locked(*a, **k):
        raise PermissionError("[WinError 32] The process cannot access the file")
    monkeypatch.setattr(w, "_delete_source", locked)
    assert w.safe_process_file(video, watcher["archive"], participant_id="me") is None
    assert video.exists()


def test_zero_reel_session_blocks_deletion():
    reasons = w.deletion_blockers({"ocr": "success", "transcribe": "success"},
                                  {"reels": 0, "ocr": 0, "transcribe": 0})
    assert reasons == ["the session has no reels in the database"]


def test_only_one_watcher_per_data_dir(tmp_path):
    first = w.acquire_watch_lock(tmp_path)
    assert first is not None
    assert w.acquire_watch_lock(tmp_path) is None  # a second watcher is refused
    first.close()  # the OS releases the lock when the holder goes away
    again = w.acquire_watch_lock(tmp_path)
    assert again is not None
    again.close()


def test_locked_video_leaves_no_wav_and_is_cleaned_up_later(env, watcher, monkeypatch):
    video = _video(watcher["inbox"])
    wav = env["data_dir"] / "audio" / f"{video.stem}.wav"
    real_unlink = Path.unlink

    def locked_video(self, *a, **k):
        if self == video:
            raise PermissionError("[WinError 32] file in use")
        return real_unlink(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", locked_video)
    assert w.safe_process_file(video, watcher["archive"], participant_id="me") is None
    assert video.exists() and not wav.exists()  # audio gone even though the video was locked

    monkeypatch.setattr(Path, "unlink", real_unlink)
    result = w._process_file(video, watcher["archive"], participant_id="me")
    assert result["skipped"] is True and not video.exists()


def test_reprocess_discards_stale_wav_and_files(env, watcher, monkeypatch):
    import mirror.enrich as enrich_mod
    real = enrich_mod.enrich_session
    seen = {}

    def interrupted(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(enrich_mod, "enrich_session", interrupted)
    video = _video(watcher["inbox"])
    with pytest.raises(KeyboardInterrupt):
        w._process_file(video, watcher["archive"], participant_id="me")
    stale = env["data_dir"] / "audio" / f"{video.stem}.wav"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"TRUNCATED")  # ffmpeg was cut off mid-extraction

    def recording(session_id, **k):
        seen["stale_wav_present"] = stale.exists()
        return real(session_id, **k)
    monkeypatch.setattr(enrich_mod, "enrich_session", recording)
    assert w._process_file(video, watcher["archive"], participant_id="me")["deleted"] is True
    assert seen["stale_wav_present"] is False


def test_discard_session_removes_its_files_only_inside_data_dir(env):
    frames = env["data_dir"] / "frames" / "session_2026-09-27_20-00-00"
    frames.mkdir(parents=True)
    (frames / "reel_000_thumb.jpg").write_bytes(b"x")
    (env["data_dir"] / "sessions").mkdir()
    sjson = env["data_dir"] / "sessions" / "session_2026-09-27_20-00-00.json"
    sjson.write_text("{}")
    outside = env["tmp"] / "elsewhere" / "keep.jpg"
    outside.parent.mkdir()
    outside.write_bytes(b"y")
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-09-27T20:00:00")
        add_reel(conn, sid, reel_index=0, thumbnail_path=str(frames / "reel_000_thumb.jpg"))
        add_reel(conn, sid, reel_index=1, thumbnail_path=str(outside))
        w._discard_session(conn, sid, env["data_dir"])
    assert not frames.exists() and not sjson.exists()
    assert outside.exists()
    with get_connection(env["db_path"]) as conn:
        assert get_all_sessions(conn, "me") == []


def test_watcher_embeds_discourse(env, watcher):
    import json
    result = w._process_file(_video(watcher["inbox"]), watcher["archive"], participant_id="me")
    with get_connection(env["db_path"]) as conn:
        n = conn.execute("SELECT COUNT(*) FROM reel_discourse WHERE text_source = 'spoken'").fetchone()[0]
        meta = json.loads(conn.execute("SELECT metadata FROM sessions WHERE id = ?",
                                       (result["session_id"],)).fetchone()[0])
    assert n == 2
    assert meta["discourse"] == "ok" and meta["pipeline"] == "complete"


def test_discourse_failure_does_not_keep_the_video(env, watcher, monkeypatch):
    import json
    from mirror.enrich import discourse

    def boom(*a, **k):
        raise RuntimeError("model download failed")
    monkeypatch.setattr(discourse, "embed_discourse_session", boom)
    video = _video(watcher["inbox"])
    result = w._process_file(video, watcher["archive"], participant_id="me")
    assert not video.exists()                       # discourse reads the DB, not the video
    with get_connection(env["db_path"]) as conn:
        meta = json.loads(conn.execute("SELECT metadata FROM sessions WHERE id = ?",
                                       (result["session_id"],)).fetchone()[0])
    assert meta["discourse"] == "failed" and meta["pipeline"] == "complete"


def test_comment_reading_failure_keeps_the_video(env, watcher):
    watcher["state"]["enrich_results"] = {
        "transcribe": "success", "ocr": "success", "aesthetics": "success",
        "comments": "error: comments need the original recording",
    }
    video = _video(watcher["inbox"])
    w._process_file(video, watcher["archive"], participant_id="me")
    assert not video.exists()
    assert list(watcher["archive"].glob("*.mp4"))   # kept in the archive, not deleted
