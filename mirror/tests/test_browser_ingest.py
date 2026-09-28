"""Tests for `mirror ingest browser` (mirror/ingest/browser.py)."""

import json

import pytest

from mirror.db.models import (
    get_connection, get_all_sessions, get_session_reels, get_session_dom,
    get_session_engagement, get_session_ads, get_session_text_clips,
)
from mirror.ingest.browser import ingest_browser_session, parse_manifest, merge_recycled_duplicates
from mirror.tests.conftest import build_export, default_reels, SECRET_HANDLE


def _ingest(path, env, **kw):
    return ingest_browser_session(path, "me", data_dir=env["data_dir"],
                                  db_path=env["db_path"], **kw)


def _reels(env, session_id):
    with get_connection(env["db_path"]) as conn:
        return get_session_reels(conn, session_id)


def test_ingest_zip_nested_folder(env, mock_clip):
    path = build_export(env["tmp"], form="zip", shape="raw", nested=True)
    result = _ingest(path, env)
    assert result["reel_count"] == 3
    assert result["screenshots"] == 2
    reels = _reels(env, result["session_id"])
    assert [r["reel_index"] for r in reels] == [1, 2, 3]
    with_img = [r for r in reels if r["embedding"]]
    assert len(with_img) == 2
    for r in with_img:
        assert r["thumbnail_path"].endswith(f"reel_{r['reel_index']:03d}.jpg")
        assert "browser_2026-09-27T20-00-00-000Z" in r["thumbnail_path"]
        assert r["raw_tags"]["content_type"] == "meme"
    # the temp extraction is gone; only the copied frames remain
    assert not list(env["tmp"].glob("mirror_browser_*"))


def test_ingest_zip_manifest_at_root(env, mock_clip):
    path = build_export(env["tmp"], form="zip", nested=False)
    assert _ingest(path, env)["screenshots"] == 2


def test_ingest_directory(env, mock_clip):
    path = build_export(env["tmp"], form="dir", shape="built")
    result = _ingest(path, env)
    assert result["reel_count"] == 3 and result["screenshots"] == 2


def test_ingest_json_fallback_warns(env, mock_clip, capsys):
    path = build_export(env["tmp"], form="json")
    result = _ingest(path, env)
    out = capsys.readouterr().out
    assert "cannot join visual waves" in out
    assert result["reel_count"] == 3
    assert result["screenshots"] == 0
    assert all(r["embedding"] is None for r in _reels(env, result["session_id"]))


def test_manifest_both_shapes_parse(env):
    raw = json.loads(json.dumps({"reels": default_reels(), "session_start": "2026-09-27T20:00:00Z",
                                 "session_end": "2026-09-27T20:05:00Z"}))
    built = dict(raw, session_duration_ms=300000, mirror_glass_version="0.1.0", browser="ua")
    for r in built["reels"]:
        r["screenshot_file"] = f"screenshots/reel_{r['reel_index']:03d}.jpg"
    a, b = parse_manifest(raw), parse_manifest(built)
    assert a["session"]["duration_sec"] == b["session"]["duration_sec"] == 300.0
    assert [r["username"] for r in a["reels"]] == [r["username"] for r in b["reels"]]
    assert a["reels"][1]["like_count"] == 1200  # "1.2K" string parsed
    assert b["reels"][0]["screenshot_file"] == "screenshots/reel_001.jpg"
    assert b["session"]["mirror_glass_version"] == "0.1.0"


def test_missing_screenshot_reel_still_ingests(env, mock_clip):
    path = build_export(env["tmp"], form="zip", shape="built")
    result = _ingest(path, env)
    reels = _reels(env, result["session_id"])
    reel2 = next(r for r in reels if r["reel_index"] == 2)
    assert reel2["embedding"] is None and reel2["thumbnail_path"] is None
    with get_connection(env["db_path"]) as conn:
        dom = {d["reel_index"]: d for d in get_session_dom(conn, result["session_id"])}
    assert dom[2]["caption"].startswith("Paid partnership")


def test_dedup_skips_and_force_reingests(env, mock_clip):
    path = build_export(env["tmp"], form="zip")
    first = _ingest(path, env)
    second = _ingest(path, env)
    assert second["skipped"] is True and second["session_id"] == first["session_id"]
    third = _ingest(path, env, force=True)
    assert third["skipped"] is False and third["session_id"] != first["session_id"]
    with get_connection(env["db_path"]) as conn:
        sessions = get_all_sessions(conn, "me")
        assert len(sessions) == 1
        orphans = conn.execute(
            "SELECT COUNT(*) FROM reel_dom WHERE reel_id NOT IN (SELECT id FROM reels)"
        ).fetchone()[0]
    assert orphans == 0


def test_account_hash_never_plaintext(env, mock_clip):
    path = build_export(env["tmp"], form="zip")
    result = _ingest(path, env)
    with get_connection(env["db_path"]) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        dom = get_session_dom(conn, result["session_id"])
    assert dom[0]["account_hash"] and len(dom[0]["account_hash"]) == 64
    assert dom[0]["account_hash"] != dom[1]["account_hash"]
    needle = SECRET_HANDLE.encode()
    for f in env["db_path"].parent.glob("mirror.db*"):
        assert needle not in f.read_bytes(), f"plaintext handle found in {f.name}"
        assert needle.upper() not in f.read_bytes()
    # the handle inside the caption and the audio label is scrubbed too
    assert "@[account]" in dom[0]["caption"]
    assert dom[0]["audio_label"] == "Original audio"
    # salt exists locally and is reused
    assert (env["data_dir"] / "keys" / "account_salt").exists()


def test_same_handle_hashes_identically_across_sessions(env, mock_clip):
    a = _ingest(build_export(env["tmp"] / "a", form="zip"), env)
    b = _ingest(build_export(env["tmp"] / "b", form="zip",
                             session_start="2026-09-28T20:00:00.000Z"), env)
    with get_connection(env["db_path"]) as conn:
        ha = get_session_dom(conn, a["session_id"])[0]["account_hash"]
        hb = get_session_dom(conn, b["session_id"])[0]["account_hash"]
    assert ha == hb


def test_dwell_maps_to_engagement_level(env, mock_clip):
    result = _ingest(build_export(env["tmp"], form="zip"), env)
    reels = {r["reel_index"]: r for r in _reels(env, result["session_id"])}
    # dwell 12s, 0.9s, 4s; mean 5.63s
    assert reels[1]["engagement_level"] == "high"
    assert reels[2]["engagement_level"] == "skip" and reels[2]["skipped"] == 1
    assert reels[3]["engagement_level"] == "medium"
    assert reels[1]["duration_viewed_sec"] == pytest.approx(12.0)


def test_sponsored_and_paid_partnership_mapping(env, mock_clip):
    result = _ingest(build_export(env["tmp"], form="zip"), env)
    with get_connection(env["db_path"]) as conn:
        ads = {a["reel_index"]: a for a in get_session_ads(conn, result["session_id"])}
    assert ads[1]["ad_type"] == "organic" and ads[1]["is_sponsored"] == 0
    assert ads[2]["ad_type"] == "paid_partnership" and ads[2]["is_sponsored"] == 1
    assert ads[3]["ad_type"] == "sponsored" and ads[3]["is_sponsored"] == 1
    assert result["sponsored"] == 2


def test_like_count_goes_to_reel_engagement_with_tier(env, mock_clip):
    from mirror.enrich.engagement_ocr import classify_engagement_tier
    result = _ingest(build_export(env["tmp"], form="zip"), env)
    with get_connection(env["db_path"]) as conn:
        eng = {e["reel_index"]: e for e in get_session_engagement(conn, result["session_id"])}
    assert eng[1]["like_count"] == 1838
    assert eng[1]["engagement_tier"] == classify_engagement_tier(1838)
    assert eng[1]["ocr_confidence"] is None
    assert eng[2]["like_count"] == 1200
    assert eng[3]["like_count"] is None and eng[3]["engagement_tier"] == "unknown"


def test_caption_text_clip_rows(env, mock_clip):
    result = _ingest(build_export(env["tmp"], form="zip"), env)
    with get_connection(env["db_path"]) as conn:
        rows = get_session_text_clips(conn, result["session_id"])
    by_index = {r["reel_index"]: r for r in rows}
    assert set(by_index) == {1, 2}  # reel 3 has no caption or audio label
    assert all(r["text_source"] == "caption" and len(r["embedding"]) == 512 for r in rows)
    assert "Song Title" in by_index[2]["text"]
    assert SECRET_HANDLE not in by_index[1]["text"]


def test_no_embeddings_flag_skips_clip_embeddings(env, mock_clip):
    result = _ingest(build_export(env["tmp"], form="zip"), env, generate_embeddings=False)
    assert all(r["embedding"] is None for r in _reels(env, result["session_id"]))
    with get_connection(env["db_path"]) as conn:
        rows = get_session_text_clips(conn, result["session_id"])
    assert rows and all(r["embedding"] is None for r in rows)
    assert mock_clip["image"] == 0 and mock_clip["text"] == 0


def test_recycled_duplicates_merge():
    reels = [
        {"reel_index": 1, "username": "a", "caption": "same", "dwell_sec": 9.0,
         "screenshot_file": "__absent__", "liked": False, "interaction_events": []},
        {"reel_index": 2, "username": "A", "caption": "same", "dwell_sec": 0.3,
         "screenshot_file": "screenshots/reel_002.jpg", "liked": True, "interaction_events": []},
        {"reel_index": 3, "username": "b", "caption": "same", "dwell_sec": 2.0,
         "screenshot_file": "__absent__", "liked": False, "interaction_events": []},
        {"reel_index": 4, "username": "b", "caption": None, "dwell_sec": 2.0,
         "screenshot_file": "__absent__", "liked": False, "interaction_events": []},
    ]
    kept, merged = merge_recycled_duplicates(reels)
    assert merged == 1
    assert [r["reel_index"] for r in kept] == [1, 3, 4]
    assert kept[0]["dwell_sec"] == 9.0 and kept[0]["liked"] is True
    assert kept[0]["screenshot_file"] == "screenshots/reel_002.jpg"


def test_zip_slip_rejected(env, mock_clip):
    import zipfile
    bad = env["tmp"] / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "x")
        zf.writestr("manifest.json", "{}")
    with pytest.raises(ValueError, match="Unsafe path"):
        _ingest(bad, env)
    assert not (env["tmp"].parent / "escape.txt").exists()


def test_handle_scrub_respects_word_boundaries():
    from mirror.utils.privacy import scrub_handles
    assert scrub_handles("dance challenge #dance by dance", "dance") == \
        "[account] challenge #dance by [account]"
    assert scrub_handles("there and then", "the") == "there and then"
    assert scrub_handles("big.gym posted", "big.gym") == "[account] posted"
    assert scrub_handles("cc @someone.else", None) == "cc @[account]"


def test_original_audio_alone_is_not_caption_text(env, mock_clip):
    reels = default_reels()
    reels[2]["audio_label"] = "other_person · Original audio"  # reel 3: no caption
    result = _ingest(build_export(env["tmp"], form="zip", reels=reels), env)
    with get_connection(env["db_path"]) as conn:
        rows = {r["reel_index"]: r for r in get_session_text_clips(conn, result["session_id"])}
        dom = {d["reel_index"]: d for d in get_session_dom(conn, result["session_id"])}
    assert 3 not in rows
    assert dom[3]["audio_label"] == "Original audio"
    assert "Original audio" not in rows[1]["text"]
    assert result["captions"] == 2
