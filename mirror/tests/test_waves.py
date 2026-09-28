"""Tests for visual waves (mirror/analyze/waves.py) and the wave tables."""

import numpy as np
import pytest

from mirror.analyze.waves import compute_visual_waves, fuse_embedding, contrast_terms, tokenize
from mirror.db.models import (
    get_connection, add_participant, add_session, add_reel, add_reel_text_clip,
    get_latest_wave_run, get_run_waves, get_run_reel_waves, set_wave_human_label,
    add_reel_dom, wipe_all,
)


@pytest.fixture
def fast_umap(monkeypatch):
    """UMAP is heavy (numba JIT); use PCA in its place for tests."""
    from mirror.utils import clustering
    monkeypatch.setattr(clustering, "_umap_reduce",
                        lambda emb, n_components, n_neighbors=15: clustering._pca_reduce(emb, n_components))


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _center(seed):
    return _unit(np.random.default_rng(seed).normal(size=512))


def _near(center, rng, scale=0.02):
    return _unit(center + rng.normal(scale=scale, size=512))


def _seed_db(env, sessions):
    """sessions: list of (session_date, source, [(embedding, dwell, caption), ...])."""
    ids = []
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        for date, source, reels in sessions:
            sid = add_session(conn, "me", source, date, duration_sec=60)
            ids.append(sid)
            for i, (emb, dwell, caption) in enumerate(reels, start=1):
                rid = add_reel(conn, sid, reel_index=i, duration_viewed_sec=dwell,
                               embedding=[float(x) for x in emb] if emb is not None else None)
                if caption:
                    add_reel_text_clip(conn, rid, "caption", caption, embedding=None)
    return ids


def _three_waves(rng, per_cluster=8):
    a, b, c = _center(1), _center(2), _center(3)
    reels = []
    for _ in range(per_cluster):
        reels.append((_near(a, rng), 20.0, "gym bulk protein mewing"))
        reels.append((_near(b, rng), 1.0, "recipe pasta dinner"))
        reels.append((_near(c, rng), 2.0, None))
    return reels


def test_fused_embedding_image_only_when_no_caption():
    img = _center(10)
    assert np.allclose(fuse_embedding(img, {}), img)
    cap = _center(11)
    fused = fuse_embedding(img, {"caption": cap}, text_weight=0.5)
    assert np.allclose(fused, _unit(img + 0.5 * cap))
    assert np.isclose(np.linalg.norm(fused), 1.0)
    # no caption: mean of ocr and transcript
    ocr, tx = _center(12), _center(13)
    expected = _unit(img + 0.5 * _unit((ocr + tx) / 2))
    assert np.allclose(fuse_embedding(img, {"ocr": ocr, "transcript": tx}), expected, atol=1e-6)
    # caption wins over ocr
    assert np.allclose(fuse_embedding(img, {"caption": cap, "ocr": ocr}), fused)
    # weight 0 means image only
    assert np.allclose(fuse_embedding(img, {"caption": cap}, text_weight=0), img)


def test_waves_keep_noise_row(env, mock_clip, fast_umap):
    rng = np.random.default_rng(0)
    reels = _three_waves(rng)
    outliers = [(_center(100 + k), 3.0, None) for k in range(4)]
    _seed_db(env, [("2026-09-20T10:00:00", "browser", reels + outliers)])
    result = compute_visual_waves("me", min_cluster_size=5, db_path=env["db_path"])

    assert result["n_reels"] == 28
    with get_connection(env["db_path"]) as conn:
        run = get_latest_wave_run(conn, "me")
        waves = get_run_waves(conn, run["id"])
        assigned = get_run_reel_waves(conn, run["id"])
    assert len(assigned) == 28  # every reel is in the run, noise included
    assert result["n_waves"] >= 3
    noise = [w for w in waves if w["wave_id"] == -1]
    assert len(noise) == 1 and noise[0]["label"] == "unclustered"
    assert noise[0]["reel_count"] == sum(1 for a in assigned if a["wave_id"] == -1) >= 4
    assert sum(w["reel_count"] for w in waves) == 28


def test_waves_dwell_share_vs_reel_share(env, mock_clip, fast_umap):
    rng = np.random.default_rng(1)
    _seed_db(env, [("2026-09-20T10:00:00", "browser", _three_waves(rng))])
    compute_visual_waves("me", min_cluster_size=5, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        waves = get_run_waves(conn, get_latest_wave_run(conn, "me")["id"])
    assert sum(w["dwell_share"] for w in waves) == pytest.approx(1.0)
    assert sum(w["reel_share"] for w in waves) == pytest.approx(1.0)
    # the 20s-dwell wave holds a third of the reels but most of the dwell
    linger = max(waves, key=lambda w: w["dwell_share"])
    assert linger["reel_share"] == pytest.approx(1 / 3)
    assert linger["dwell_share"] == pytest.approx(20 / 23)
    assert "gym" in linger["auto_label"] or "protein" in linger["auto_label"]


def test_waves_per_session_counts_chronological(env, mock_clip, fast_umap):
    rng = np.random.default_rng(2)
    a = _center(1)
    b = _center(2)
    # inserted out of chronological order; wave b dies after the first session
    later = [(_near(a, rng), 3.0, None) for _ in range(6)]
    earlier = [(_near(a, rng), 3.0, None) for _ in range(3)] + [(_near(b, rng), 3.0, None) for _ in range(6)]
    middle = [(_near(a, rng), 3.0, None) for _ in range(3)]
    ids = _seed_db(env, [
        ("2026-09-25T21:00:00", "browser", later),
        ("2026-09-20T09:00:00", "video", earlier),
        ("2026-09-22T12:00:00", "browser", middle),
    ])
    compute_visual_waves("me", min_cluster_size=4, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        waves = get_run_waves(conn, get_latest_wave_run(conn, "me")["id"])
    chronological = [str(ids[1]), str(ids[2]), str(ids[0])]
    for w in waves:
        assert list(w["per_session_counts"].keys()) == chronological
        assert sum(w["per_session_counts"].values()) == w["reel_count"]
    dying = next(w for w in waves if w["reel_count"] == 6 and w["session_count"] == 1)
    assert list(dying["per_session_counts"].values()) == [6, 0, 0]
    assert dying["first_seen"] == dying["last_seen"] == "2026-09-20T09:00:00"
    spanning = next(w for w in waves if w["session_count"] == 3)
    assert spanning["first_seen"] == "2026-09-20T09:00:00"
    assert spanning["last_seen"] == "2026-09-25T21:00:00"


def test_waves_span_browser_and_phone_sources(env, mock_clip, fast_umap):
    rng = np.random.default_rng(3)
    a, b = _center(1), _center(2)
    _seed_db(env, [
        ("2026-09-20T09:00:00", "video",
         [(_near(a, rng), 3.0, None) for _ in range(5)] + [(_near(b, rng), 3.0, None) for _ in range(5)]),
        ("2026-09-21T09:00:00", "browser",
         [(_near(a, rng), 3.0, None) for _ in range(5)] + [(_near(b, rng), 3.0, None) for _ in range(5)]),
    ])
    compute_visual_waves("me", min_cluster_size=4, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        assigned = get_run_reel_waves(conn, get_latest_wave_run(conn, "me")["id"])
    sources_by_wave = {}
    for a_ in assigned:
        sources_by_wave.setdefault(a_["wave_id"], set()).add(a_["source"])
    assert any(s == {"video", "browser"} for w, s in sources_by_wave.items() if w != -1)


def test_waves_skip_reels_without_image_embedding(env, mock_clip, fast_umap):
    rng = np.random.default_rng(4)
    reels = [(_near(_center(1), rng), 2.0, None) for _ in range(6)] + [(None, 2.0, "text only")]
    _seed_db(env, [("2026-09-20T09:00:00", "browser", reels)])
    assert compute_visual_waves("me", db_path=env["db_path"])["n_reels"] == 6


def test_waves_small_n_warns_and_runs(env, mock_clip, fast_umap, capsys):
    rng = np.random.default_rng(5)
    _seed_db(env, [("2026-09-20T09:00:00", "browser",
                    [(_near(_center(1), rng), 2.0, None) for _ in range(3)])])
    result = compute_visual_waves("me", min_cluster_size=5, db_path=env["db_path"])
    assert "Only 3 reels" in capsys.readouterr().out
    assert result["n_waves"] == 0 and result["noise_count"] == 3


def test_waves_runs_append_and_rename(env, mock_clip, fast_umap):
    rng = np.random.default_rng(6)
    _seed_db(env, [("2026-09-20T10:00:00", "browser", _three_waves(rng))])
    first = compute_visual_waves("me", db_path=env["db_path"])
    second = compute_visual_waves("me", db_path=env["db_path"])
    assert second["run_id"] > first["run_id"]
    with get_connection(env["db_path"]) as conn:
        assert get_latest_wave_run(conn, "me")["id"] == second["run_id"]
        wave_id = get_run_waves(conn, second["run_id"])[0]["wave_id"]
        assert set_wave_human_label(conn, second["run_id"], wave_id, "looksmaxxing")
        assert not set_wave_human_label(conn, second["run_id"], 999, "nope")
        top = get_run_waves(conn, second["run_id"])[0]
    assert top["label"] == "looksmaxxing" and top["auto_label"] != "looksmaxxing"


def test_contrast_terms_prefers_wave_specific_words():
    wave = [tokenize("#gym bulk protein"), tokenize("gym protein shake"), tokenize("gym day")]
    rest = [tokenize("pasta recipe"), tokenize("the day was long"), tokenize("pasta night")]
    terms = contrast_terms(wave, wave + rest, k=3)
    assert terms[0] == "gym"
    assert "day" not in terms[:1]
    assert "the" not in tokenize("the day")
    assert "gym" in tokenize("#GYM")


def test_wipe_all_clears_new_tables(env, mock_clip, fast_umap):
    rng = np.random.default_rng(7)
    _seed_db(env, [("2026-09-20T10:00:00", "browser", _three_waves(rng))])
    with get_connection(env["db_path"]) as conn:
        rid = conn.execute("SELECT id FROM reels LIMIT 1").fetchone()[0]
        add_reel_dom(conn, rid, account_hash="x" * 64, caption="hello")
    compute_visual_waves("me", db_path=env["db_path"])
    tables = ["reel_dom", "reel_text_clip", "wave_runs", "reel_waves", "waves"]
    with get_connection(env["db_path"]) as conn:
        assert all(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] > 0 for t in tables)
        wipe_all(conn)
    with get_connection(env["db_path"]) as conn:
        for t in tables + ["reels", "sessions", "participants"]:
            assert conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0, t


def test_strays_absorbed_by_clustering_are_demoted_to_noise():
    from mirror.analyze.waves import demote_outliers
    rng = np.random.default_rng(8)
    a = _center(1)
    members = [_near(a, rng) for _ in range(12)]
    strays = [_center(200 + k) for k in range(2)]
    fused = np.stack(members + strays)
    labels = np.zeros(len(fused), dtype=int)  # clustering put everything in wave 0
    out = demote_outliers(fused, labels, min_cluster_size=5)
    assert list(out[:12]) == [0] * 12
    assert list(out[12:]) == [-1, -1]


def test_wave_below_min_size_after_demotion_dissolves():
    from mirror.analyze.waves import demote_outliers
    rng = np.random.default_rng(9)
    a = _center(1)
    fused = np.stack([_near(a, rng) for _ in range(4)] + [_center(300 + k) for k in range(2)])
    out = demote_outliers(fused, np.zeros(6, dtype=int), min_cluster_size=5)
    assert (out == -1).all()
