"""Tests for the discourse layer: embeddings, discourse waves, CLI, and dashboard."""

import numpy as np
import pytest
from click.testing import CliRunner

from mirror.db.models import (
    get_connection, add_participant, add_session, add_reel, add_reel_transcript,
    add_reel_ocr, add_reel_dom, add_reel_comments, add_reel_text_clip, get_reel_discourse,
    get_latest_wave_run, get_participant_wave_runs, get_run_waves, get_run_reel_waves,
    get_audit_summary, wipe_all,
)
from mirror.enrich import discourse as dsc
from mirror.utils import embeddings


@pytest.fixture
def fast_umap(monkeypatch):
    from mirror.utils import clustering
    monkeypatch.setattr(clustering, "_umap_reduce",
                        lambda emb, n_components, n_neighbors=15: clustering._pca_reduce(emb, n_components))


# ---------------------------------------------------------------------------
# Text cleaning and embedding
# ---------------------------------------------------------------------------

def test_whisper_hallucinations_dropped_real_speech_kept():
    assert dsc.clean_transcript("Thank you for watching!") == ""
    assert dsc.clean_transcript("♪ ♪ Gracias. ♪") == ""
    assert dsc.clean_transcript("Subtítulos realizados por la comunidad de Amara.org") == ""
    real = "Nobody tells you that discipline is just remembering what you want."
    assert dsc.clean_transcript(real) == real
    assert dsc.clean_transcript("Thank you. The rent is too high and wages are flat.") != ""


def test_chunking_reads_long_text_in_full(monkeypatch):
    seen = []

    class FakeModel:
        def encode(self, texts, **kw):
            seen.extend(texts)
            return np.stack([np.eye(embeddings.DISCOURSE_DIM)[len(t.split()) % 384] for t in texts])

    monkeypatch.setattr(embeddings, "_load_discourse_model", lambda: FakeModel())
    long_text = " ".join(f"w{i}" for i in range(150))          # 150 words -> 60, 60, 30
    out = embeddings.embed_discourse_groups([[long_text], ["two comments here", "and another"], []])
    assert [len(t.split()) for t in seen] == [60, 60, 30, 3, 2]
    assert out.shape == (3, embeddings.DISCOURSE_DIM)
    assert np.isclose(np.linalg.norm(out[0]), 1.0) and np.isclose(np.linalg.norm(out[1]), 1.0)
    assert not out[2].any()                                     # empty group stays zero
    assert embeddings.chunk_words("") == []


def _reel(conn, sid, i, dwell=4.0, spoken=None, onscreen=None, caption=None, comments=None,
          embedding=True):
    rid = add_reel(conn, sid, reel_index=i, duration_viewed_sec=dwell,
                   embedding=[float(x) for x in np.random.default_rng(i).normal(size=512)]
                   if embedding else None)
    if spoken is not None:
        add_reel_transcript(conn, rid, transcript_text=spoken)
    if onscreen is not None:
        add_reel_ocr(conn, rid, combined_text=onscreen)
    if caption is not None:
        add_reel_dom(conn, rid, caption=caption)
    if comments is not None:
        add_reel_comments(conn, rid, sheet_spans=[[1, 2]], sheet_seconds=1.0, confirmed=True,
                          comments=comments, comments_seen=len(comments))
    return rid


def test_discourse_rows_per_source_and_idempotent(env, mock_clip):
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-10-03T20:00:00")
        rid = _reel(conn, sid, 0, spoken="rent is due and wages stay flat @landlord_guy",
                    onscreen="POV: your landlord", comments=["this is so real", "move out lol"])
        silent = _reel(conn, sid, 1, spoken="Thank you for watching.")
    counts = dsc.embed_discourse_session(sid, db_path=env["db_path"])
    assert counts == {"spoken": 1, "onscreen": 1, "caption": 0, "comments": 1}
    with get_connection(env["db_path"]) as conn:
        rows = {r["text_source"]: r for r in get_reel_discourse(conn, rid)}
        assert get_reel_discourse(conn, silent) == []
    assert "landlord_guy" not in rows["spoken"]["text"] and "@[account]" in rows["spoken"]["text"]
    assert rows["comments"]["text"] == "this is so real\nmove out lol"
    assert rows["spoken"]["model"] == embeddings.DISCOURSE_MODEL
    assert len(rows["spoken"]["embedding"]) == embeddings.DISCOURSE_DIM
    # unchanged: nothing re-embedded
    calls = mock_clip["discourse"]
    assert sum(dsc.embed_discourse_session(sid, db_path=env["db_path"]).values()) == 0
    assert mock_clip["discourse"] == calls
    # a source that disappears loses its row
    with get_connection(env["db_path"]) as conn:
        conn.execute("DELETE FROM reel_ocr WHERE reel_id = ?", (rid,))
    dsc.embed_discourse_session(sid, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        assert {r["text_source"] for r in get_reel_discourse(conn, rid)} == {"spoken", "comments"}


def test_browser_ingest_embeds_caption_discourse(env, mock_clip):
    from mirror.ingest.browser import ingest_browser_session
    from mirror.tests.conftest import build_export
    result = ingest_browser_session(build_export(env["tmp"], form="zip"), "me",
                                    data_dir=env["data_dir"], db_path=env["db_path"])
    assert result["discourse"] == 2
    with get_connection(env["db_path"]) as conn:
        rows = conn.execute("SELECT text_source, text FROM reel_discourse").fetchall()
    assert {r["text_source"] for r in rows} == {"caption"}
    assert all("Song Title" not in r["text"] for r in rows)    # the sound is not the message


# ---------------------------------------------------------------------------
# Discourse waves
# ---------------------------------------------------------------------------

TOPICS = {
    "rent": "rent is due again and wages stay flat landlord",
    "gym": "discipline gym every morning no excuses grind",
    "faith": "god has a plan pray trust the timing faith",
}


@pytest.fixture
def topic_vectors(monkeypatch):
    """Discourse model fake where each topic's texts land near one center."""
    rng = np.random.default_rng(7)
    centers = {k: rng.normal(size=embeddings.DISCOURSE_DIM) for k in TOPICS}

    def fake(groups):
        out = []
        for pieces in groups:
            text = " ".join(pieces)
            key = next((k for k, t in TOPICS.items() if t.split()[0] in text), None)
            base = centers[key] if key else rng.normal(size=embeddings.DISCOURSE_DIM)
            v = base + rng.normal(scale=0.05, size=embeddings.DISCOURSE_DIM)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)
    monkeypatch.setattr(embeddings, "embed_discourse_groups", fake)


def _seed_feed(env, sessions=3, per_topic=3, wordless=2):
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        for s in range(sessions):
            sid = add_session(conn, "me", "video", f"2026-10-0{s + 1}T20:00:00")
            i = 0
            for topic, text in TOPICS.items():
                for k in range(per_topic):
                    _reel(conn, sid, i, dwell=12.0 if topic == "rent" else 3.0,
                          spoken=f"{text} {k}",
                          comments=["so true honestly", "lol same here"] if topic == "rent" else None)
                    i += 1
            for _ in range(wordless):
                _reel(conn, sid, i, dwell=2.0)
                i += 1
    dsc.embed_discourse_all("me", db_path=env["db_path"])


def test_discourse_waves_cluster_by_message_and_keep_no_words(env, mock_clip, topic_vectors, fast_umap):
    from mirror.analyze.discourse import compute_discourse_waves, NO_WORDS_ID
    _seed_feed(env)
    result = compute_discourse_waves("me", min_cluster_size=4, db_path=env["db_path"])
    assert result["n_reels"] == 33 and result["n_worded"] == 27 and result["no_words"] == 6
    assert result["n_waves"] == 3
    with get_connection(env["db_path"]) as conn:
        run = get_latest_wave_run(conn, "me", "discourse")
        waves = {w["wave_id"]: w for w in get_run_waves(conn, run["id"])}
        rows = get_run_reel_waves(conn, run["id"], text_layer="discourse")
    assert run["layer"] == "discourse" and run["params"]["no_words"] == 6
    nw = waves[NO_WORDS_ID]
    assert nw["label"] == "no words" and nw["reel_count"] == 6
    assert sum(w["reel_share"] for w in waves.values()) == pytest.approx(1.0)
    assert sum(w["dwell_share"] for w in waves.values()) == pytest.approx(1.0)
    rent = next(w for w in waves.values() if "rent" in (w["auto_label"] or ""))
    assert rent["dwell_share"] > rent["reel_share"]               # the thumb lingers on rent
    assert all(r["x"] is None for r in rows if r["wave_id"] == NO_WORDS_ID)
    assert all(r["text"] for r in rows if r["wave_id"] != NO_WORDS_ID)
    # labels never come from comments
    assert all("honestly" not in (w["auto_label"] or "") for w in waves.values())


def test_comments_do_not_move_a_reel(env, mock_clip):
    from mirror.analyze.discourse import discourse_vector
    a = np.ones(4)
    assert np.allclose(discourse_vector({"spoken": a}), discourse_vector({"spoken": a, "comments": -a}))
    assert discourse_vector({"comments": a}) is None


def test_layers_do_not_shadow_each_other(env, mock_clip, topic_vectors, fast_umap):
    from mirror.analyze.discourse import compute_discourse_waves
    from mirror.analyze.waves import compute_visual_waves
    _seed_feed(env)
    compute_visual_waves("me", min_cluster_size=4, db_path=env["db_path"])
    compute_discourse_waves("me", min_cluster_size=4, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        assert get_latest_wave_run(conn, "me")["layer"] == "visual"
        assert get_latest_wave_run(conn, "me", "discourse")["layer"] == "discourse"
        assert [r["layer"] for r in get_participant_wave_runs(conn, "me")] == ["discourse", "visual"]
        # a run stored before layers existed reads as visual
        conn.execute("INSERT INTO wave_runs (participant_id, params) VALUES ('me', '{}')")
        assert get_latest_wave_run(conn, "me")["params"] == {}


def test_sheet_only_reels_are_not_in_discourse_runs(env, mock_clip, topic_vectors, fast_umap):
    from mirror.analyze.discourse import compute_discourse_waves
    _seed_feed(env)
    with get_connection(env["db_path"]) as conn:
        rid = conn.execute("SELECT id FROM reels ORDER BY id DESC LIMIT 1").fetchone()[0]
        add_reel_comments(conn, rid, sheet_only=True, confirmed=True)
    assert compute_discourse_waves("me", min_cluster_size=4, db_path=env["db_path"])["n_reels"] == 32


def test_no_discourse_yet_is_a_message_not_a_crash(env, mock_clip):
    from mirror.analyze.discourse import compute_discourse_waves
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-10-03T20:00:00")
        _reel(conn, sid, 0)
    assert compute_discourse_waves("me", db_path=env["db_path"])["run_id"] is None


def test_cli_compute_all_layers_and_list(env, mock_clip, topic_vectors, fast_umap):
    from mirror.cli import cli
    _seed_feed(env)
    runner = CliRunner()
    out = runner.invoke(cli, ["waves", "compute", "-p", "me", "--min-cluster-size", "4"])
    assert out.exit_code == 0, out.output
    assert "Visual wave run" in out.output and "Discourse wave run" in out.output
    listed = runner.invoke(cli, ["waves", "list", "-p", "me", "--layer", "discourse"])
    assert listed.exit_code == 0 and "no words" in listed.output and "Discourse run" in listed.output
    only = runner.invoke(cli, ["waves", "compute", "-p", "me", "--layer", "discourse",
                               "--min-cluster-size", "4"])
    assert "Visual wave run" not in only.output


def test_cli_enrich_discourse(env, mock_clip):
    from mirror.cli import cli
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-10-03T20:00:00")
        _reel(conn, sid, 0, spoken="rent is due again and wages stay flat")
    out = CliRunner().invoke(cli, ["enrich", "discourse", "-p", "me"])
    assert out.exit_code == 0, out.output
    assert "1 spoken" in out.output


def test_wipe_and_audit_cover_new_tables(env, mock_clip):
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-10-03T20:00:00")
        _reel(conn, sid, 0, spoken="rent is due again and wages stay flat", comments=["so real ok"])
    dsc.embed_discourse_session(sid, db_path=env["db_path"])
    with get_connection(env["db_path"]) as conn:
        audit = get_audit_summary(conn)
        assert audit["total_comments"] == 1 and audit["total_discourse"] == 2
        assert audit["participants"][0]["comments"] == 1
        wipe_all(conn)
        assert conn.execute("SELECT COUNT(*) FROM reel_discourse").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM reel_comments").fetchone()[0] == 0


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def test_crosstab_counts_shared_reels():
    from mirror.dashboard import waves_view as wv
    vw = [{"wave_id": 0, "auto_label": "gym", "reel_count": 3},
          {"wave_id": -1, "auto_label": "unclustered", "reel_count": 1}]
    dw = [{"wave_id": 0, "auto_label": "discipline", "reel_count": 2},
          {"wave_id": 1, "auto_label": "rent", "reel_count": 1},
          {"wave_id": -2, "auto_label": "no words", "reel_count": 1}]
    vr = [{"reel_id": i, "wave_id": w} for i, w in [(1, 0), (2, 0), (3, 0), (4, -1)]]
    dr = [{"reel_id": i, "wave_id": w} for i, w in [(1, 0), (2, 0), (3, 1), (4, -2), (9, 0)]]
    ct = wv.crosstab(vr, vw, dr, dw)
    assert ct["shared"] == 4
    assert ct["rows"] == ["0 · discipline", "1 · rent", "no words"]
    assert ct["cols"] == ["0 · gym", "unclustered"]
    assert ct["z"] == [[2, 0], [1, 0], [0, 1]]
    fig = wv.build_crosstab_figure(ct)
    assert len(fig.layout.annotations) == 3            # one per non-empty cell


def test_quotes_comments_sounds_helpers():
    from mirror.dashboard import waves_view as wv
    wave = {"representative_reel_ids": [3, 1, 2]}
    rows = {1: {"onscreen": "POV text", "spoken": "said words here"}, 2: {"caption": "cap"},
            3: {"comments": "not a quote"}}
    quotes = wv.wave_quotes(wave, rows)
    assert [(q["reel_id"], q["source"]) for q in quotes] == [(1, "spoken"), (2, "caption")]
    n, sample = wv.wave_comments([1, 2, 3], {1: ["a1 x", "a2 x", "a3 x"], 3: ["c1 x"]}, limit=3)
    assert n == 2 and sample == ["a1 x", "c1 x", "a2 x"]
    assert wv.wave_sounds([1, 2, 3], {1: "Song · A", 2: "Song · A", 3: "Original audio"}) == [("Song · A", 2)]
    assert wv.snippet("word " * 100, 20).endswith("…")


def test_no_words_band_is_hatched_and_off_the_map():
    from mirror.dashboard import waves_view as wv
    waves = [{"wave_id": 0, "auto_label": "rent", "reel_count": 1},
             {"wave_id": -2, "auto_label": "no words", "reel_count": 1}]
    rows = [{"reel_id": 1, "wave_id": 0, "x": 0.0, "y": 0.0, "reel_index": 0, "session_id": 1,
             "session_date": "2026-10-03T20:00:00", "source": "video", "duration_viewed_sec": 3.0},
            {"reel_id": 2, "wave_id": -2, "x": None, "y": None, "reel_index": 1, "session_id": 1,
             "session_date": "2026-10-03T20:00:00", "source": "video", "duration_viewed_sec": 3.0}]
    fig = wv.build_strat_figure(rows, waves)
    nowords = [t for t in fig.data if t.name == "no words"]
    assert nowords and nowords[0].marker.pattern.shape == "/"
    mp = wv.build_map_figure(rows, waves)
    assert sum(len(t.x) for t in mp.data) == 1
    for w in waves:
        w.update(session_count=1, first_seen=None, last_seen=None, dwell_share=0.5, reel_share=0.5)
    assert wv.wave_table_rows(waves)[1]["wave"] == "··"


def _run_page(env):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    root = str(Path(__file__).resolve().parents[2])
    script = f'''
import os, sys
os.environ["MIRROR_DB_PATH"] = {str(env["db_path"])!r}
sys.path.insert(0, {root!r})
from mirror.dashboard.waves_view import render_waves
render_waves("me")
'''
    at = AppTest.from_string(script, default_timeout=30)
    at.run()
    return at


def test_page_discourse_layer_and_crosstab(env, mock_clip, topic_vectors, fast_umap):
    from mirror.analyze.discourse import compute_discourse_waves
    from mirror.analyze.waves import compute_visual_waves
    _seed_feed(env)
    compute_visual_waves("me", min_cluster_size=4, db_path=env["db_path"])
    compute_discourse_waves("me", min_cluster_size=4, db_path=env["db_path"])
    at = _run_page(env)
    assert not at.exception
    assert any("Look × message" in m.value for m in at.markdown)
    at.radio(key="waves_layer").set_value("Discourse · what it says").run()
    assert not at.exception
    labels = list(at.dataframe[0].value["label"])
    assert "no words" in labels
    rent = next(o for o in at.selectbox(key="waves_selected_discourse").options if "rent" in o)
    box = at.selectbox(key="waves_selected_discourse")
    wid = box.options.index(rent)
    box.set_value([None, *[int(x.split(" · ")[0]) if x.split(" · ")[0].lstrip("-").isdigit()
                           else {"—": -1, "··": -2}[x.split(" · ")[0]]
                           for x in box.options[1:]]][wid]).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "What it says" in text and "What came back" in text
    assert "so true honestly" in text


def test_page_discourse_layer_without_a_run(env, mock_clip, fast_umap):
    from mirror.analyze.waves import compute_visual_waves
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "video", "2026-10-03T20:00:00")
        for i in range(6):
            _reel(conn, sid, i)
    compute_visual_waves("me", min_cluster_size=4, db_path=env["db_path"])
    at = _run_page(env)
    at.radio(key="waves_layer").set_value("Discourse · what it says").run()
    assert not at.exception
    assert any("--layer discourse" in c.value for c in at.code)


def test_short_filler_only_drops_when_it_is_everything():
    assert dsc.clean_transcript("I love you") == "I love you"
    assert dsc.clean_transcript("thank you thank you bye") == ""


def test_dashboard_text_is_inert():
    from mirror.dashboard import waves_view as wv
    out = wv.md_escape('<img src="https://tracker/x.png"> ![a](https://t) [link](https://t)')
    assert "<img" not in out and "](" not in out
