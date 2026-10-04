"""Tests for the Waves dashboard page (mirror/dashboard/waves_view.py)."""

import math

import pytest

from mirror.dashboard import waves_view as wv


def _waves(n, noise=True):
    out = [{"wave_id": i, "reel_count": 100 - i, "auto_label": f"auto {i}", "human_label": None,
            "session_count": 1, "first_seen": None, "last_seen": None,
            "dwell_share": 0.1, "reel_share": 0.1, "per_session_counts": {}}
           for i in range(n)]
    if noise:
        out.append({"wave_id": -1, "reel_count": 3, "auto_label": "unclustered", "human_label": None,
                    "session_count": 1, "first_seen": None, "last_seen": None,
                    "dwell_share": 0.05, "reel_share": 0.05, "per_session_counts": {}})
    return out


def _rows():
    rows = []
    for sid, date, source in [(2, "2026-09-25T20:00:00", "browser"), (1, "2026-09-20T09:00:00", "video")]:
        for i, (wave, dwell) in enumerate([(0, 12.0), (1, 0.0), (-1, 3.0)], start=1):
            rows.append({"reel_id": sid * 10 + i, "wave_id": wave, "x": 0.0, "y": 0.0,
                         "reel_index": i, "duration_viewed_sec": dwell, "thumbnail_path": None,
                         "session_id": sid, "session_date": date, "source": source,
                         "text": "caption " * 20})
    return rows


def test_band_height_modes():
    assert wv.band_height(16.0, "sqrt") == 4.0
    assert wv.band_height(0.0, "sqrt") == wv.MIN_BAND  # skips stay visible
    assert wv.band_height(None, "sqrt") == wv.MIN_BAND
    assert wv.band_height(16.0, "linear") == 16.0
    assert wv.band_height(80.0, "uniform") == 1.0
    # sqrt compresses the long tail: an 80s reel is ~9x a 1s reel, not 80x
    assert wv.band_height(80.0, "sqrt") / wv.band_height(1.0, "sqrt") == pytest.approx(math.sqrt(80))


def test_wave_colors_stable_top8_muted_rest_gray_noise():
    colors = wv.wave_color_map(_waves(11))
    assert colors[-1] == wv.UNCLUSTERED_COLOR
    top = [colors[i] for i in range(8)]
    assert top == wv.WAVE_PALETTE and len(set(top)) == 8
    assert all(colors[i] == wv.OTHER_WAVE_COLOR for i in (8, 9, 10))
    # color follows the wave, not the order it is listed in
    assert wv.wave_color_map(list(reversed(_waves(11)))) == colors


def test_strat_figure_one_band_per_reel_chronological_columns():
    fig = wv.build_strat_figure(_rows(), _waves(2))
    assert sum(len(t.x) for t in fig.data) == 6
    assert list(fig.layout.xaxis.categoryarray) == ["1", "2"]  # Sep 20 before Sep 25
    ticks = list(fig.layout.xaxis.ticktext)
    assert "phone" in ticks[0] and "browser" in ticks[1]
    assert fig.layout.yaxis.autorange == "reversed"  # reel 1 at top
    # bands stack without gaps or overlaps inside a column
    bands = sorted((b, b + h) for t in fig.data for x, b, h in zip(t.x, t.base, t.y) if x == "1")
    assert all(abs(bands[i][1] - bands[i + 1][0]) < 1e-9 for i in range(len(bands) - 1))
    # hover carries index, label, dwell, and a caption truncated to 80 chars
    custom = [c for t in fig.data for c in t.customdata]
    assert all(len(c[3]) <= 81 for c in custom)
    assert {c[1] for c in custom} >= {"auto 0", "unclustered"}


def test_strat_figure_source_filter_and_dimming():
    phone = wv.build_strat_figure(_rows(), _waves(2), source_filter="phone")
    assert {x for t in phone.data for x in t.x} == {"1"}
    dimmed = wv.build_strat_figure(_rows(), _waves(2), selected_wave=0)
    for t in dimmed.data:
        expected = 1.0 if t.name == "auto 0" else wv.DIMMED_OPACITY
        assert all(o == expected for o in t.marker.opacity)


def test_wave_table_linger_ratio_and_human_label():
    waves = _waves(1)
    waves[0].update(human_label="looksmaxxing", dwell_share=0.2, reel_share=0.08)
    rows = wv.wave_table_rows(waves)
    assert rows[0]["label"] == "looksmaxxing"
    assert rows[0]["linger ×"] == 2.5
    assert rows[-1]["wave"] == "—" and rows[-1]["label"] == "unclustered"


@pytest.fixture
def app_env(env):
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[2])
    return {"db": str(env["db_path"]), "root": root}


def _run_page(app_env):
    from streamlit.testing.v1 import AppTest
    script = f'''
import os, sys
os.environ["MIRROR_DB_PATH"] = {app_env["db"]!r}
sys.path.insert(0, {app_env["root"]!r})
from mirror.dashboard.waves_view import render_waves
render_waves("me")
'''
    at = AppTest.from_string(script, default_timeout=30)
    at.run()
    return at


def test_page_empty_state(app_env):
    at = _run_page(app_env)
    assert not at.exception
    assert any("mirror waves compute -p me" in c.value for c in at.code)
    assert any(wv.HEADER_LINE in m.value for m in at.markdown)


def test_page_renders_a_run(app_env, env):
    from mirror.db.models import (get_connection, add_participant, add_session, add_reel,
                                  add_wave_run, add_reel_waves, add_wave)
    with get_connection(env["db_path"]) as conn:
        add_participant(conn, "me")
        sid = add_session(conn, "me", "browser", "2026-09-27T20:00:00")
        ids = [add_reel(conn, sid, reel_index=i, duration_viewed_sec=2.0) for i in range(1, 4)]
        run = add_wave_run(conn, "me", {"min_cluster_size": 5, "text_weight": 0.5}, 3, 1, 1)
        add_reel_waves(conn, run, [(ids[0], 0, 0, 0), (ids[1], 0, 1, 1), (ids[2], -1, 2, 2)])
        add_wave(conn, run, 0, "meme · fyp", 2, 1, "2026-09-27T20:00:00", "2026-09-27T20:00:00",
                 {str(sid): 2}, 0.66, 0.66, ids[:2], [0.0] * 4)
        add_wave(conn, run, -1, "unclustered", 1, 1, "2026-09-27T20:00:00",
                 "2026-09-27T20:00:00", {str(sid): 1}, 0.34, 0.34, ids[2:], [0.0] * 4)
    at = _run_page(app_env)
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 1
    table = at.dataframe[0].value
    assert list(table["label"]) == ["meme · fyp", "unclustered"]
    # inspecting a wave works and does not raise
    at.selectbox(key="waves_selected_visual").set_value(0).run()
    assert not at.exception
    assert any('mirror waves rename' in c.value for c in at.code)
