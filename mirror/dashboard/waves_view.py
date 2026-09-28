"""
Waves page for the Mirror dashboard.

Sessions become stratigraphic columns: one column per session in chronological
order, one band per reel from the top of the scroll down, colored by visual wave.
Linger shows as band height. Recurring bands of color across columns are waves.

Figure building is kept in pure functions (tested without Streamlit);
render_waves() is the Streamlit layer.
"""

import math
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go

HEADER_LINE = "One algorithm's slice for one person. Not a sample of culture."

SURFACE = "#0a0a0a"
TEXT_PRIMARY = "#e0e0e0"
TEXT_MUTED = "#888888"
GRID = "#1f1f1f"

# Validated categorical order (dataviz reference palette, dark steps), checked against
# this dashboard's #0a0a0a surface: lightness band, chroma, adjacent CVD >= 8.4,
# normal-vision >= 19.3, contrast >= 3:1. Past eight hues color stops being
# distinguishable, so waves 9+ share a muted tone and identity comes from hover,
# the legend, and the wave table.
WAVE_PALETTE = ["#3987e5", "#d95926", "#199e70", "#c98500",
                "#d55181", "#008300", "#9085e9", "#e66767"]
OTHER_WAVE_COLOR = "#77756f"
UNCLUSTERED_COLOR = "#3d3d3a"
DIMMED_OPACITY = 0.18

SOURCE_LABELS = {"video": "phone", "browser": "browser"}
HEIGHT_MODES = {
    "Dwell (square root)": "sqrt",
    "Dwell (linear)": "linear",
    "Uniform": "uniform",
}
MIN_BAND = 0.35  # floor so skipped reels stay visible (in sqrt-seconds or seconds)


def source_label(source: str) -> str:
    return SOURCE_LABELS.get(source, source)


def band_height(dwell_sec: float | None, mode: str) -> float:
    """Height of one reel's band.

    sqrt (default): sqrt(dwell) with a floor. Dwell runs from ~0s to 80s+ against a
    ~3s mean, so linear height lets one reel swallow a column; sqrt keeps linger
    visible without flattening everything else.
    """
    if mode == "uniform":
        return 1.0
    d = max(0.0, float(dwell_sec or 0.0))
    if mode == "linear":
        return max(d, MIN_BAND)
    return max(math.sqrt(d), MIN_BAND)


def wave_color_map(waves: list[dict]) -> dict[int, str]:
    """wave_id -> color. Top 8 waves by reel_count get distinct hues (stable across
    columns because it depends only on the run), the rest are muted, unclustered gray."""
    ranked = sorted((w for w in waves if w["wave_id"] != -1),
                    key=lambda w: (-w["reel_count"], w["wave_id"]))
    colors = {-1: UNCLUSTERED_COLOR}
    for i, w in enumerate(ranked):
        colors[w["wave_id"]] = WAVE_PALETTE[i] if i < len(WAVE_PALETTE) else OTHER_WAVE_COLOR
    return colors


def wave_label(w: dict) -> str:
    if w["wave_id"] == -1:
        return "unclustered"
    return w.get("human_label") or w.get("auto_label") or f"wave {w['wave_id']}"


def session_tick(session_date: str, source: str) -> str:
    try:
        dt = datetime.fromisoformat(session_date)
        stamp = dt.strftime("%b %d<br>%H:%M")
    except (TypeError, ValueError):
        stamp = (session_date or "")[:16]
    return f"{stamp}<br>{source_label(source)}"


def filter_by_source(rows: list[dict], source_filter: str) -> list[dict]:
    if source_filter in (None, "all"):
        return rows
    return [r for r in rows if source_label(r["source"]) == source_filter]


def build_strat_figure(reel_rows: list[dict], waves: list[dict], height_mode: str = "sqrt",
                       source_filter: str = "all", selected_wave: int | None = None) -> go.Figure:
    """Stratigraphic columns: x = sessions (chronological), y = scroll position with
    reel 1 at the top, one band per reel colored by wave."""
    rows = filter_by_source(reel_rows, source_filter)
    colors = wave_color_map(waves)
    labels = {w["wave_id"]: wave_label(w) for w in waves}
    top_ids = [w for w, c in colors.items() if w != -1 and c != OTHER_WAVE_COLOR]

    # Chronological columns; x category is the session id so ticks can repeat safely
    sessions: dict[int, dict] = {}
    for r in rows:
        sessions.setdefault(r["session_id"], {"date": r["session_date"], "source": r["source"]})
    order = sorted(sessions, key=lambda sid: (sessions[sid]["date"] or "", sid))
    x_of = {sid: str(sid) for sid in order}

    # One trace per legend entry: each top wave, all other waves, unclustered
    groups: dict[str, dict] = {}

    def group_key(wave_id):
        if wave_id == -1:
            return "unclustered"
        if wave_id in top_ids:
            return f"w{wave_id}"
        return "other"

    offsets = {sid: 0.0 for sid in order}
    for r in sorted(rows, key=lambda r: (order.index(r["session_id"]), r["reel_index"])):
        h = band_height(r.get("duration_viewed_sec"), height_mode)
        key = group_key(r["wave_id"])
        g = groups.setdefault(key, {"x": [], "y": [], "base": [], "custom": [], "opacity": []})
        g["x"].append(x_of[r["session_id"]])
        g["y"].append(h)
        g["base"].append(offsets[r["session_id"]])
        text = (r.get("text") or "").replace("\n", " ")
        g["custom"].append([
            r["reel_index"],
            labels.get(r["wave_id"], f"wave {r['wave_id']}"),
            f"{(r.get('duration_viewed_sec') or 0):.1f}",
            (text[:80] + ("…" if len(text) > 80 else "")) or "—",
        ])
        dim = selected_wave is not None and r["wave_id"] != selected_wave
        g["opacity"].append(DIMMED_OPACITY if dim else 1.0)
        offsets[r["session_id"]] += h

    fig = go.Figure()
    legend_order = [f"w{w}" for w in top_ids] + ["other", "unclustered"]
    for key in legend_order:
        if key not in groups:
            continue
        g = groups[key]
        if key == "unclustered":
            name, color = "unclustered", UNCLUSTERED_COLOR
        elif key == "other":
            name, color = "other waves", OTHER_WAVE_COLOR
        else:
            wid = int(key[1:])
            name, color = labels[wid], colors[wid]
        fig.add_trace(go.Bar(
            x=g["x"], y=g["y"], base=g["base"], name=name,
            marker=dict(color=color, opacity=g["opacity"],
                        line=dict(color=SURFACE, width=1)),
            customdata=g["custom"],
            hovertemplate=("reel %{customdata[0]}<br>%{customdata[1]}<br>"
                           "dwell %{customdata[2]}s<br>%{customdata[3]}<extra></extra>"),
        ))

    y_title = {"sqrt": "scroll position (band height ∝ √dwell)",
               "linear": "scroll position (band height ∝ dwell)",
               "uniform": "scroll position (one band per reel)"}[height_mode]
    fig.update_layout(
        barmode="overlay",
        bargap=0.35,
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        font=dict(color=TEXT_PRIMARY, family="JetBrains Mono, monospace", size=11),
        height=620,
        margin=dict(l=60, r=20, t=10, b=90),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0,
                    font=dict(color=TEXT_PRIMARY, size=11)),
        hoverlabel=dict(bgcolor="#151515", font=dict(color=TEXT_PRIMARY)),
        xaxis=dict(
            type="category", categoryorder="array", categoryarray=[x_of[s] for s in order],
            tickmode="array", tickvals=[x_of[s] for s in order],
            ticktext=[session_tick(sessions[s]["date"], sessions[s]["source"]) for s in order],
            tickfont=dict(color=TEXT_MUTED, size=10), showgrid=False,
        ),
        yaxis=dict(autorange="reversed", title=dict(text=y_title, font=dict(color=TEXT_MUTED)),
                   showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def build_map_figure(reel_rows: list[dict], waves: list[dict]) -> go.Figure:
    """2-D UMAP scatter colored by wave (secondary view)."""
    colors = wave_color_map(waves)
    labels = {w["wave_id"]: wave_label(w) for w in waves}
    fig = go.Figure()
    ranked = [w["wave_id"] for w in sorted(waves, key=lambda w: (w["wave_id"] == -1, -w["reel_count"]))]
    for wid in ranked:
        pts = [r for r in reel_rows if r["wave_id"] == wid]
        if not pts:
            continue
        fig.add_trace(go.Scatter(
            x=[p["x"] for p in pts], y=[p["y"] for p in pts], mode="markers",
            name=labels.get(wid, str(wid)),
            marker=dict(size=8, color=colors.get(wid, OTHER_WAVE_COLOR),
                        line=dict(color=SURFACE, width=1)),
            customdata=[[p["reel_index"], source_label(p["source"]),
                         (p.get("session_date") or "")[:16]] for p in pts],
            hovertemplate=(f"{labels.get(wid, wid)}<br>reel %{{customdata[0]}} · "
                           "%{customdata[1]} · %{customdata[2]}<extra></extra>"),
            showlegend=colors.get(wid) != OTHER_WAVE_COLOR,
        ))
    fig.update_layout(
        plot_bgcolor=SURFACE, paper_bgcolor=SURFACE, height=480,
        font=dict(color=TEXT_PRIMARY, family="JetBrains Mono, monospace", size=11),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        legend=dict(font=dict(color=TEXT_PRIMARY)),
    )
    return fig


def build_momentum_figure(wave: dict, reel_rows: list[dict], color: str) -> go.Figure:
    """Per-session count series for one wave, sessions in chronological order."""
    info = {}
    for r in reel_rows:
        info.setdefault(str(r["session_id"]), r)
    series = wave.get("per_session_counts") or {}
    sids = list(series.keys())
    ticks = [session_tick(info[s]["session_date"], info[s]["source"]) if s in info else s for s in sids]
    fig = go.Figure(go.Bar(
        x=sids, y=[series[s] for s in sids], marker=dict(color=color),
        hovertemplate="%{y} reels<extra></extra>",
    ))
    fig.update_layout(
        plot_bgcolor=SURFACE, paper_bgcolor=SURFACE, height=220,
        font=dict(color=TEXT_PRIMARY, family="JetBrains Mono, monospace", size=10),
        margin=dict(l=30, r=10, t=10, b=60), bargap=0.4,
        xaxis=dict(type="category", tickvals=sids, ticktext=ticks,
                   tickfont=dict(color=TEXT_MUTED, size=9)),
        yaxis=dict(gridcolor=GRID, tickfont=dict(color=TEXT_MUTED), rangemode="tozero"),
    )
    return fig


def wave_table_rows(waves: list[dict]) -> list[dict]:
    out = []
    for w in waves:
        reel_share = w["reel_share"] or 0.0
        out.append({
            "wave": "—" if w["wave_id"] == -1 else str(w["wave_id"]),
            "label": wave_label(w),
            "reels": w["reel_count"],
            "sessions": w["session_count"],
            "first seen": (w["first_seen"] or "")[:16],
            "last seen": (w["last_seen"] or "")[:16],
            "dwell share": round(100 * (w["dwell_share"] or 0.0), 1),
            "reel share": round(100 * reel_share, 1),
            "linger ×": round((w["dwell_share"] or 0.0) / reel_share, 2) if reel_share else None,
        })
    return out


# ---------------------------------------------------------------------------
# Streamlit layer
# ---------------------------------------------------------------------------

def render_waves(participant_id: str):
    import streamlit as st
    from mirror.db.models import (
        get_connection, get_latest_wave_run, get_participant_wave_runs, get_wave_run,
        get_run_waves, get_run_reel_waves,
    )

    st.markdown(f"# Waves: `{participant_id}`")
    st.markdown(f'<span class="data-label">{HEADER_LINE}</span>', unsafe_allow_html=True)

    with get_connection() as conn:
        runs = get_participant_wave_runs(conn, participant_id)

    if not runs:
        st.info("No wave run yet. Three commands get you here:")
        st.code(
            f"mirror ingest browser mirror_<id>.zip -p {participant_id}   # laptop (MirrorGlass)\n"
            f"mirror watch -p {participant_id}                            # phone recordings via iCloud\n"
            f"mirror waves compute -p {participant_id}",
            language="bash",
        )
        return

    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        run_choice = st.selectbox(
            "Run", [r["id"] for r in runs], index=0,
            format_func=lambda rid: next(
                f"run {r['id']} · {r['created_at'][:16]} UTC · {r['n_waves']} waves"
                for r in runs if r["id"] == rid),
        )
    with c2:
        source_filter = st.radio("Source", ["all", "phone", "browser"], horizontal=True)
    with c3:
        height_label = st.radio("Band height", list(HEIGHT_MODES), horizontal=True)

    with get_connection() as conn:
        run = get_wave_run(conn, run_choice)
        waves = get_run_waves(conn, run_choice)
        reel_rows = get_run_reel_waves(conn, run_choice)

    missing = [r for r in reel_rows if not r.get("thumbnail_path")]
    st.markdown(
        f'<span class="data-label">run {run["id"]} · {run["n_reels"]} reels · '
        f'{run["n_waves"]} waves · {run["noise_count"]} unclustered · '
        f'min cluster {run["params"].get("min_cluster_size")} · '
        f'text weight {run["params"].get("text_weight")}</span>',
        unsafe_allow_html=True,
    )

    wave_options = [None] + [w["wave_id"] for w in waves]
    if st.session_state.get("waves_selected") not in wave_options:
        st.session_state.pop("waves_selected", None)  # stale after switching runs
    selected = st.session_state.get("waves_selected")

    fig = build_strat_figure(reel_rows, waves, height_mode=HEIGHT_MODES[height_label],
                             source_filter=source_filter, selected_wave=selected)
    if not filter_by_source(reel_rows, source_filter):
        st.info(f"No {source_filter} sessions in this run.")
    else:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("### Waves")
    st.dataframe(wave_table_rows(waves), use_container_width=True, hide_index=True)
    st.caption("linger × = dwell share ÷ reel share. Above 1, the thumb pauses on this wave.")

    labels = {w["wave_id"]: wave_label(w) for w in waves}
    chosen = st.selectbox(
        "Inspect a wave (dims the others in the columns above)", wave_options,
        format_func=lambda wid: "none" if wid is None else
        (f"{'—' if wid == -1 else wid} · {labels[wid]}"),
        key="waves_selected",
    )
    if chosen is not None:
        wave = next(w for w in waves if w["wave_id"] == chosen)
        color = wave_color_map(waves).get(chosen, OTHER_WAVE_COLOR)
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"**Representative reels** · {wave['reel_count']} total")
            thumbs = []
            by_id = {r["reel_id"]: r for r in reel_rows}
            for rid in wave.get("representative_reel_ids") or []:
                r = by_id.get(rid)
                if r and r.get("thumbnail_path") and Path(r["thumbnail_path"]).exists():
                    thumbs.append(r)
            if thumbs:
                cols = st.columns(6)
                for i, r in enumerate(thumbs):
                    with cols[i % 6]:
                        st.image(r["thumbnail_path"],  # no width arg: works on streamlit>=1.28
                                 caption=f"{source_label(r['source'])} · "
                                         f"{(r.get('duration_viewed_sec') or 0):.1f}s")
            else:
                st.caption("No thumbnails on disk for these reels.")
        with right:
            st.markdown("**Reels per session** (chronological)")
            st.plotly_chart(build_momentum_figure(wave, reel_rows, color),
                            use_container_width=True, config={"displayModeBar": False})
            if chosen != -1:
                st.code(f'mirror waves rename {run["id"]} {chosen} "your name for it"',
                        language="bash")

    with st.expander("Map (2-D UMAP, for orientation only)", expanded=False):
        st.plotly_chart(build_map_figure(reel_rows, waves), use_container_width=True,
                        config={"displayModeBar": False})

    if missing:
        st.caption(f"{len(missing)} reels in this run have no thumbnail on disk.")
