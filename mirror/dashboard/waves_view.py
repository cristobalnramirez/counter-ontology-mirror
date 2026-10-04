"""
Waves page for the Mirror dashboard.

Sessions become stratigraphic columns: one column per session in chronological
order, one band per reel from the top of the scroll down, colored by wave.
Linger shows as band height. Recurring bands of color across columns are waves.

Two layers share the page: visual waves (what reels look like) and discourse
waves (what they say). When both have runs, a crosstab shows where they part:
one look carrying several messages, or one message travelling across looks.

Figure building is kept in pure functions (tested without Streamlit);
render_waves() is the Streamlit layer.
"""

import html
import math
import re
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
NO_WORDS_COLOR = "#262624"          # discourse layer: reels that say nothing in words
NO_WORDS_PATTERN = "#5c5a54"        # hatching keeps it apart from unclustered
NO_WORDS_ID = -2
# Sequential blue (dataviz reference ramp, steps 650 -> 100): light = more reels.
# Dark mode: the dark end sits next to the surface, so low counts recede.
CROSSTAB_SCALE = [[0.0, "#104281"], [0.5, "#3987e5"], [1.0, "#cde2fb"]]
LAYERS = {"Visual · what it looks like": "visual", "Discourse · what it says": "discourse"}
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
    ranked = sorted((w for w in waves if w["wave_id"] >= 0),
                    key=lambda w: (-w["reel_count"], w["wave_id"]))
    colors = {-1: UNCLUSTERED_COLOR, NO_WORDS_ID: NO_WORDS_COLOR}
    for i, w in enumerate(ranked):
        colors[w["wave_id"]] = WAVE_PALETTE[i] if i < len(WAVE_PALETTE) else OTHER_WAVE_COLOR
    return colors


def wave_label(w: dict) -> str:
    if w["wave_id"] == -1:
        return "unclustered"
    if w["wave_id"] == NO_WORDS_ID:
        return "no words"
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
    top_ids = [w for w, c in colors.items() if w >= 0 and c != OTHER_WAVE_COLOR]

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
        if wave_id == NO_WORDS_ID:
            return "nowords"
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
    legend_order = [f"w{w}" for w in top_ids] + ["other", "unclustered", "nowords"]
    for key in legend_order:
        if key not in groups:
            continue
        g = groups[key]
        pattern = None
        if key == "unclustered":
            name, color = "unclustered", UNCLUSTERED_COLOR
        elif key == "nowords":
            name, color = "no words", NO_WORDS_COLOR
            pattern = dict(shape="/", fgcolor=NO_WORDS_PATTERN, size=6, solidity=0.25)
        elif key == "other":
            name, color = "other waves", OTHER_WAVE_COLOR
        else:
            wid = int(key[1:])
            name, color = labels[wid], colors[wid]
        fig.add_trace(go.Bar(
            x=g["x"], y=g["y"], base=g["base"], name=name,
            marker=dict(color=color, opacity=g["opacity"],
                        line=dict(color=SURFACE, width=1),
                        **({"pattern": pattern} if pattern else {})),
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
        # reels outside the map (the "no words" row) have no coordinates
        pts = [r for r in reel_rows if r["wave_id"] == wid and r.get("x") is not None]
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
            "wave": {-1: "—", NO_WORDS_ID: "··"}.get(w["wave_id"], str(w["wave_id"])),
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


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~])")


def md_escape(text: str) -> str:
    """Text from other people's posts, made inert: HTML escaped (no tags, no remote
    images) and Markdown syntax escaped (no links or image embeds)."""
    return _MD_SPECIAL.sub(r"\\\1", html.escape(text or "", quote=False))


def snippet(text: str | None, limit: int = 220) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def wave_quotes(wave: dict, discourse_rows: dict[int, dict[str, str]], limit: int = 6) -> list[dict]:
    """What a discourse wave says: up to `limit` snippets from its representative
    reels (closest to the centroid first), one per reel, spoken words first."""
    out = []
    for rid in wave.get("representative_reel_ids") or []:
        rows = discourse_rows.get(rid) or {}
        for source in ("spoken", "caption", "onscreen"):
            if rows.get(source):
                out.append({"reel_id": rid, "source": source, "text": snippet(rows[source])})
                break
        if len(out) >= limit:
            break
    return out


def wave_comments(member_ids: list[int], comments_by_reel: dict[int, list[str]],
                  limit: int = 12) -> tuple[int, list[str]]:
    """What came back: (reels in the wave whose comments were read, sample of
    comments, round-robin across reels so one thread does not fill the list)."""
    threads = [comments_by_reel[r] for r in member_ids if comments_by_reel.get(r)]
    sample, seen, i = [], set(), 0
    while len(sample) < limit and any(i < len(t) for t in threads):
        for t in threads:
            if i < len(t) and len(sample) < limit:
                key = " ".join(t[i].lower().split())
                if key not in seen:  # the same reply under reposts shows once
                    seen.add(key)
                    sample.append(snippet(t[i], 160))
        i += 1
    return len(threads), sample


def wave_sounds(member_ids: list[int], audio_labels: dict[int, str], top: int = 5) -> list[tuple[str, int]]:
    """Most common named sounds among a wave's reels (browser audio labels and
    opt-in song IDs). "Original audio" names no song and is left out."""
    from collections import Counter
    counts = Counter(audio_labels[r] for r in member_ids
                     if audio_labels.get(r) and audio_labels[r] != "Original audio")
    return counts.most_common(top)


def crosstab(visual_rows: list[dict], visual_waves: list[dict],
             discourse_rows: list[dict], discourse_waves: list[dict]) -> dict:
    """Reel counts by (discourse wave, visual wave) over reels present in both runs.

    Rows are the top discourse waves (as colored in their own view) plus "other",
    "unclustered" and "no words"; columns the same for visual waves. Returns
    {"rows", "cols", "z", "shared"} with z[row][col] = reel count.
    """
    def axis(waves):
        colors = wave_color_map(waves)
        labels = {w["wave_id"]: wave_label(w) for w in waves}
        top = [wid for wid, c in colors.items() if wid >= 0 and c != OTHER_WAVE_COLOR]
        top.sort(key=lambda wid: -next(w["reel_count"] for w in waves if w["wave_id"] == wid))
        keys = [str(wid) for wid in top] + ["other", "unclustered", "no words"]
        # the wave id keeps names unique (two waves can share an auto label)
        names = [f"{wid} · {labels[wid]}" for wid in top] + ["other waves", "unclustered", "no words"]

        def key_of(wid):
            if wid == -1:
                return "unclustered"
            if wid == NO_WORDS_ID:
                return "no words"
            return str(wid) if wid in top else "other"
        return keys, names, key_of

    v_keys, v_names, v_key = axis(visual_waves)
    d_keys, d_names, d_key = axis(discourse_waves)
    visual_of = {r["reel_id"]: r["wave_id"] for r in visual_rows}
    z = [[0] * len(v_keys) for _ in d_keys]
    shared = 0
    for r in discourse_rows:
        if r["reel_id"] not in visual_of:
            continue
        shared += 1
        z[d_keys.index(d_key(r["wave_id"]))][v_keys.index(v_key(visual_of[r["reel_id"]]))] += 1
    # drop empty rows/columns (e.g. no "other" waves, or no wordless reels)
    keep_r = [i for i, row in enumerate(z) if any(row)]
    keep_c = [j for j in range(len(v_keys)) if any(z[i][j] for i in range(len(z)))]
    return {"rows": [d_names[i] for i in keep_r], "cols": [v_names[j] for j in keep_c],
            "z": [[z[i][j] for j in keep_c] for i in keep_r], "shared": shared}


def build_crosstab_figure(ct: dict) -> go.Figure:
    """Heatmap: discourse waves down, visual waves across; empty cells blank."""
    z = [[v if v else None for v in row] for row in ct["z"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=ct["cols"], y=ct["rows"], colorscale=CROSSTAB_SCALE,
        xgap=2, ygap=2, hoverongaps=False,
        colorbar=dict(title=dict(text="reels", font=dict(color=TEXT_MUTED)),
                      tickfont=dict(color=TEXT_MUTED), outlinewidth=0),
        hovertemplate="says: %{y}<br>looks: %{x}<br>%{z} reels<extra></extra>",
    ))
    # Counts in the cells, in ink that reads on that cell: dark ink on the light end
    # of the ramp, light ink on the dark end.
    peak = max([v for row in ct["z"] for v in row] or [1])
    for i, row in enumerate(ct["z"]):
        for j, v in enumerate(row):
            if v:
                fig.add_annotation(x=ct["cols"][j], y=ct["rows"][i], text=str(v),
                                   showarrow=False,
                                   font=dict(size=11, color="#0a0a0a" if v / peak > 0.55
                                             else TEXT_PRIMARY))
    fig.update_layout(
        plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        height=max(260, 46 * len(ct["rows"]) + 140),
        font=dict(color=TEXT_PRIMARY, family="JetBrains Mono, monospace", size=11),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(side="top", tickfont=dict(color=TEXT_MUTED, size=10), showgrid=False,
                   title=dict(text="visual wave (what it looks like)",
                              font=dict(color=TEXT_MUTED))),
        yaxis=dict(autorange="reversed", tickfont=dict(color=TEXT_MUTED, size=10),
                   showgrid=False,
                   title=dict(text="discourse wave (what it says)", font=dict(color=TEXT_MUTED))),
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit layer
# ---------------------------------------------------------------------------

def render_waves(participant_id: str):
    import streamlit as st
    from mirror.db.models import (
        get_connection, get_participant_wave_runs, get_wave_run, get_run_waves,
        get_run_reel_waves,
    )

    st.markdown(f"# Waves: `{participant_id}`")
    st.markdown(f'<span class="data-label">{HEADER_LINE}</span>', unsafe_allow_html=True)

    with get_connection() as conn:
        all_runs = get_participant_wave_runs(conn, participant_id)

    if not all_runs:
        st.info("No wave run yet. Three commands get you here:")
        st.code(
            f"mirror ingest browser mirror_<id>.zip -p {participant_id}   # laptop (MirrorGlass)\n"
            f"mirror watch -p {participant_id}                            # phone recordings via iCloud\n"
            f"mirror waves compute -p {participant_id}",
            language="bash",
        )
        return

    layer_label = st.radio("Layer", list(LAYERS), horizontal=True, key="waves_layer")
    layer = LAYERS[layer_label]
    runs = [r for r in all_runs if r["layer"] == layer]
    if not runs:
        st.info(f"No {layer} wave run yet.")
        st.code(f"mirror waves compute -p {participant_id} --layer {layer}", language="bash")
        return

    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        run_choice = st.selectbox(
            "Run", [r["id"] for r in runs], index=0, key=f"waves_run_{layer}",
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
        reel_rows = get_run_reel_waves(conn, run_choice, text_layer=layer)

    missing = [r for r in reel_rows if not r.get("thumbnail_path")]
    params = run["params"]
    if layer == "visual":
        detail = f'text weight {params.get("text_weight")}'
    else:
        no_words = next((w for w in waves if w["wave_id"] == NO_WORDS_ID), None)
        detail = (f'{params.get("no_words", 0)} reels with no words'
                  + (f' ({100 * no_words["dwell_share"]:.0f}% of dwell)' if no_words else ""))
    st.markdown(
        f'<span class="data-label">run {run["id"]} · {run["n_reels"]} reels · '
        f'{run["n_waves"]} waves · {run["noise_count"]} unclustered · '
        f'min cluster {params.get("min_cluster_size")} · {detail}</span>',
        unsafe_allow_html=True,
    )

    wave_options = [None] + [w["wave_id"] for w in waves]
    sel_key = f"waves_selected_{layer}"
    if st.session_state.get(sel_key) not in wave_options:
        st.session_state.pop(sel_key, None)  # stale after switching runs
    selected = st.session_state.get(sel_key)

    fig = build_strat_figure(reel_rows, waves, height_mode=HEIGHT_MODES[height_label],
                             source_filter=source_filter, selected_wave=selected)
    if not filter_by_source(reel_rows, source_filter):
        st.info(f"No {source_filter} sessions in this run.")
    else:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("### Waves")
    st.dataframe(wave_table_rows(waves), use_container_width=True, hide_index=True)
    st.caption("linger × = dwell share ÷ reel share. Above 1, the thumb pauses on this wave."
               + (" Shares here are of every reel, with words or without." if layer == "discourse" else ""))

    labels = {w["wave_id"]: wave_label(w) for w in waves}
    chosen = st.selectbox(
        "Inspect a wave (dims the others in the columns above)", wave_options,
        format_func=lambda wid: "none" if wid is None else
        (f"{ {-1: '—', NO_WORDS_ID: '··'}.get(wid, wid) } · {labels[wid]}"),
        key=sel_key,
    )
    if chosen is not None:
        wave = next(w for w in waves if w["wave_id"] == chosen)
        color = wave_color_map(waves).get(chosen, OTHER_WAVE_COLOR)
        members = [r["reel_id"] for r in reel_rows if r["wave_id"] == chosen]
        left, right = st.columns([3, 2])
        with left:
            if layer == "discourse":
                _render_discourse_detail(st, wave, members)
            _render_thumbnails(st, wave, reel_rows)
        with right:
            st.markdown("**Reels per session** (chronological)")
            st.plotly_chart(build_momentum_figure(wave, reel_rows, color),
                            use_container_width=True, config={"displayModeBar": False})
            if chosen >= 0:
                st.code(f'mirror waves rename {run["id"]} {chosen} "your name for it"',
                        language="bash")

    with st.expander("Map (2-D UMAP, for orientation only)", expanded=False):
        st.plotly_chart(build_map_figure(reel_rows, waves), use_container_width=True,
                        config={"displayModeBar": False})

    _render_crosstab(st, participant_id, all_runs)

    if missing and layer == "visual":
        st.caption(f"{len(missing)} reels in this run have no thumbnail on disk.")


def _render_thumbnails(st, wave: dict, reel_rows: list[dict]):
    by_id = {r["reel_id"]: r for r in reel_rows}
    thumbs = []
    for rid in wave.get("representative_reel_ids") or []:
        r = by_id.get(rid)
        if r and r.get("thumbnail_path") and Path(r["thumbnail_path"]).exists():
            thumbs.append(r)
    st.markdown(f"**Representative reels** · {wave['reel_count']} total")
    if not thumbs:
        st.caption("No thumbnails on disk for these reels.")
        return
    cols = st.columns(6)
    for i, r in enumerate(thumbs):
        with cols[i % 6]:
            st.image(r["thumbnail_path"],  # no width arg: works on streamlit>=1.28
                     caption=f"{source_label(r['source'])} · "
                             f"{(r.get('duration_viewed_sec') or 0):.1f}s")


def _render_discourse_detail(st, wave: dict, member_ids: list[int]):
    """What the wave says, what came back in the comments, and its sounds."""
    from mirror.db.models import get_connection
    import json

    if not member_ids:
        return
    marks = ",".join("?" * len(member_ids))
    with get_connection() as conn:
        drows: dict[int, dict[str, str]] = {}
        for r in conn.execute(
                f"SELECT reel_id, text_source, text FROM reel_discourse WHERE reel_id IN ({marks})",
                member_ids):
            drows.setdefault(r["reel_id"], {})[r["text_source"]] = r["text"]
        from mirror.db.models import get_reel_comments
        from mirror.enrich.comments import all_comments
        comments = {rid: all_comments(get_reel_comments(conn, rid)) for rid in member_ids}
        sounds = {}
        for r in conn.execute(
                f"SELECT reel_id, audio_label FROM reel_dom WHERE reel_id IN ({marks})", member_ids):
            if r["audio_label"]:
                sounds[r["reel_id"]] = r["audio_label"]
        for r in conn.execute(
                f"SELECT reel_id, shazam_track FROM reel_audio WHERE shazam_track IS NOT NULL "
                f"AND reel_id IN ({marks})", member_ids):
            try:
                t = json.loads(r["shazam_track"])
                sounds.setdefault(r["reel_id"], f"{t.get('title')} · {t.get('artist')}")
            except (TypeError, ValueError, AttributeError):
                pass

    if wave["wave_id"] != NO_WORDS_ID:
        st.markdown("**What it says** · closest to the center of the wave")
        quotes = wave_quotes(wave, drows)
        if quotes:
            for q in quotes:
                # other people's text: never rendered as HTML or Markdown
                st.markdown(f"> {md_escape(q['text'])}  \n"
                            f"<span class='data-label'>{q['source']}</span>",
                            unsafe_allow_html=True)
        else:
            st.caption("No text stored for the representative reels.")

    n_threads, sample = wave_comments(member_ids, comments)
    st.markdown(f"**What came back** · comments read on {n_threads} of {len(member_ids)} reels")
    if sample:
        st.markdown("\n".join(f"- {md_escape(c)}" for c in sample))
    else:
        st.caption("No comments read for this wave. Open the comments while recording "
                   "and they are read automatically, as text only.")

    top_sounds = wave_sounds(member_ids, sounds)
    if top_sounds:
        st.markdown("**Sounds** · " + " · ".join(f"{md_escape(name)} ({n})" for name, n in top_sounds))


def _render_crosstab(st, participant_id: str, all_runs: list[dict]):
    from mirror.db.models import get_connection, get_run_waves, get_run_reel_waves

    latest = {}
    for r in all_runs:  # newest first
        latest.setdefault(r["layer"], r)
    if not {"visual", "discourse"} <= set(latest):
        return
    with get_connection() as conn:
        v_waves = get_run_waves(conn, latest["visual"]["id"])
        v_rows = get_run_reel_waves(conn, latest["visual"]["id"])
        d_waves = get_run_waves(conn, latest["discourse"]["id"])
        d_rows = get_run_reel_waves(conn, latest["discourse"]["id"], text_layer="discourse")
    ct = crosstab(v_rows, v_waves, d_rows, d_waves)
    st.markdown("### Look × message")
    if not ct["shared"]:
        st.caption("No reel is in both latest runs yet.")
        return
    st.caption(
        f"Latest visual run {latest['visual']['id']} against latest discourse run "
        f"{latest['discourse']['id']}, over the {ct['shared']} reels in both. A column spread "
        f"over many rows is one look carrying several messages; a row spread over many "
        f"columns is one message travelling across looks.")
    st.plotly_chart(build_crosstab_figure(ct), use_container_width=True,
                    config={"displayModeBar": False})
    with st.expander("As a table", expanded=False):
        st.dataframe([{"says ↓ / looks →": name, **dict(zip(ct["cols"], row))}
                      for name, row in zip(ct["rows"], ct["z"])],
                     use_container_width=True, hide_index=True)
