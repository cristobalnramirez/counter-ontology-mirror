"""
The Mirror — Counter-Ontology Dashboard

Dark mode. Monospace data. Clean sans-serif prose.
Somewhere between a Tails boot screen and a Bloomberg terminal.
Not playful. Not corporate. Serious tool for seeing what you're not supposed to see.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from mirror.db.models import (
    get_connection, get_latest_profile, get_all_sessions,
    get_session_reels, get_participants, get_audit_summary,
    get_session_transcripts, get_reel_transcript,
    get_session_ocr, get_reel_ocr,
    get_session_audio, get_reel_audio,
    get_session_engagement, get_reel_engagement,
    get_session_ads, get_reel_ad,
    get_session_aesthetics, get_reel_aesthetic,
    get_session_audio_moods, get_reel_audio_mood,
)
from mirror.analyze.coherence import compute_coherence
from mirror.analyze.compare import _build_comparison, _dim_pcts, _cosine

# --- Page config ---
st.set_page_config(
    page_title="Mirror — Counter-Ontology",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Dark mode CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@300;400;500&display=swap');

    .stApp {
        background-color: #0a0a0a;
        color: #e0e0e0;
    }

    h1, h2, h3 {
        font-family: 'Inter', sans-serif !important;
        color: #ffffff !important;
    }

    .stMetric label {
        font-family: 'JetBrains Mono', monospace !important;
        color: #888 !important;
        font-size: 0.8rem !important;
    }

    .stMetric [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
    }

    code, .stCode {
        font-family: 'JetBrains Mono', monospace !important;
    }

    .shadow-item {
        background: #1a1a1a;
        border-left: 3px solid #ff4444;
        padding: 12px 16px;
        margin: 8px 0;
        font-family: 'Inter', sans-serif;
        color: #ccc;
        font-size: 0.9rem;
    }

    .coherence-high { color: #ff4444; }
    .coherence-mid { color: #ffaa00; }
    .coherence-low { color: #00ff88; }

    .data-label {
        font-family: 'JetBrains Mono', monospace;
        color: #666;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    [data-testid="stSidebar"] {
        background-color: #111111;
    }
</style>
""", unsafe_allow_html=True)

# --- Plotly defaults ---
PLOT_LAYOUT = dict(
    plot_bgcolor="#0a0a0a",
    paper_bgcolor="#0a0a0a",
    font=dict(color="#e0e0e0", family="JetBrains Mono"),
)

COLOR_1 = "#00ff88"
COLOR_2 = "#3388ff"
COLOR_ACCENT = "#ff4444"


def get_participant_id():
    """Get participant ID from CLI args."""
    if "--participant" in sys.argv:
        idx = sys.argv.index("--participant")
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return "default"


@st.cache_data(ttl=30)
def load_all_profiles():
    """Load all participant profiles from DB. Cached to avoid re-querying on every interaction."""
    with get_connection() as conn:
        participants = get_participants(conn)
        profiles = {}
        for p in participants:
            row = get_latest_profile(conn, p["id"])
            if row:
                profiles[p["id"]] = row
    return profiles


def main():
    with get_connection() as conn:
        participants = get_participants(conn)
    participant_ids = [p["id"] for p in participants] if participants else []

    # Sidebar
    with st.sidebar:
        st.markdown("### ◉ MIRROR")
        st.markdown('<span class="data-label">counter-ontology tool</span>', unsafe_allow_html=True)
        st.markdown("---")

        page = st.radio(
            "View",
            ["Profile", "Waves", "Cohort", "Compare", "Sessions", "Audit"],
            label_visibility="collapsed",
        )

        # Participant selector — only for single-user views
        participant_id = None
        if page in ("Profile", "Waves", "Sessions") and participant_ids:
            default_idx = 0
            cli_participant = get_participant_id()
            if cli_participant in participant_ids:
                default_idx = participant_ids.index(cli_participant)
            participant_id = st.selectbox("Participant", participant_ids, index=default_idx)

        st.markdown("---")
        st.markdown(
            '<span class="data-label">All data local. No network. No telemetry.</span>',
            unsafe_allow_html=True,
        )

    # Route
    if page == "Profile":
        render_profile(participant_id or "default")
    elif page == "Waves":
        from mirror.dashboard.waves_view import render_waves
        render_waves(participant_id or "default")
    elif page == "Cohort":
        render_cohort(participant_ids)
    elif page == "Compare":
        render_compare_page(participant_ids)
    elif page == "Sessions":
        render_sessions(participant_id or "default")
    elif page == "Audit":
        render_audit()


# =============================================================================
# PROFILE VIEW
# =============================================================================

def render_profile(participant_id: str):
    """Render the algorithmic profile view."""
    with get_connection() as conn:
        profile_row = get_latest_profile(conn, participant_id)

    if not profile_row:
        st.markdown("# No Profile Yet")
        st.code(f"mirror ingest video recording.mp4 -p {participant_id}\nmirror analyze profile -p {participant_id}", language="bash")
        return

    profile = profile_row["profile_data"]

    st.markdown(f"# Algorithmic Profile: `{participant_id}`")
    st.markdown(
        f'<span class="data-label">Generated {profile_row.get("generated_at", "unknown")} · '
        f'{profile.get("sessions_analyzed", 0)} sessions · '
        f'{profile.get("reels_analyzed", 0)} reels analyzed</span>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    coherence = profile_row.get("coherence_score") or _estimate_coherence(profile)
    with col1:
        st.metric("Coherence", f"{coherence:.0f}%")
    with col2:
        st.metric("Sessions", profile.get("sessions_analyzed", 0))
    with col3:
        st.metric("Reels", profile.get("reels_analyzed", 0))
    with col4:
        st.metric("Imports", profile.get("imports_analyzed", 0))

    # Tabbed navigation within profile
    tab_overview, tab_audio, tab_visual, tab_ads, tab_status = st.tabs([
        "Overview", "Audio", "Visual", "Ads", "Enrichment Status",
    ])

    with tab_overview:
        _render_profile_overview(profile)

    with tab_audio:
        _render_profile_audio(profile)

    with tab_visual:
        _render_profile_visual(profile)

    with tab_ads:
        _render_profile_ads(profile)

    with tab_status:
        _render_enrichment_status(participant_id)


def _render_profile_overview(profile):
    """Overview tab: content categories, transcripts, engagement, shadow profile."""
    # Primary categories
    categories = profile.get("primary_categories", [])
    if categories:
        st.markdown("## What It Thinks You Like")
        labels = [c["label"] for c in categories[:10]]
        weights = [c["weight"] for c in categories[:10]]

        fig = go.Figure(go.Bar(
            x=weights, y=labels, orientation="h",
            marker_color=COLOR_1, marker_line_color="#00aa55", marker_line_width=1,
        ))
        fig.update_layout(
            **PLOT_LAYOUT,
            xaxis=dict(title="Weight", gridcolor="#222", showgrid=True),
            yaxis=dict(autorange="reversed", gridcolor="#222"),
            margin=dict(l=10, r=10, t=10, b=40),
            height=max(300, len(labels) * 35),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Transcript topics
    transcript_analysis = profile.get("transcript_analysis")
    if transcript_analysis:
        st.markdown("## Transcript Topics")
        st.markdown(
            '<span class="data-label">What the audio in your feed is actually saying</span>',
            unsafe_allow_html=True,
        )

        # Metrics row
        ws = transcript_analysis.get("word_count_stats", {})
        atb = transcript_analysis.get("audio_type_breakdown", {})
        tc1, tc2, tc3, tc4 = st.columns(4)
        with tc1:
            st.metric("Total Words", f"{ws.get('total_words', 0):,}")
        with tc2:
            st.metric("Reels Transcribed", transcript_analysis.get("total_reels_transcribed", 0))
        with tc3:
            st.metric("Speech Reels", ws.get("reels_with_speech", 0))
        with tc4:
            lang_dist = transcript_analysis.get("language_distribution", {})
            top_lang = list(lang_dist.keys())[0] if lang_dist else "-"
            st.metric("Top Language", top_lang)

        tcol1, tcol2 = st.columns(2)

        # Audio type donut chart
        with tcol1:
            if atb:
                fig = go.Figure(go.Pie(
                    labels=list(atb.keys()),
                    values=list(atb.values()),
                    hole=0.4,
                    marker=dict(colors=[COLOR_1, COLOR_2, "#666", COLOR_ACCENT]),
                    textinfo="label+percent",
                    textfont=dict(color="#e0e0e0"),
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Audio Type",
                    title_font=dict(color="#888", size=12),
                    showlegend=False,
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=280,
                )
                st.plotly_chart(fig, use_container_width=True)

        # Top TF-IDF terms bar chart
        with tcol2:
            top_terms = transcript_analysis.get("top_terms", [])
            if top_terms:
                terms = [t["term"] for t in top_terms[:15]]
                scores = [t["score"] for t in top_terms[:15]]
                fig = go.Figure(go.Bar(
                    x=scores, y=terms, orientation="h",
                    marker_color=COLOR_2, marker_line_color="#2266cc", marker_line_width=1,
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Top Spoken Terms (TF-IDF)",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(gridcolor="#222", showgrid=True),
                    yaxis=dict(autorange="reversed", gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(280, len(terms) * 22),
                )
                st.plotly_chart(fig, use_container_width=True)

        # Language distribution
        if lang_dist and len(lang_dist) > 1:
            st.markdown(
                "**Languages:** " +
                ", ".join(f"{lang} ({count})" for lang, count in lang_dist.items())
            )

    st.markdown("---")

    # Engagement Metrics (OCR-extracted)
    engagement_ocr = profile.get("engagement_ocr_analysis")
    if engagement_ocr:
        st.markdown("## Engagement Metrics")
        st.markdown(
            '<span class="data-label">Popularity tier of content the algorithm serves you</span>',
            unsafe_allow_html=True,
        )

        # Metrics row
        virality = engagement_ocr.get("feed_virality_score", 0)
        coverage = engagement_ocr.get("engagement_data_coverage", 0)
        total_eng = engagement_ocr.get("total_engagement_rows", 0)
        tier_dist = engagement_ocr.get("tier_distribution", {})
        dominant = max(tier_dist, key=tier_dist.get) if tier_dist else "-"

        virality_color = "green" if virality < 2.5 else ("orange" if virality < 3.5 else "red")

        ec1, ec2, ec3, ec4 = st.columns(4)
        with ec1:
            st.metric("Virality Score", f"{virality:.2f} / 5.0")
            st.markdown(f'<span style="color:{virality_color};">{"Low" if virality < 2.5 else "Medium" if virality < 3.5 else "High"}</span>', unsafe_allow_html=True)
        with ec2:
            st.metric("Data Coverage", f"{coverage:.0%}")
        with ec3:
            st.metric("Reels Extracted", total_eng)
        with ec4:
            st.metric("Dominant Tier", dominant)

        st.caption(f"Engagement data available for {coverage:.0%} of reels.")

        ecol1, ecol2 = st.columns(2)

        # Left: Engagement tier stacked bar
        with ecol1:
            if tier_dist:
                tier_colors = {
                    "micro": "#00ff88", "small": "#00ccaa", "medium": "#ffaa00",
                    "large": "#ff6600", "viral": "#ff4444", "unknown": "#444444",
                }
                tier_order = ["micro", "small", "medium", "large", "viral", "unknown"]
                present_tiers = [t for t in tier_order if t in tier_dist]

                fig = go.Figure()
                for tier in present_tiers:
                    fig.add_trace(go.Bar(
                        name=tier,
                        x=[tier_dist[tier]],
                        y=["Feed"],
                        orientation="h",
                        marker_color=tier_colors.get(tier, "#666"),
                        text=[f"{tier}: {tier_dist[tier]:.0%}"],
                        textposition="inside",
                        textfont=dict(size=11),
                    ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Engagement Tier Distribution",
                    title_font=dict(color="#888", size=12),
                    barmode="stack",
                    xaxis=dict(showticklabels=False, showgrid=False),
                    yaxis=dict(showticklabels=False),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=120,
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="top", y=-0.3, font=dict(color="#e0e0e0", size=10)),
                )
                st.plotly_chart(fig, use_container_width=True)

        # Right: Content x Tier heatmap
        with ecol2:
            crossref = engagement_ocr.get("category_tier_crossref", {})
            if crossref:
                categories = list(crossref.keys())
                tier_names = ["micro", "small", "medium", "large", "viral"]
                # Build heatmap z-values: for each category, count how many reels
                # at each tier — but we have avg_tier_score, so show it as a score indicator
                z_vals = []
                for cat in categories:
                    info = crossref[cat]
                    score = info.get("avg_tier_score", 0)
                    count = info.get("count", 0)
                    # Show count at the tier closest to avg, 0 elsewhere
                    row = [0] * len(tier_names)
                    from mirror.enrich.engagement_ocr import TIER_SCORES
                    closest_tier = min(TIER_SCORES.keys(), key=lambda t: abs(TIER_SCORES[t] - score))
                    idx = tier_names.index(closest_tier) if closest_tier in tier_names else 0
                    row[idx] = count
                    z_vals.append(row)

                fig = go.Figure(go.Heatmap(
                    z=z_vals,
                    x=tier_names,
                    y=categories,
                    colorscale="Plasma",
                    showscale=True,
                    colorbar=dict(title="Reels", tickfont=dict(color="#888")),
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Content x Tier",
                    title_font=dict(color="#888", size=12),
                    yaxis=dict(autorange="reversed"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(200, len(categories) * 28 + 60),
                )
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Engagement patterns
    engagement = profile.get("engagement_patterns", {})
    if engagement:
        st.markdown("## How You Engage")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Avg Dwell", f"{engagement.get('avg_dwell_sec', 0):.1f}s")
        with col2:
            st.metric("Skip Rate", f"{engagement.get('skip_rate', 0):.1%}")
        with col3:
            st.metric("Rewatch Rate", f"{engagement.get('rewatch_rate', 0):.1%}")

        hour_dist = engagement.get("hour_distribution", {})
        if hour_dist:
            hours = list(range(24))
            counts = [hour_dist.get(str(h), hour_dist.get(h, 0)) for h in hours]
            fig = go.Figure(go.Bar(x=hours, y=counts, marker_color=COLOR_2))
            fig.update_layout(
                **PLOT_LAYOUT, title="When You're Scrolling",
                xaxis=dict(title="Hour", gridcolor="#222", dtick=3),
                yaxis=dict(title="Reels", gridcolor="#222"),
                margin=dict(l=10, r=10, t=40, b=40), height=250,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Shadow profile
    shadow = profile.get("shadow_profile", {})
    if shadow.get("items"):
        st.markdown("## Shadow Profile")
        st.markdown(
            '<span class="data-label">What the algorithm infers about you — things you might not say about yourself</span>',
            unsafe_allow_html=True,
        )
        for item in shadow["items"]:
            st.markdown(f'<div class="shadow-item">{item}</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Cluster visualization
    cluster_data = profile.get("cluster_analysis", {})
    if cluster_data.get("coords_2d"):
        st.markdown("## Content Clusters")
        import plotly.express as px
        coords = cluster_data["coords_2d"]
        df = pd.DataFrame(coords, columns=["x", "y"])
        fig = px.scatter(df, x="x", y="y", color_discrete_sequence=[COLOR_1])
        fig.update_layout(
            **PLOT_LAYOUT,
            xaxis=dict(showgrid=False, showticklabels=False, title=""),
            yaxis=dict(showgrid=False, showticklabels=False, title=""),
            margin=dict(l=10, r=10, t=10, b=10), height=400, showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    if not any([
        profile.get("primary_categories"),
        profile.get("transcript_analysis"),
        profile.get("engagement_ocr_analysis"),
        profile.get("engagement_patterns"),
        profile.get("shadow_profile", {}).get("items"),
        profile.get("cluster_analysis", {}).get("coords_2d"),
    ]):
        st.info("No overview data yet. Run `mirror analyze profile` after ingesting and enriching videos.")


def _render_profile_audio(profile):
    """Audio tab: audio reuse + soundscape."""
    # Audio Reuse
    audio_analysis = profile.get("audio_analysis")
    if audio_analysis:
        st.markdown("## Audio Reuse")
        st.markdown(
            '<span class="data-label">Same sounds across your feed — the algorithm\'s audio fingerprint of you</span>',
            unsafe_allow_html=True,
        )

        ac1, ac2, ac3, ac4 = st.columns(4)
        with ac1:
            st.metric("Fingerprinted", audio_analysis.get("total_fingerprinted", 0))
        with ac2:
            st.metric("Reuse Clusters", audio_analysis.get("reuse_clusters", 0))
        with ac3:
            reuse_rate = audio_analysis.get("audio_reuse_rate", 0)
            st.metric("Reuse Rate", f"{reuse_rate:.1%}")
        with ac4:
            st.metric("Songs ID'd", audio_analysis.get("total_identified", 0))

        acol1, acol2 = st.columns(2)

        # Top Identified Tracks
        with acol1:
            top_tracks = audio_analysis.get("top_tracks", [])
            if top_tracks:
                tracks = [t["track"] for t in top_tracks[:15]]
                counts = [t["count"] for t in top_tracks[:15]]
                fig = go.Figure(go.Bar(
                    x=counts, y=tracks, orientation="h",
                    marker_color="#aa44ff", marker_line_color="#8833cc", marker_line_width=1,
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Top Identified Tracks",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(title="Count", gridcolor="#222", showgrid=True),
                    yaxis=dict(autorange="reversed", gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(280, len(tracks) * 22),
                )
                st.plotly_chart(fig, use_container_width=True)

        # Top Artists
        with acol2:
            top_artists = audio_analysis.get("top_artists", [])
            if top_artists:
                artists = [a["artist"] for a in top_artists[:15]]
                counts = [a["count"] for a in top_artists[:15]]
                fig = go.Figure(go.Bar(
                    x=counts, y=artists, orientation="h",
                    marker_color="#ff44aa", marker_line_color="#cc3388", marker_line_width=1,
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Top Artists",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(title="Count", gridcolor="#222", showgrid=True),
                    yaxis=dict(autorange="reversed", gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(280, len(artists) * 22),
                )
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Audio Mood / Soundscape
    audio_mood_analysis = profile.get("audio_mood_analysis")
    if audio_mood_analysis:
        st.markdown("## Soundscape")
        st.markdown(
            '<span class="data-label">What your feed sounds like — estimated audio mood</span>',
            unsafe_allow_html=True,
        )

        avg_energy = audio_mood_analysis.get("avg_feed_energy", 0)
        avg_tempo = audio_mood_analysis.get("avg_feed_tempo")
        mood_hhi = audio_mood_analysis.get("mood_concentration_hhi", 0)
        total_analyzed = audio_mood_analysis.get("total_analyzed", 0)

        # Metrics row
        amc1, amc2, amc3, amc4 = st.columns(4)
        with amc1:
            st.metric("Feed Energy", f"{avg_energy:.2f}")
            energy_label = "Low" if avg_energy < 0.3 else ("Medium" if avg_energy < 0.6 else "High")
            st.caption(energy_label)
        with amc2:
            tempo_str = f"{avg_tempo:.0f} BPM" if avg_tempo else "N/A"
            st.metric("Avg Tempo", tempo_str)
            conf_count = audio_mood_analysis.get("confident_tempo_count", 0)
            st.caption(f"{conf_count} confident")
        with amc3:
            st.metric("Mood Concentration", f"{mood_hhi:.2f}")
            hhi_label = "Diverse" if mood_hhi < 0.2 else ("Moderate" if mood_hhi < 0.3 else "Concentrated")
            st.caption(hhi_label)
        with amc4:
            st.metric("Reels Analyzed", total_analyzed)

        # Two-column layout
        amcol1, amcol2 = st.columns(2)

        with amcol1:
            # Mood distribution donut chart
            mood_dist = audio_mood_analysis.get("mood_distribution", {})
            if mood_dist:
                mood_colors = {
                    "chill": "#4488ff", "hype": "#ff4444", "melancholic": "#9944cc",
                    "aggressive": "#ff6600", "ambient": "#44ccaa", "upbeat": "#ffcc00",
                    "neutral": "#888888",
                }
                moods = list(mood_dist.keys())
                vals = [mood_dist[m] for m in moods]
                colors = [mood_colors.get(m, "#888") for m in moods]
                fig = go.Figure(go.Pie(
                    labels=moods, values=vals,
                    marker=dict(colors=colors),
                    hole=0.45,
                    textinfo="label+percent",
                    textfont=dict(color="#ccc"),
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Mood Distribution",
                    title_font=dict(color="#888", size=12),
                    showlegend=False,
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=300,
                )
                st.plotly_chart(fig, use_container_width=True)

        with amcol2:
            # Audio type distribution horizontal bar
            type_dist = audio_mood_analysis.get("audio_type_distribution", {})
            if type_dist:
                types = list(type_dist.keys())
                vals = [type_dist[t] for t in types]
                fig = go.Figure(go.Bar(
                    x=vals, y=types, orientation="h",
                    marker_color=COLOR_2,
                    text=[f"{v:.0%}" for v in vals],
                    textposition="auto",
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Audio Type Distribution",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(showticklabels=False, showgrid=False),
                    yaxis=dict(autorange="reversed", gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(200, len(types) * 30),
                )
                st.plotly_chart(fig, use_container_width=True)

        # Energy by time-of-day bar chart
        energy_by_hour = audio_mood_analysis.get("energy_by_hour", {})
        if energy_by_hour:
            hours = list(range(24))
            energies = [energy_by_hour.get(str(h), 0) for h in hours]
            # Color by energy level
            bar_colors = []
            for e in energies:
                if e == 0:
                    bar_colors.append("#333")
                elif e < 0.3:
                    bar_colors.append("#4488ff")  # cool/chill
                elif e < 0.6:
                    bar_colors.append("#ffcc00")  # medium/upbeat
                else:
                    bar_colors.append("#ff4444")  # high/hype
            fig = go.Figure(go.Bar(
                x=hours, y=energies,
                marker_color=bar_colors,
                text=[f"{e:.2f}" if e > 0 else "" for e in energies],
                textposition="auto",
            ))
            fig.update_layout(
                **PLOT_LAYOUT,
                title="Energy by Hour of Day",
                title_font=dict(color="#888", size=12),
                xaxis=dict(title="Hour", gridcolor="#222", dtick=3),
                yaxis=dict(title="Energy", gridcolor="#222", range=[0, 1]),
                margin=dict(l=10, r=10, t=40, b=40),
                height=250,
            )
            st.plotly_chart(fig, use_container_width=True)

    if not profile.get("audio_analysis") and not profile.get("audio_mood_analysis"):
        st.info(
            "No audio data yet. Run:\n"
            "  mirror enrich run --features transcribe,audio_id,audio_mood\n"
            "  mirror analyze profile"
        )


def _render_profile_visual(profile):
    """Visual tab: aesthetic profile + OCR text content."""
    # Aesthetic Profile
    aesthetic_analysis = profile.get("aesthetic_analysis")
    if aesthetic_analysis:
        st.markdown("## Aesthetic Profile")
        st.markdown(
            '<span class="data-label">The visual style the algorithm has locked you into</span>',
            unsafe_allow_html=True,
        )

        total_valid = aesthetic_analysis.get("total_valid", 0)
        total_analyzed = aesthetic_analysis.get("total_analyzed", 0)
        avg_diversity = aesthetic_analysis.get("avg_color_diversity", 0)
        n_clusters = aesthetic_analysis.get("n_clusters", 0)

        # Metrics row
        aec1, aec2, aec3, aec4 = st.columns(4)
        with aec1:
            st.metric("Reels Analyzed", total_valid)
            st.caption(f"{total_analyzed} total, {total_valid} valid")
        with aec2:
            st.metric("Color Diversity", f"{avg_diversity:.2f}")
            div_label = "Low" if avg_diversity < 0.2 else ("Moderate" if avg_diversity < 0.4 else "High")
            st.caption(div_label)
        with aec3:
            temp_dist = aesthetic_analysis.get("temperature_distribution", {})
            dominant_temp = max(temp_dist, key=temp_dist.get) if temp_dist else "-"
            st.metric("Dominant Temperature", dominant_temp.title())
        with aec4:
            st.metric("Aesthetic Clusters", n_clusters)

        # Two-column layout
        aescol1, aescol2 = st.columns(2)

        with aescol1:
            # Temperature distribution bar
            if temp_dist:
                temps = list(temp_dist.keys())
                vals = [temp_dist[t] for t in temps]
                temp_colors = {"warm": "#ff8844", "cool": "#4488ff", "neutral": "#888888"}
                fig = go.Figure(go.Bar(
                    x=vals, y=temps, orientation="h",
                    marker_color=[temp_colors.get(t, "#888") for t in temps],
                    text=[f"{v:.0%}" for v in vals],
                    textposition="auto",
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Temperature Distribution",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(showticklabels=False, showgrid=False),
                    yaxis=dict(gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=180,
                )
                st.plotly_chart(fig, use_container_width=True)

            # Average metrics bars
            avg_bright = aesthetic_analysis.get("avg_brightness", 0.5)
            avg_sat = aesthetic_analysis.get("avg_saturation", 0.5)
            avg_contrast = aesthetic_analysis.get("avg_contrast", 0.0)
            metric_names = ["Brightness", "Saturation", "Contrast", "Diversity"]
            metric_vals = [avg_bright, avg_sat, avg_contrast, avg_diversity]
            fig = go.Figure(go.Bar(
                x=metric_vals, y=metric_names, orientation="h",
                marker_color=[COLOR_1, COLOR_2, "#ff8844", "#44ff88"],
                text=[f"{v:.2f}" for v in metric_vals],
                textposition="auto",
            ))
            fig.update_layout(
                **PLOT_LAYOUT,
                title="Average Visual Metrics",
                title_font=dict(color="#888", size=12),
                xaxis=dict(range=[0, 1], showgrid=False),
                yaxis=dict(gridcolor="#222"),
                margin=dict(l=10, r=10, t=40, b=10),
                height=200,
            )
            st.plotly_chart(fig, use_container_width=True)

        with aescol2:
            # Top feed colors
            top_colors = aesthetic_analysis.get("top_feed_colors", [])
            if top_colors:
                st.markdown("**Your Feed's Color Palette**")
                color_html = ""
                for tc in top_colors[:8]:
                    pct = round(tc["pct"] * 100)
                    color_html += (
                        f'<span style="display:inline-block; width:28px; height:28px; '
                        f'border-radius:4px; margin:2px 4px 2px 0; vertical-align:middle; '
                        f'background:#444; border:1px solid #555;"></span>'
                        f'<span style="font-family:monospace; color:#ccc; margin-right:12px;">'
                        f'{tc["color"]} ({pct}%)</span>'
                    )
                st.markdown(color_html, unsafe_allow_html=True)

            # Category × aesthetic crossref
            crossref = aesthetic_analysis.get("category_aesthetic_crossref", {})
            if crossref:
                st.markdown("**Content Type Visual Signature**")
                cross_rows = []
                for cat, info in list(crossref.items())[:8]:
                    cross_rows.append(
                        f"- `{cat}`: {info.get('dominant_temperature', '?')} · "
                        f"brightness {info.get('avg_brightness', 0):.2f} · "
                        f"{info.get('count', 0)} reels"
                    )
                st.markdown("\n".join(cross_rows))

    st.markdown("---")

    # OCR text content
    ocr_analysis = profile.get("ocr_analysis")
    if ocr_analysis:
        st.markdown("## Text Content")
        st.markdown(
            '<span class="data-label">On-screen text the algorithm feeds you — captions, memes, hot takes, headlines</span>',
            unsafe_allow_html=True,
        )

        # Metrics row
        ds = ocr_analysis.get("density_stats", {})
        oc1, oc2, oc3, oc4 = st.columns(4)
        with oc1:
            st.metric("Reels Scanned", ds.get("total_reels_scanned", 0))
        with oc2:
            st.metric("With Text", ds.get("reels_with_text", 0))
        with oc3:
            st.metric("Text-Heavy", ds.get("text_heavy_reels", 0))
        with oc4:
            st.metric("Avg Density", f"{ds.get('avg_density', 0):.2f}")

        ocol1, ocol2 = st.columns(2)

        # Top OCR terms bar chart
        with ocol1:
            ocr_terms = ocr_analysis.get("top_terms", [])
            if ocr_terms:
                terms = [t["term"] for t in ocr_terms[:15]]
                scores = [t["score"] for t in ocr_terms[:15]]
                fig = go.Figure(go.Bar(
                    x=scores, y=terms, orientation="h",
                    marker_color="#ff8800", marker_line_color="#cc6600", marker_line_width=1,
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Top On-Screen Text (TF-IDF)",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(gridcolor="#222", showgrid=True),
                    yaxis=dict(autorange="reversed", gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(280, len(terms) * 22),
                )
                st.plotly_chart(fig, use_container_width=True)

        # Top hashtags
        with ocol2:
            top_hashtags = ocr_analysis.get("top_hashtags", [])
            if top_hashtags:
                tags = [h["tag"] for h in top_hashtags[:15]]
                counts = [h["count"] for h in top_hashtags[:15]]
                fig = go.Figure(go.Bar(
                    x=counts, y=tags, orientation="h",
                    marker_color=COLOR_ACCENT, marker_line_color="#cc2222", marker_line_width=1,
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Hashtags Detected",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(title="Count", gridcolor="#222", showgrid=True),
                    yaxis=dict(autorange="reversed", gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(280, len(tags) * 22),
                )
                st.plotly_chart(fig, use_container_width=True)

        # Text-heavy reel terms (if any)
        text_heavy_terms = ocr_analysis.get("text_heavy_terms", [])
        if text_heavy_terms:
            st.markdown(
                "**Text-heavy reels focus on:** " +
                ", ".join(f"*{t['term']}*" for t in text_heavy_terms[:8])
            )

    if not profile.get("aesthetic_analysis") and not profile.get("ocr_analysis"):
        st.info(
            "No visual analysis data yet. Run:\n"
            "  mirror enrich run --features aesthetics,ocr\n"
            "  mirror analyze profile"
        )


def _render_profile_ads(profile):
    """Ads tab: organic vs paid content comparison."""
    # Ad Profile (organic vs paid)
    ad_analysis = profile.get("ad_analysis")
    if ad_analysis:
        st.markdown("## Ad Profile")
        st.markdown(
            '<span class="data-label">Your organic algorithmic identity vs. what advertisers target</span>',
            unsafe_allow_html=True,
        )

        ad_pct = ad_analysis.get("ad_percentage", 0)
        ads_found = ad_analysis.get("ads_found", 0)
        total_scanned = ad_analysis.get("total_scanned", 0)
        concentration = ad_analysis.get("ad_category_concentration", 0)

        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            st.metric("Ad Percentage", f"{ad_pct:.1f}%")
            st.caption(f"{ads_found} ads in {total_scanned} scanned reels")
        with ac2:
            st.metric("Ad Concentration (HHI)", f"{concentration:.2f}")
            hhi_label = "Diverse" if concentration < 0.2 else ("Moderate" if concentration < 0.4 else "Concentrated")
            st.caption(hhi_label)
        with ac3:
            ad_types = ad_analysis.get("ad_type_breakdown", {})
            dominant_type = max(ad_types, key=ad_types.get) if ad_types else "-"
            st.metric("Dominant Ad Type", dominant_type)

        # Side-by-side comparison: organic vs ad categories
        adcol1, adcol2 = st.columns(2)

        with adcol1:
            organic = ad_analysis.get("organic_categories", {})
            if organic:
                cats = list(organic.keys())[:10]
                vals = [organic[c] for c in cats]
                fig = go.Figure(go.Bar(
                    x=vals, y=cats, orientation="h",
                    marker_color=COLOR_1,
                    text=[f"{v:.0%}" for v in vals],
                    textposition="auto",
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Organic Content (Algorithm's Model)",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(showticklabels=False, showgrid=False),
                    yaxis=dict(autorange="reversed", gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(250, len(cats) * 28),
                )
                st.plotly_chart(fig, use_container_width=True)

        with adcol2:
            ad_cats = ad_analysis.get("ad_categories", {})
            if ad_cats:
                cats = list(ad_cats.keys())[:10]
                vals = [ad_cats[c] for c in cats]
                fig = go.Figure(go.Bar(
                    x=vals, y=cats, orientation="h",
                    marker_color="#ff4444",
                    text=[f"{v:.0%}" for v in vals],
                    textposition="auto",
                ))
                fig.update_layout(
                    **PLOT_LAYOUT,
                    title="Ad Targeting (Advertisers' Model)",
                    title_font=dict(color="#888", size=12),
                    xaxis=dict(showticklabels=False, showgrid=False),
                    yaxis=dict(autorange="reversed", gridcolor="#222"),
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=max(250, len(cats) * 28),
                )
                st.plotly_chart(fig, use_container_width=True)
            elif ads_found == 0:
                st.info("No ads detected in scanned reels.")

        # Brands targeting you
        top_brands = ad_analysis.get("top_brands", [])
        if top_brands:
            st.markdown("**Brands Targeting You**")
            brand_text = " · ".join(
                f"`{b['brand']}` ({b['count']}x)" for b in top_brands[:8]
            )
            st.markdown(brand_text)

    if not profile.get("ad_analysis"):
        st.info(
            "No ad detection data yet. Run:\n"
            "  mirror enrich run --features ads\n"
            "  mirror analyze profile"
        )


def _render_enrichment_status(participant_id):
    """Enrichment status tab: per-session feature coverage table."""
    st.markdown("## Enrichment Status")
    st.markdown(
        '<span class="data-label">Which enrichment features have been run on each session</span>',
        unsafe_allow_html=True,
    )

    try:
        from mirror.enrich import get_enrichment_status
        status_rows = get_enrichment_status()
    except Exception:
        status_rows = []

    if not status_rows:
        st.info("No sessions found. Ingest data first with `mirror ingest video`.")
        return

    # Filter to this participant's sessions
    with get_connection() as conn:
        sessions = get_all_sessions(conn, participant_id)
    participant_session_ids = {s["id"] for s in sessions} if sessions else set()

    if participant_session_ids:
        status_rows = [r for r in status_rows if r["session_id"] in participant_session_ids]

    if not status_rows:
        st.info(f"No sessions found for participant `{participant_id}`.")
        return

    # Build display table
    feature_names = [
        "transcribe", "ocr", "audio_id", "engagement",
        "ads", "aesthetics", "audio_mood",
    ]

    rows = []
    for r in status_rows:
        row = {
            "Session": r["session_id"],
            "Source": r.get("source", ""),
            "Date": r.get("date", ""),
            "Reels": r.get("reels", 0),
        }
        for feat in feature_names:
            row[feat.replace("_", " ").title()] = "Yes" if r.get(feat) else "-"
        rows.append(row)

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Summary metrics
    total = len(status_rows)
    feat_coverage = {}
    for feat in feature_names:
        count = sum(1 for r in status_rows if r.get(feat))
        feat_coverage[feat] = count

    st.markdown("---")
    st.markdown("**Coverage Summary**")
    cols = st.columns(min(len(feature_names), 7))
    for i, feat in enumerate(feature_names):
        with cols[i]:
            count = feat_coverage[feat]
            pct = count / total * 100 if total > 0 else 0
            label = feat.replace("_", " ").title()
            st.metric(label, f"{count}/{total}")
            st.caption(f"{pct:.0f}%")

    st.markdown("---")
    st.markdown(
        "Run `mirror enrich run --all` to enrich all sessions, "
        "or `mirror enrich status` for CLI view."
    )



# =============================================================================
# COHORT VIEW
# =============================================================================

def render_cohort(participant_ids: list[str]):
    """Cohort overview — all participants at a glance with similarity matrix."""
    st.markdown("# Cohort Overview")
    st.markdown(
        '<span class="data-label">Everyone the algorithm is mapping</span>',
        unsafe_allow_html=True,
    )

    profiles = load_all_profiles()
    profiled_ids = [pid for pid in participant_ids if pid in profiles]

    if len(profiled_ids) < 1:
        st.info("No profiles generated yet. Run `mirror analyze profile -p <id>` for each participant.")
        return

    # --- Sortable metrics table ---
    st.markdown("## Participants")

    rows = []
    for pid in profiled_ids:
        pr = profiles[pid]["profile_data"]
        bp = pr.get("engagement_patterns", {})
        tp = pr.get("temporal_patterns", {})
        cats = pr.get("primary_categories", [])
        moods = pr.get("content_breakdown", {}).get("mood", {})
        va = pr.get("vulnerability_assessment", {})

        top_cat = cats[0]["label"] if cats else "-"
        top_mood = max(moods, key=lambda k: moods[k].get("pct", 0)) if moods else "-"

        rows.append({
            "participant": pid,
            "reels": bp.get("total_reels", pr.get("reels_analyzed", 0)),
            "coherence": profiles[pid].get("coherence_score", 0) or 0,
            "avg_dwell": bp.get("avg_dwell_sec", 0),
            "skip_rate": bp.get("skip_rate", 0),
            "decay": tp.get("engagement_decay_pct", 0),
            "top_category": top_cat,
            "top_mood": top_mood,
            "vulnerabilities": va.get("total_vulnerabilities", 0),
        })

    df = pd.DataFrame(rows)

    # Format for display
    display_df = df.copy()
    display_df["coherence"] = display_df["coherence"].apply(lambda x: f"{x:.0f}%")
    display_df["avg_dwell"] = display_df["avg_dwell"].apply(lambda x: f"{x:.1f}s")
    display_df["skip_rate"] = display_df["skip_rate"].apply(lambda x: f"{x:.0%}")
    display_df["decay"] = display_df["decay"].apply(lambda x: f"{x:.0f}%")
    display_df.columns = [
        "Participant", "Reels", "Coherence", "Avg Dwell",
        "Skip Rate", "Decay", "Top Category", "Top Mood", "Vulns",
    ]

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # --- Cohort summary metrics ---
    st.markdown("---")
    st.markdown("## Cohort Summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Participants", len(profiled_ids))
    with c2:
        st.metric("Total Reels", int(df["reels"].sum()))
    with c3:
        st.metric("Avg Coherence", f"{df['coherence'].mean():.0f}%")
    with c4:
        st.metric("Avg Skip Rate", f"{df['skip_rate'].mean():.0%}")
    with c5:
        st.metric("Avg Dwell", f"{df['avg_dwell'].mean():.1f}s")

    # --- Content distribution across cohort ---
    st.markdown("---")
    st.markdown("## Content Distribution")
    st.markdown(
        '<span class="data-label">What the algorithm thinks each person wants to see</span>',
        unsafe_allow_html=True,
    )

    # Build a content matrix: participants x categories
    all_cats = set()
    cat_weights = {}
    for pid in profiled_ids:
        pr = profiles[pid]["profile_data"]
        cats = {c["label"]: c["weight"] for c in pr.get("primary_categories", [])}
        cat_weights[pid] = cats
        all_cats |= set(cats.keys())

    top_cats = sorted(all_cats, key=lambda c: sum(cat_weights[pid].get(c, 0) for pid in profiled_ids), reverse=True)[:12]

    fig = go.Figure()
    for pid in profiled_ids:
        fig.add_trace(go.Bar(
            name=pid,
            x=top_cats,
            y=[cat_weights[pid].get(c, 0) for c in top_cats],
        ))
    fig.update_layout(
        **PLOT_LAYOUT,
        barmode="group",
        xaxis=dict(gridcolor="#222"),
        yaxis=dict(title="Weight", gridcolor="#222", showgrid=True),
        legend=dict(font=dict(color="#e0e0e0")),
        margin=dict(l=10, r=10, t=10, b=40),
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Similarity heatmap ---
    if len(profiled_ids) >= 2:
        st.markdown("---")
        st.markdown("## Similarity Matrix")
        st.markdown(
            '<span class="data-label">Cosine similarity across content profiles</span>',
            unsafe_allow_html=True,
        )

        n = len(profiled_ids)
        sim_matrix = np.zeros((n, n))

        for i, pid1 in enumerate(profiled_ids):
            for j, pid2 in enumerate(profiled_ids):
                if i == j:
                    sim_matrix[i][j] = 100.0
                elif j > i:
                    pd1 = profiles[pid1]["profile_data"]
                    pd2 = profiles[pid2]["profile_data"]
                    cats1 = {c["label"]: c["weight"] for c in pd1.get("primary_categories", [])}
                    cats2 = {c["label"]: c["weight"] for c in pd2.get("primary_categories", [])}
                    sim = _cosine(cats1, cats2) * 100
                    sim_matrix[i][j] = sim
                    sim_matrix[j][i] = sim

        # Annotation text
        text_matrix = [[f"{sim_matrix[i][j]:.0f}" for j in range(n)] for i in range(n)]

        fig = go.Figure(go.Heatmap(
            z=sim_matrix,
            x=profiled_ids,
            y=profiled_ids,
            text=text_matrix,
            texttemplate="%{text}%",
            textfont=dict(size=11),
            colorscale=[
                [0.0, "#0a0a0a"],
                [0.3, "#1a1a2e"],
                [0.5, "#16213e"],
                [0.7, "#0f3460"],
                [1.0, COLOR_1],
            ],
            showscale=True,
            colorbar=dict(title="Sim %", tickfont=dict(color="#888")),
            zmin=0, zmax=100,
        ))
        fig.update_layout(
            **PLOT_LAYOUT,
            xaxis=dict(side="bottom"),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10, r=10, t=10, b=10),
            height=max(350, n * 45 + 80),
        )
        st.plotly_chart(fig, use_container_width=True)

        # --- Mood heatmap ---
        st.markdown("---")
        st.markdown("## Mood Signature by Participant")

        all_moods_set = set()
        mood_data = {}
        for pid in profiled_ids:
            m = _dim_pcts(profiles[pid]["profile_data"], "mood")
            mood_data[pid] = m
            all_moods_set |= set(m.keys())

        mood_order = sorted(all_moods_set, key=lambda m: sum(mood_data[pid].get(m, 0) for pid in profiled_ids), reverse=True)

        mood_z = [[mood_data[pid].get(m, 0) for m in mood_order] for pid in profiled_ids]
        mood_text = [[f"{mood_data[pid].get(m, 0):.0f}" for m in mood_order] for pid in profiled_ids]

        fig = go.Figure(go.Heatmap(
            z=mood_z,
            x=mood_order,
            y=profiled_ids,
            text=mood_text,
            texttemplate="%{text}%",
            textfont=dict(size=11),
            colorscale=[
                [0.0, "#0a0a0a"],
                [0.3, "#2a1a1a"],
                [0.6, "#4a2222"],
                [1.0, COLOR_ACCENT],
            ],
            showscale=True,
            colorbar=dict(title="%", tickfont=dict(color="#888")),
            zmin=0,
        ))
        fig.update_layout(
            **PLOT_LAYOUT,
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10, r=10, t=10, b=10),
            height=max(280, len(profiled_ids) * 40 + 80),
        )
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# COMPARE VIEW (head-to-head)
# =============================================================================

def render_compare_page(participant_ids: list[str]):
    """Compare page with participant pickers in the content area."""
    st.markdown("# Compare")
    st.markdown(
        '<span class="data-label">Two feeds, two funnels — same algorithm deciding what you see</span>',
        unsafe_allow_html=True,
    )

    profiles = load_all_profiles()
    profiled_ids = [pid for pid in participant_ids if pid in profiles]

    if len(profiled_ids) < 2:
        st.info(f"Need at least 2 profiled participants to compare. Currently have {len(profiled_ids)}.")
        return

    # Participant pickers — side by side in the content area
    pick1, pick2 = st.columns(2)
    with pick1:
        user1 = st.selectbox("Participant A", profiled_ids, index=0, key="cmp_user1")
    with pick2:
        # Default to the second participant, avoiding same as user1
        default2 = 1 if profiled_ids[0] == user1 and len(profiled_ids) > 1 else 0
        if profiled_ids[default2] == user1 and len(profiled_ids) > 1:
            default2 = (default2 + 1) % len(profiled_ids)
        user2 = st.selectbox("Participant B", profiled_ids, index=default2, key="cmp_user2")

    if user1 == user2:
        st.warning("Select two different participants.")
        return

    st.markdown("---")
    render_compare(user1, user2, profiles)


def render_compare(user1: str, user2: str, profiles: dict = None):
    """Render the side-by-side profile comparison."""
    if profiles is None:
        profiles = load_all_profiles()

    p1_row = profiles.get(user1)
    p2_row = profiles.get(user2)

    if not p1_row:
        st.warning(f"No profile for **{user1}**.")
        return
    if not p2_row:
        st.warning(f"No profile for **{user2}**.")
        return

    pd1 = p1_row["profile_data"]
    pd2 = p2_row["profile_data"]
    comp = _build_comparison(user1, user2, pd1, pd2)
    b1 = comp["behavioral"][user1]
    b2 = comp["behavioral"][user2]

    # --- Similarity ---
    st.markdown("## Similarity")
    dims = [
        ("Content", comp["content_similarity"]),
        ("Mood", comp["mood_similarity"]),
        ("Intent", comp["intent_similarity"]),
        ("Visual Style", comp["style_similarity"]),
    ]
    cols = st.columns(len(dims) + 1)
    for i, (label, val) in enumerate(dims):
        with cols[i]:
            st.metric(label, f"{val:.0f}%")
    with cols[-1]:
        st.metric("Overall", f"{comp['overall_similarity']:.0f}%")

    # Radar
    radar_labels = [d[0] for d in dims] + [dims[0][0]]
    radar_vals = [d[1] for d in dims] + [dims[0][1]]
    fig = go.Figure(go.Scatterpolar(
        r=radar_vals, theta=radar_labels,
        fill="toself", fillcolor="rgba(0, 255, 136, 0.15)",
        line=dict(color=COLOR_1, width=2),
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        polar=dict(
            bgcolor="#0a0a0a",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#222", color="#666"),
            angularaxis=dict(gridcolor="#222", color="#e0e0e0"),
        ),
        margin=dict(l=60, r=60, t=30, b=30), height=320, showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # --- Behavioral comparison ---
    st.markdown("## Behavior")
    metric_rows = [
        ("Reels", str(b1["reels"]), str(b2["reels"])),
        ("Avg Dwell", f"{b1['avg_dwell']:.1f}s", f"{b2['avg_dwell']:.1f}s"),
        ("Skip Rate", f"{b1['skip_rate']:.0%}", f"{b2['skip_rate']:.0%}"),
        ("Engagement Decay", f"{b1['decay']:.0f}%", f"{b2['decay']:.0f}%"),
        ("Skip Streak", str(b1["max_skip_streak"]), str(b2["max_skip_streak"])),
        ("Coherence", f"{b1['coherence']:.0f}%", f"{b2['coherence']:.0f}%"),
        ("Vulnerabilities", str(b1["vulnerabilities"]), str(b2["vulnerabilities"])),
    ]

    bcol1, _, bcol3 = st.columns([1, 1, 1])
    with bcol1:
        st.markdown(f"### `{user1}`")
        for label, v1, v2 in metric_rows:
            st.metric(label, v1)
    with bcol3:
        st.markdown(f"### `{user2}`")
        for label, v1, v2 in metric_rows:
            st.metric(label, v2)

    st.markdown("---")

    # --- Content Identity: grouped bar ---
    st.markdown("## Content Identity")
    cats1 = {c["label"]: c["weight"] for c in pd1.get("primary_categories", [])}
    cats2 = {c["label"]: c["weight"] for c in pd2.get("primary_categories", [])}
    all_cats = sorted(set(cats1.keys()) | set(cats2.keys()),
                      key=lambda x: max(cats1.get(x, 0), cats2.get(x, 0)), reverse=True)[:12]

    fig = go.Figure()
    fig.add_trace(go.Bar(name=user1, y=all_cats, x=[cats1.get(c, 0) for c in all_cats],
                         orientation="h", marker_color=COLOR_1, marker_line_color="#00aa55", marker_line_width=1))
    fig.add_trace(go.Bar(name=user2, y=all_cats, x=[cats2.get(c, 0) for c in all_cats],
                         orientation="h", marker_color=COLOR_2, marker_line_color="#2266cc", marker_line_width=1))
    fig.update_layout(
        **PLOT_LAYOUT, barmode="group",
        xaxis=dict(title="Weight", gridcolor="#222", showgrid=True),
        yaxis=dict(autorange="reversed", gridcolor="#222"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#e0e0e0")),
        margin=dict(l=10, r=10, t=30, b=40),
        height=max(320, len(all_cats) * 40),
    )
    st.plotly_chart(fig, use_container_width=True)

    only1 = comp.get(f"only_{user1}", {})
    only2 = comp.get(f"only_{user2}", {})
    if only1 or only2:
        exc1, exc2 = st.columns(2)
        with exc1:
            if only1:
                st.markdown(f"**Only `{user1}`:** {', '.join(only1.keys())}")
        with exc2:
            if only2:
                st.markdown(f"**Only `{user2}`:** {', '.join(only2.keys())}")

    st.markdown("---")

    # --- Mood: butterfly chart ---
    st.markdown("## Mood Signature")
    mood1 = _dim_pcts(pd1, "mood")
    mood2 = _dim_pcts(pd2, "mood")
    all_moods = sorted(set(mood1.keys()) | set(mood2.keys()),
                       key=lambda x: max(mood1.get(x, 0), mood2.get(x, 0)), reverse=True)[:8]

    fig = go.Figure()
    fig.add_trace(go.Bar(name=user1, y=all_moods, x=[-mood1.get(m, 0) for m in all_moods],
                         orientation="h", marker_color=COLOR_1,
                         text=[f"{mood1.get(m, 0):.0f}%" for m in all_moods],
                         textposition="inside", textfont=dict(color="#0a0a0a")))
    fig.add_trace(go.Bar(name=user2, y=all_moods, x=[mood2.get(m, 0) for m in all_moods],
                         orientation="h", marker_color=COLOR_2,
                         text=[f"{mood2.get(m, 0):.0f}%" for m in all_moods],
                         textposition="inside", textfont=dict(color="#0a0a0a")))
    max_mood = max(max(mood1.values(), default=1), max(mood2.values(), default=1))
    tick_max = int(np.ceil(max_mood / 10) * 10)
    ticks = list(range(-tick_max, tick_max + 1, 20))
    fig.update_layout(
        **PLOT_LAYOUT, barmode="overlay",
        xaxis=dict(gridcolor="#222", showgrid=True, zeroline=True, zerolinecolor="#444", zerolinewidth=2,
                   tickvals=ticks, ticktext=[f"{abs(t)}%" for t in ticks]),
        yaxis=dict(autorange="reversed", gridcolor="#222"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(color="#e0e0e0")),
        margin=dict(l=10, r=10, t=30, b=40),
        height=max(280, len(all_moods) * 38),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # --- What holds each person ---
    st.markdown("## What Holds You")
    st.markdown('<span class="data-label">Content that keeps you watching (10s+)</span>', unsafe_allow_html=True)
    l1 = pd1.get("engagement_analysis", {}).get("what_you_linger_on", {}).get("content", {})
    l2 = pd2.get("engagement_analysis", {}).get("what_you_linger_on", {}).get("content", {})
    hc1, hc2 = st.columns(2)
    with hc1:
        st.markdown(f"**`{user1}`**")
        if l1:
            for k, v in list(l1.items())[:5]:
                st.markdown(f"- **{k}** — {v:.0f}%")
        else:
            st.markdown("*No linger data*")
    with hc2:
        st.markdown(f"**`{user2}`**")
        if l2:
            for k, v in list(l2.items())[:5]:
                st.markdown(f"- **{k}** — {v:.0f}%")
        else:
            st.markdown("*No linger data*")

    st.markdown("---")

    # --- Dwell by content: dumbbell ---
    dwell1 = pd1.get("engagement_analysis", {}).get("avg_dwell_by_content", {})
    dwell2 = pd2.get("engagement_analysis", {}).get("avg_dwell_by_content", {})
    if dwell1 or dwell2:
        st.markdown("## Dwell Time by Content")
        st.markdown('<span class="data-label">How long each content type keeps you watching</span>', unsafe_allow_html=True)
        all_content = sorted(set(list(dwell1.keys()) + list(dwell2.keys())),
                             key=lambda x: max(dwell1.get(x, 0), dwell2.get(x, 0)), reverse=True)[:10]
        fig = go.Figure()
        fig.add_trace(go.Scatter(name=user1, y=all_content, x=[dwell1.get(c, 0) for c in all_content],
                                 mode="markers", marker=dict(color=COLOR_1, size=12, symbol="circle")))
        fig.add_trace(go.Scatter(name=user2, y=all_content, x=[dwell2.get(c, 0) for c in all_content],
                                 mode="markers", marker=dict(color=COLOR_2, size=12, symbol="diamond")))
        for c in all_content:
            v1, v2 = dwell1.get(c, 0), dwell2.get(c, 0)
            if v1 > 0 and v2 > 0:
                fig.add_trace(go.Scatter(y=[c, c], x=[v1, v2], mode="lines",
                                         line=dict(color="#333", width=1), showlegend=False))
        fig.update_layout(
            **PLOT_LAYOUT,
            xaxis=dict(title="Seconds", gridcolor="#222", showgrid=True),
            yaxis=dict(autorange="reversed", gridcolor="#222"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#e0e0e0")),
            margin=dict(l=10, r=10, t=30, b=40),
            height=max(300, len(all_content) * 35),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("---")

    # --- Algorithmic interpretation ---
    st.markdown("## What the Algorithm Sees")
    st.markdown('<span class="data-label">How it reads the two of you</span>', unsafe_allow_html=True)
    insights = _generate_compare_insights(user1, user2, pd1, pd2, comp)
    for item in insights:
        st.markdown(f'<div class="shadow-item">{item}</div>', unsafe_allow_html=True)


def _generate_compare_insights(user1: str, user2: str, pd1: dict, pd2: dict, comp: dict) -> list[str]:
    """Generate narrative insights for the dashboard comparison."""
    b1 = comp["behavioral"][user1]
    b2 = comp["behavioral"][user2]
    items = []

    sim = comp["overall_similarity"]
    if sim > 70:
        items.append(f"The algorithm thinks you two want the same things ({sim:.0f}% overlap). Same funnel, same levers.")
    elif sim > 40:
        items.append(f"<b>Partial overlap</b> ({sim:.0f}%). It's sorting you into some of the same buckets, but pulling you in different directions.")
    else:
        items.append(f"<b>Low similarity</b> ({sim:.0f}%). You'd barely recognize each other's feeds.")

    sr1, sr2 = b1["skip_rate"], b2["skip_rate"]
    if abs(sr1 - sr2) > 0.2:
        watcher = user1 if sr1 < sr2 else user2
        skipper = user2 if sr1 < sr2 else user1
        items.append(
            f"<b>{watcher}</b> watches almost everything. <b>{skipper}</b> skips aggressively. "
            f"The algorithm can map {watcher} more easily &mdash; every view is a signal."
        )

    d1, d2 = abs(b1["decay"]), abs(b2["decay"])
    if d1 > 20 or d2 > 20:
        scroller = user1 if d1 > d2 else user2
        other = user2 if d1 > d2 else user1
        items.append(
            f"<b>{scroller}</b> loses {max(d1,d2):.0f}% engagement over the session &mdash; "
            f"classic doom-scroll pattern. <b>{other}</b> stays more consistent."
        )

    shared = comp.get("overlapping_categories", [])
    mood1, mood2 = _dim_pcts(pd1, "mood"), _dim_pcts(pd2, "mood")
    top1 = max(mood1, key=mood1.get) if mood1 else None
    top2 = max(mood2, key=mood2.get) if mood2 else None
    if shared and top1 and top2 and top1 != top2:
        items.append(
            f"Same content ({', '.join(shared[:3])}), different emotional tone: "
            f"<b>{user1}</b> skews <b>{top1}</b>, <b>{user2}</b> skews <b>{top2}</b>."
        )

    v1, v2 = b1["vulnerabilities"], b2["vulnerabilities"]
    if abs(v1 - v2) >= 2:
        exposed = user1 if v1 > v2 else user2
        items.append(f"<b>{exposed}</b> has more exploitable patterns ({max(v1,v2)} vs {min(v1,v2)}). More levers for the algorithm to pull.")

    c1, c2 = b1["coherence"], b2["coherence"]
    if c1 < 15 and c2 < 15:
        items.append("Both low-coherence &mdash; the algorithm hasn't figured either of you out yet. That's a window.")
    elif abs(c1 - c2) > 15:
        mapped = user1 if c1 > c2 else user2
        items.append(f"The algorithm thinks it knows <b>{mapped}</b> ({max(c1,c2):.0f}% coherence). More predictable, easier to steer.")

    return items


# =============================================================================
# SESSIONS VIEW
# =============================================================================

def render_sessions(participant_id: str):
    """Render the sessions list view."""
    st.markdown(f"# Sessions: `{participant_id}`")

    with get_connection() as conn:
        sessions = get_all_sessions(conn, participant_id)

    if not sessions:
        st.info("No sessions found. Run `mirror ingest video <recording.mp4>` to get started.")
        return

    for session in sessions:
        with st.expander(
            f"**{session['source']}** — {session['session_date'][:10]} · "
            f"{session.get('reel_count', 0)} reels · "
            f"{session.get('duration_sec', 0):.0f}s"
        ):
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                show_transcripts = st.checkbox(
                    "Show transcripts", key=f"tx_{session['id']}", value=False,
                )
            with tc2:
                show_ocr = st.checkbox(
                    "Show OCR text", key=f"ocr_{session['id']}", value=False,
                )
            with tc3:
                show_audio = st.checkbox(
                    "Show audio ID", key=f"audio_{session['id']}", value=False,
                )

            with get_connection() as conn:
                reels = get_session_reels(conn, session["id"])
                session_transcripts = {}
                session_ocr = {}
                session_audio_data = {}
                session_engagement_data = {}
                if show_transcripts:
                    txs = get_session_transcripts(conn, session["id"])
                    for tx in txs:
                        session_transcripts[tx.get("reel_id")] = tx
                if show_ocr:
                    ocrs = get_session_ocr(conn, session["id"])
                    for o in ocrs:
                        session_ocr[o.get("reel_id")] = o
                if show_audio:
                    audios = get_session_audio(conn, session["id"])
                    for a in audios:
                        session_audio_data[a.get("reel_id")] = a
                # Always load engagement (lightweight badge)
                engs = get_session_engagement(conn, session["id"])
                for e in engs:
                    session_engagement_data[e.get("reel_id")] = e
                # Always load ad data (lightweight badge)
                session_ad_data = {}
                ads = get_session_ads(conn, session["id"])
                for ad in ads:
                    session_ad_data[ad.get("reel_id")] = ad
                # Always load aesthetic data (lightweight badge)
                session_aesthetic_data = {}
                aes_rows = get_session_aesthetics(conn, session["id"])
                for aes in aes_rows:
                    session_aesthetic_data[aes.get("reel_id")] = aes
                # Always load audio mood data (lightweight badge)
                session_mood_data = {}
                mood_rows = get_session_audio_moods(conn, session["id"])
                for mr in mood_rows:
                    session_mood_data[mr.get("reel_id")] = mr

            if reels:
                for reel in reels[:20]:
                    tags = reel.get("corrected_tags") or reel.get("raw_tags") or {}
                    content_type = tags.get("content_type", "?")
                    dwell = reel.get("duration_viewed_sec", 0) or 0
                    engagement = reel.get("engagement_level", "?")

                    # Audio type badge
                    tx = session_transcripts.get(reel["id"])
                    badge = ""
                    if tx:
                        at = tx.get("audio_type", "")
                        badge = f" `[{at}]`" if at else ""

                    # OCR density badge
                    ocr = session_ocr.get(reel["id"])
                    ocr_badge = ""
                    if ocr and ocr.get("text_density", 0) > 0:
                        density = ocr["text_density"]
                        ocr_badge = f" `[text:{density:.1f}]`"

                    # Audio ID badge
                    audio = session_audio_data.get(reel["id"])
                    audio_badge = ""
                    if audio:
                        st_track = audio.get("shazam_track")
                        if st_track and st_track.get("title"):
                            artist = st_track.get("artist", "?")
                            title = st_track.get("title", "?")
                            audio_badge = f" `[♪ {artist} - {title}]`"
                        elif audio.get("cluster_id") is not None:
                            audio_badge = f" `[cluster:{audio['cluster_id']}]`"

                    # Engagement badge
                    eng = session_engagement_data.get(reel["id"])
                    eng_badge = ""
                    if eng and eng.get("like_count") is not None:
                        lc = eng["like_count"]
                        if lc >= 1_000_000:
                            eng_badge = f" `[{lc/1_000_000:.1f}M likes]`"
                        elif lc >= 1_000:
                            eng_badge = f" `[{lc/1_000:.1f}K likes]`"
                        else:
                            eng_badge = f" `[{lc} likes]`"

                    # Ad badge (only show if sponsored)
                    ad_data = session_ad_data.get(reel["id"])
                    ad_badge = ""
                    if ad_data and ad_data.get("is_sponsored"):
                        ad_type = ad_data.get("ad_type", "sponsored")
                        brand = ad_data.get("ad_brand")
                        if brand:
                            ad_badge = f" `[AD: {ad_type} — {brand}]`"
                        else:
                            ad_badge = f" `[AD: {ad_type}]`"

                    # Aesthetic badge (only show if data exists)
                    aes_data = session_aesthetic_data.get(reel["id"])
                    aes_badge = ""
                    if aes_data and aes_data.get("aesthetic_valid"):
                        temp = aes_data.get("color_temperature", "")
                        aes_badge = f" `[{temp}]`" if temp else ""

                    # Audio mood badge
                    mood_data = session_mood_data.get(reel["id"])
                    mood_badge = ""
                    if mood_data and mood_data.get("mood_label"):
                        ml = mood_data["mood_label"]
                        mood_badge = f" `[{ml}]`"

                    st.markdown(
                        f"`#{reel['reel_index']:03d}` **{content_type}** · "
                        f"{dwell:.1f}s · {engagement}{badge}{ocr_badge}{audio_badge}{eng_badge}{ad_badge}{aes_badge}{mood_badge}"
                    )

                    # Show transcript text if toggled
                    if show_transcripts and tx and tx.get("transcript_text"):
                        st.markdown(
                            f'<div style="background:#1a1a1a; padding:8px 12px; '
                            f'margin:0 0 8px 24px; border-left:2px solid #444; '
                            f'font-size:0.85rem; color:#999;">'
                            f'{tx["transcript_text"]}</div>',
                            unsafe_allow_html=True,
                        )

                    # Show OCR text if toggled
                    if show_ocr and ocr and ocr.get("combined_text"):
                        hashtags = ocr.get("hashtags_extracted", "")
                        hashtag_line = f'<br><span style="color:#ff8800;">{hashtags}</span>' if hashtags else ""
                        st.markdown(
                            f'<div style="background:#1a1a0a; padding:8px 12px; '
                            f'margin:0 0 8px 24px; border-left:2px solid #ff8800; '
                            f'font-size:0.85rem; color:#999;">'
                            f'{ocr["combined_text"]}{hashtag_line}</div>',
                            unsafe_allow_html=True,
                        )

                if len(reels) > 20:
                    st.markdown(f"*...and {len(reels) - 20} more reels*")
            else:
                st.markdown("*No reel data*")


# =============================================================================
# AUDIT VIEW
# =============================================================================

def render_audit():
    """Render the data audit view."""
    st.markdown("# Data Audit")
    st.markdown("What exists on this machine, for whom, in what form.")

    with get_connection() as conn:
        summary = get_audit_summary(conn)

    if not summary.get("participants"):
        st.info("No data found.")
        return

    for p in summary["participants"]:
        st.markdown(
            f"### `{p['id']}`\n"
            f"- Key: {'Yes' if p.get('has_key') else 'No'}\n"
            f"- Sessions: {p.get('sessions', 0)}\n"
            f"- Reels: {p.get('reels', 0)}\n"
            f"- Imports: {p.get('imports', 0)}\n"
            f"- Transcripts: {p.get('transcripts', 0)}\n"
            f"- OCR: {p.get('ocr', 0)}\n"
            f"- Audio: {p.get('audio', 0)}\n"
            f"- Engagement: {p.get('engagement', 0)}\n"
            f"- Ads: {p.get('ads', 0)}\n"
            f"- Aesthetics: {p.get('aesthetics', 0)}\n"
            f"- Audio Mood: {p.get('audio_mood', 0)}\n"
            f"- Profiles: {p.get('profiles', 0)}"
        )

    st.markdown("---")
    st.markdown(
        f"**Total:** {summary['total_sessions']} sessions, "
        f"{summary['total_reels']} reels, "
        f"{summary['total_imports']} imports, "
        f"{summary.get('total_transcripts', 0)} transcripts, "
        f"{summary.get('total_ocr', 0)} OCR, "
        f"{summary.get('total_audio', 0)} audio, "
        f"{summary.get('total_engagement', 0)} engagement, "
        f"{summary.get('total_ads', 0)} ads, "
        f"{summary.get('total_aesthetics', 0)} aesthetics, "
        f"{summary.get('total_audio_mood', 0)} audio mood, "
        f"{summary['total_corrections']} corrections"
    )
    st.markdown("---")
    st.markdown("*All data local. No network calls. No telemetry. No cloud sync.*")


# =============================================================================
# UTILS
# =============================================================================

def _estimate_coherence(profile: dict) -> float:
    """Quick coherence estimate from profile data."""
    categories = profile.get("primary_categories", [])
    if not categories:
        return 0.0
    weights = [c.get("weight", 0) for c in categories]
    total = sum(weights) or 1.0
    shares = [w / total for w in weights]
    hhi = sum(s ** 2 for s in shares)
    n = len(shares)
    min_hhi = 1.0 / n if n > 0 else 0
    if 1.0 - min_hhi > 0:
        return round((hhi - min_hhi) / (1.0 - min_hhi) * 100, 1)
    return 50.0


if __name__ == "__main__":
    main()
else:
    main()
