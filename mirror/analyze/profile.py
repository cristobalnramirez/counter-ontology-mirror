"""
Algorithmic Profile Generator.

Aggregates all ingested data — video sessions, platform imports, engagement patterns —
and produces a structured profile of what the algorithm thinks you are.

This is the mirror. Look at it.
"""

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.console import Console

from mirror.db.models import (
    get_connection, get_all_sessions, get_all_reels, get_latest_profile,
    save_profile, add_participant, get_participant_transcripts,
    get_participant_ocr, get_participant_audio, get_participant_engagement,
    get_participant_ads,
    get_participant_aesthetics,
    get_participant_audio_moods,
)
from mirror.utils.clustering import cluster_and_reduce

console = Console()


def generate_profile(participant_id: str = "default", db_path: Path = None) -> dict:
    """Generate or update the algorithmic profile for a participant."""
    console.print(f"\n[bold green]Mirror[/bold green] Generating algorithmic profile")
    console.print(f"  Participant: {participant_id}\n")

    with get_connection(db_path) as conn:
        add_participant(conn, participant_id)
        sessions = get_all_sessions(conn, participant_id)
        reels = get_all_reels(conn, participant_id)

        imports = conn.execute(
            """SELECT ii.* FROM import_items ii
               JOIN imports i ON ii.import_id = i.id
               WHERE i.participant_id = ?""",
            (participant_id,),
        ).fetchall()
        imports = [dict(r) for r in imports]

    if not reels and not imports:
        console.print("[yellow]No data found. Ingest some sessions or data exports first.[/yellow]")
        return {}

    profile = {
        "participant_id": participant_id,
        "generated_at": datetime.now().isoformat(),
        "sessions_analyzed": len(sessions),
        "reels_analyzed": len(reels),
        "imports_analyzed": len(imports),
    }

    if reels:
        # Multi-dimensional content analysis
        profile["content_breakdown"] = _analyze_content_dimensions(reels)

        # What you watch vs what you skip
        profile["engagement_analysis"] = _analyze_engagement_deep(reels)

        # Temporal patterns
        profile["temporal_patterns"] = _analyze_temporal(reels)

        # Combined weighted categories
        profile["primary_categories"] = _compute_primary_categories(reels, imports)

        # Content clustering from embeddings (with optional transcript fusion)
        embeddings = [r["embedding"] for r in reels if r.get("embedding")]

    # Transcript analysis
    transcripts = []
    with get_connection(db_path) as conn:
        transcripts = get_participant_transcripts(conn, participant_id)

    if transcripts:
        profile["transcript_analysis"] = _analyze_transcripts(transcripts)

    # OCR analysis
    ocr_results = []
    with get_connection(db_path) as conn:
        ocr_results = get_participant_ocr(conn, participant_id)

    if ocr_results:
        profile["ocr_analysis"] = _analyze_ocr_text(ocr_results)

    # Audio fingerprint analysis
    audio_results = []
    with get_connection(db_path) as conn:
        audio_results = get_participant_audio(conn, participant_id)

    if audio_results:
        profile["audio_analysis"] = _analyze_audio(audio_results)

    # Engagement OCR analysis
    engagement_rows = []
    with get_connection(db_path) as conn:
        engagement_rows = get_participant_engagement(conn, participant_id)

    if engagement_rows:
        profile["engagement_ocr_analysis"] = _analyze_engagement_ocr(engagement_rows, reels)

    # Ad detection analysis
    ad_rows = []
    with get_connection(db_path) as conn:
        ad_rows = get_participant_ads(conn, participant_id)

    if ad_rows:
        profile["ad_analysis"] = _analyze_ads(ad_rows, reels)

    # Aesthetic analysis
    aesthetic_rows = []
    with get_connection(db_path) as conn:
        aesthetic_rows = get_participant_aesthetics(conn, participant_id)

    if aesthetic_rows:
        profile["aesthetic_analysis"] = _analyze_aesthetics(aesthetic_rows, reels)

    # Audio mood analysis
    audio_mood_rows = []
    with get_connection(db_path) as conn:
        audio_mood_rows = get_participant_audio_moods(conn, participant_id)

    if audio_mood_rows:
        profile["audio_mood_analysis"] = _analyze_audio_mood(audio_mood_rows, reels)

    if reels:
        if len(embeddings) >= 5:
            if transcripts or ocr_results:
                fused = _fuse_embeddings(reels, transcripts, ocr_results)
                if fused is not None and len(fused) >= 5:
                    profile["cluster_analysis"] = _cluster_content(fused.tolist(), reels)
                else:
                    profile["cluster_analysis"] = _cluster_content(embeddings, reels)
            else:
                profile["cluster_analysis"] = _cluster_content(embeddings, reels)

    if imports:
        profile["import_analysis"] = _analyze_imports(imports)

    # Engagement patterns (backward compat)
    if reels:
        profile["engagement_patterns"] = _analyze_engagement_basic(reels)

    # The uncomfortable part
    profile["shadow_profile"] = _generate_shadow_profile(profile, reels)

    # Algorithmic vulnerability assessment
    if reels:
        profile["vulnerability_assessment"] = _assess_vulnerabilities(reels, profile)

    # Store in database
    with get_connection(db_path) as conn:
        coherence = _compute_coherence_score(profile)
        profile_id = save_profile(
            conn, participant_id, profile,
            sessions_analyzed=len(sessions),
            reels_analyzed=len(reels),
            coherence_score=coherence,
        )
        profile["profile_id"] = profile_id
        profile["coherence_score"] = coherence

    # Save to file
    profile_path = Path(__file__).parent.parent.parent / "data" / "profiles" / f"user_{participant_id}.json"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2, default=str))

    console.print(f"\n[bold green]Profile generated.[/bold green]")
    console.print(f"  Categories: {len(profile.get('primary_categories', []))}")
    console.print(f"  Coherence: {coherence:.0f}%")
    console.print(f"  Profile saved: {profile_path}")

    return profile


def _get_tags(reel: dict) -> dict:
    """Extract tags from a reel, handling string or dict."""
    tags = reel.get("corrected_tags") or reel.get("raw_tags") or {}
    if isinstance(tags, str):
        tags = json.loads(tags)
    return tags


def _analyze_content_dimensions(reels: list[dict]) -> dict:
    """Analyze every classification dimension — not just content type."""
    dimensions = defaultdict(Counter)
    total = len(reels)

    for reel in reels:
        tags = _get_tags(reel)
        for key in ["content_type", "mood", "visual_style", "people", "production", "intent"]:
            val = tags.get(key)
            if val:
                dimensions[key][val] += 1

    result = {}
    for dim, counts in dimensions.items():
        result[dim] = {
            k: {"count": v, "pct": round(v / total * 100, 1)}
            for k, v in counts.most_common(15)
        }

    return result


def _analyze_engagement_deep(reels: list[dict]) -> dict:
    """What you stop for vs what you skip — the algorithm's real signal."""
    watched = [r for r in reels if (r.get("duration_viewed_sec") or 0) >= 4]
    skipped = [r for r in reels if (r.get("duration_viewed_sec") or 0) < 2]
    lingered = [r for r in reels if (r.get("duration_viewed_sec") or 0) >= 10]

    def top_tags_for(subset, key="content_type"):
        counts = Counter()
        for r in subset:
            tags = _get_tags(r)
            val = tags.get(key)
            if val:
                counts[val] += 1
        total = len(subset) or 1
        return {k: round(v / total * 100, 1) for k, v in counts.most_common(8)}

    # What content you actually watched
    watched_content = top_tags_for(watched, "content_type")
    watched_mood = top_tags_for(watched, "mood")
    watched_intent = top_tags_for(watched, "intent")

    # What you skipped
    skipped_content = top_tags_for(skipped, "content_type")
    skipped_mood = top_tags_for(skipped, "mood")

    # What you lingered on (10s+)
    lingered_content = top_tags_for(lingered, "content_type")
    lingered_mood = top_tags_for(lingered, "mood")
    lingered_style = top_tags_for(lingered, "visual_style")

    # Dwell time by content type
    dwell_by_content = defaultdict(list)
    for r in reels:
        tags = _get_tags(r)
        ct = tags.get("content_type", "unknown")
        dwell = r.get("duration_viewed_sec", 0) or 0
        dwell_by_content[ct].append(dwell)

    avg_dwell_by_content = {
        k: round(np.mean(v), 1)
        for k, v in sorted(dwell_by_content.items(), key=lambda x: -np.mean(x[1]))
    }

    # Dwell time by mood
    dwell_by_mood = defaultdict(list)
    for r in reels:
        tags = _get_tags(r)
        mood = tags.get("mood", "unknown")
        dwell = r.get("duration_viewed_sec", 0) or 0
        dwell_by_mood[mood].append(dwell)

    avg_dwell_by_mood = {
        k: round(np.mean(v), 1)
        for k, v in sorted(dwell_by_mood.items(), key=lambda x: -np.mean(x[1]))
    }

    return {
        "total_reels": len(reels),
        "watched_4s_plus": len(watched),
        "skipped_under_2s": len(skipped),
        "lingered_10s_plus": len(lingered),
        "what_you_watch": {
            "content": watched_content,
            "mood": watched_mood,
            "intent": watched_intent,
        },
        "what_you_skip": {
            "content": skipped_content,
            "mood": skipped_mood,
        },
        "what_you_linger_on": {
            "content": lingered_content,
            "mood": lingered_mood,
            "visual_style": lingered_style,
        },
        "avg_dwell_by_content": avg_dwell_by_content,
        "avg_dwell_by_mood": avg_dwell_by_mood,
    }


def _analyze_temporal(reels: list[dict]) -> dict:
    """When you scroll and what you engage with at different times."""
    by_hour = defaultdict(list)
    session_durations = []
    reel_sequence = []

    for reel in reels:
        dwell = reel.get("duration_viewed_sec", 0) or 0
        ts = reel.get("timestamp")
        tags = _get_tags(reel)

        reel_sequence.append({
            "index": reel.get("reel_index", 0),
            "dwell": dwell,
            "content": tags.get("content_type", "unknown"),
            "engagement": reel.get("engagement_level", "medium"),
        })

        if ts:
            try:
                dt = datetime.fromisoformat(ts)
                by_hour[dt.hour].append(dwell)
            except (ValueError, TypeError):
                pass

    # Engagement decay: do you get bored over time in a session?
    if len(reel_sequence) >= 10:
        first_quarter = reel_sequence[:len(reel_sequence)//4]
        last_quarter = reel_sequence[-len(reel_sequence)//4:]
        early_avg = np.mean([r["dwell"] for r in first_quarter])
        late_avg = np.mean([r["dwell"] for r in last_quarter])
        engagement_decay = round((late_avg - early_avg) / early_avg * 100, 1) if early_avg > 0 else 0
    else:
        engagement_decay = 0

    # Skip streaks: consecutive skips suggest algorithm mismatch
    max_skip_streak = 0
    current_streak = 0
    for r in reel_sequence:
        if r["engagement"] == "skip":
            current_streak += 1
            max_skip_streak = max(max_skip_streak, current_streak)
        else:
            current_streak = 0

    # Average dwell by hour
    hourly_engagement = {}
    for hour, dwells in sorted(by_hour.items()):
        hourly_engagement[hour] = {
            "avg_dwell": round(np.mean(dwells), 1),
            "count": len(dwells),
        }

    return {
        "hourly_engagement": hourly_engagement,
        "engagement_decay_pct": engagement_decay,
        "max_skip_streak": max_skip_streak,
        "session_length_reels": len(reel_sequence),
    }


def _compute_primary_categories(reels: list[dict], imports: list[dict]) -> list[dict]:
    """Compute weighted primary categories — engagement-weighted, not just count."""
    category_weights = Counter()
    total_signals = 0

    for reel in reels:
        tags = _get_tags(reel)
        content_type = tags.get("content_type", "unknown")
        dwell = reel.get("duration_viewed_sec", 0) or 0

        # Weight by engagement
        weight = 1.0
        if dwell > 15:
            weight = 3.0
        elif dwell > 10:
            weight = 2.0
        elif dwell > 5:
            weight = 1.5
        elif dwell < 2:
            weight = 0.3

        category_weights[content_type] += weight
        total_signals += weight

    for item in imports:
        item_type = item.get("item_type", "")
        category = item.get("category") or item.get("title", "")[:30]
        weight = {"like": 0.8, "save": 1.0, "search": 0.7}.get(item_type, 0.5)
        category_weights[category] += weight
        total_signals += weight

    categories = []
    for label, raw_weight in category_weights.most_common(15):
        if not label or label == "unknown":
            continue
        categories.append({
            "label": label,
            "weight": round(raw_weight / total_signals, 3) if total_signals > 0 else 0,
            "raw_count": raw_weight,
        })

    return categories[:10]


def _analyze_engagement_basic(reels: list[dict]) -> dict:
    """Basic engagement stats (backward compat for dashboard)."""
    dwells = [r.get("duration_viewed_sec", 0) or 0 for r in reels]
    skips = [d for d in dwells if d < 2]
    highs = [d for d in dwells if d > 10]

    hour_counts = Counter()
    for reel in reels:
        ts = reel.get("timestamp")
        if ts:
            try:
                dt = datetime.fromisoformat(ts)
                hour_counts[dt.hour] += 1
            except (ValueError, TypeError):
                pass

    return {
        "avg_dwell_sec": round(np.mean(dwells), 1) if dwells else 0,
        "avg_dwell_high_interest": round(np.mean(highs), 1) if highs else 0,
        "avg_dwell_skip": round(np.mean(skips), 1) if skips else 0,
        "total_reels": len(reels),
        "skip_rate": round(len(skips) / len(reels), 3) if reels else 0,
        "rewatch_rate": round(sum(1 for r in reels if r.get("rewatched")) / len(reels), 3) if reels else 0,
        "peak_hours": sorted([h for h, _ in Counter(hour_counts).most_common(4)]),
        "hour_distribution": dict(sorted(hour_counts.items())),
    }


def _cluster_content(embeddings: list, reels: list[dict]) -> dict:
    """Cluster CLIP embeddings to find content groups the algorithm has bucketed you into."""
    emb_array = np.array(embeddings)
    result = cluster_and_reduce(emb_array)

    cluster_labels = {}
    labels = result["labels"]

    for cluster_id in set(labels):
        if cluster_id == -1:
            continue

        cluster_indices = [i for i, l in enumerate(labels) if l == cluster_id]
        cluster_reels = [reels[i] for i in cluster_indices if i < len(reels)]

        tag_counts = Counter()
        mood_counts = Counter()
        dwells = []
        for reel in cluster_reels:
            tags = _get_tags(reel)
            tag_counts[tags.get("content_type", "unknown")] += 1
            mood_counts[tags.get("mood", "unknown")] += 1
            dwells.append(reel.get("duration_viewed_sec", 0) or 0)

        top_tags = tag_counts.most_common(3)
        top_moods = mood_counts.most_common(2)

        cluster_labels[int(cluster_id)] = {
            "label": top_tags[0][0] if top_tags else "mixed",
            "size": len(cluster_reels),
            "avg_dwell": round(np.mean(dwells), 1) if dwells else 0,
            "top_content": dict(top_tags),
            "top_moods": dict(top_moods),
        }

    return {
        "n_clusters": result["n_clusters"],
        "noise_points": int(np.sum(labels == -1)),
        "clusters": cluster_labels,
        "coords_2d": result["coords_2d"].tolist(),
    }


def _analyze_imports(imports: list[dict]) -> dict:
    """Analyze platform import data."""
    by_type = defaultdict(list)
    for item in imports:
        by_type[item.get("item_type", "unknown")].append(item)

    analysis = {}
    for item_type, items in by_type.items():
        titles = [i.get("title", "") for i in items if i.get("title")]
        categories = [i.get("category", "") for i in items if i.get("category")]

        analysis[item_type] = {
            "count": len(items),
            "category_distribution": dict(Counter(categories).most_common(10)) if categories else {},
            "sample_titles": titles[:10],
        }

    return analysis


def _generate_shadow_profile(profile: dict, reels: list[dict]) -> dict:
    """Generate the shadow profile — uncomfortable inferences.

    Things the algorithm infers that you might not say about yourself.
    Rule-based heuristics that will get sharper with more data.
    """
    items = []

    engagement = profile.get("engagement_analysis", {})
    basic = profile.get("engagement_patterns", {})
    content = profile.get("content_breakdown", {})
    temporal = profile.get("temporal_patterns", {})

    # Late-night patterns
    peak_hours = basic.get("peak_hours", [])
    late_night = [h for h in peak_hours if h >= 23 or h <= 3]
    if late_night:
        hours_str = ", ".join(f"{h}:00" for h in sorted(late_night))
        items.append(
            f"You scroll most at {hours_str}. Late-night engagement quality drops — "
            "your skip threshold lowers, you watch things you'd scroll past during the day. "
            "The algorithm exploits this."
        )

    # Engagement decay
    decay = temporal.get("engagement_decay_pct", 0)
    if decay < -20:
        items.append(
            f"Your engagement drops {abs(decay):.0f}% from the start to the end of a session. "
            "You're doom-scrolling: each reel holds you less than the last, but you don't stop."
        )
    elif decay > 20:
        items.append(
            f"Your engagement increases {decay:.0f}% as a session progresses. "
            "The algorithm is warming you up — feeding you better content the longer you stay."
        )

    # Skip streaks
    max_streak = temporal.get("max_skip_streak", 0)
    if max_streak >= 5:
        items.append(
            f"You had a skip streak of {max_streak} reels in a row. "
            "The algorithm was testing categories on you — probing for what would make you stop."
        )

    # Content concentration
    categories = profile.get("primary_categories", [])
    if categories:
        top = categories[0]
        if top.get("weight", 0) > 0.25:
            items.append(
                f"Your feed is {top['weight']*100:.0f}% '{top['label']}'. "
                "The algorithm has a strong model of this interest and will keep reinforcing it, "
                "narrowing what it shows you until that's all you see."
            )

    # What you linger on vs what you say you like
    linger = engagement.get("what_you_linger_on", {}).get("content", {})
    watch = engagement.get("what_you_watch", {}).get("content", {})
    if linger and watch:
        linger_top = list(linger.keys())[:3]
        watch_top = list(watch.keys())[:3]
        secret_interests = [l for l in linger_top if l not in watch_top]
        if secret_interests:
            items.append(
                f"You linger longest on '{', '.join(secret_interests)}' content — "
                "but it doesn't dominate your feed by count. "
                "The algorithm sees this hidden interest. It will feed you more."
            )

    # Mood patterns
    mood_dist = content.get("mood", {})
    if mood_dist:
        top_mood = list(mood_dist.keys())[0] if mood_dist else None
        if top_mood:
            pct = mood_dist[top_mood].get("pct", 0)
            if pct > 25:
                items.append(
                    f"The dominant mood of your feed is '{top_mood}' ({pct}%). "
                    "This isn't random — the algorithm has learned what emotional register keeps you scrolling."
                )

    # Intent analysis
    intent = content.get("intent", {})
    if intent:
        provoke_pct = intent.get("provoke", {}).get("pct", 0)
        sell_pct = intent.get("sell", {}).get("pct", 0)
        if provoke_pct > 15:
            items.append(
                f"{provoke_pct}% of your feed is designed to provoke. "
                "Outrage drives engagement. The algorithm knows this works on you."
            )
        if sell_pct > 15:
            items.append(
                f"{sell_pct}% of your feed is trying to sell you something. "
                "You've been categorized as a buyer."
            )

    # Production quality — are you getting UGC or brand content?
    production = content.get("production", {})
    if production:
        brand_pct = production.get("brand", {}).get("pct", 0)
        if brand_pct > 15:
            items.append(
                f"{brand_pct}% of your content is branded or professional. "
                "You're being served ads that don't look like ads."
            )

    # Thirst trap detection
    content_types = content.get("content_type", {})
    if content_types:
        thirst_pct = content_types.get("thirst_trap", {}).get("pct", 0)
        if thirst_pct > 10:
            items.append(
                f"{thirst_pct}% of your feed is thirst trap content. "
                "The algorithm knows this keeps you on the app."
            )

    # Visual style patterns
    style = content.get("visual_style", {})
    if style:
        face_cam_pct = style.get("face_cam", {}).get("pct", 0)
        if face_cam_pct > 30:
            items.append(
                f"{face_cam_pct}% of your feed is someone talking directly to camera. "
                "You're drawn to parasocial connection. The algorithm feeds this."
            )

    # Skip rate
    skip_rate = basic.get("skip_rate", 0)
    if skip_rate > 0.5:
        items.append(
            f"You skip {skip_rate*100:.0f}% of what you're shown. "
            "The algorithm is still figuring you out — or your interests have shifted "
            "faster than its model can update."
        )
    elif skip_rate < 0.2:
        items.append(
            f"You only skip {skip_rate*100:.0f}% of reels. "
            "The algorithm has an extremely accurate model of you. "
            "It almost never shows you something you don't engage with. That's not a compliment."
        )

    # Transcript-derived narrative items
    transcript_analysis = profile.get("transcript_analysis")
    if transcript_analysis:
        speech_pct = transcript_analysis.get("audio_type_breakdown", {}).get("speech", 0)
        music_pct = transcript_analysis.get("audio_type_breakdown", {}).get("music", 0)

        if speech_pct > 60:
            top_terms = transcript_analysis.get("top_terms", [])
            if top_terms:
                term_str = ", ".join(t["term"] for t in top_terms[:5])
                items.append(
                    f"{speech_pct:.0f}% of your feed has spoken audio. "
                    f"Top spoken terms: {term_str}. "
                    "The algorithm shows you VISUALS in one category but the people in them "
                    "are TALKING about something else entirely."
                )
        elif music_pct > 50:
            items.append(
                f"{music_pct:.0f}% of your feed is music-driven, not speech. "
                "The algorithm is engaging you through audio mood, not information."
            )

        speech_ratio = transcript_analysis.get("word_count_stats", {}).get("total_words", 0)
        if speech_ratio > 500:
            items.append(
                f"You've been exposed to {speech_ratio:,} spoken words across your feed. "
                "That's a lecture's worth of audio messaging the algorithm chose for you."
            )

    # OCR-derived narrative items
    ocr_analysis = profile.get("ocr_analysis")
    if ocr_analysis:
        density_stats = ocr_analysis.get("density_stats", {})
        text_heavy = density_stats.get("text_heavy_reels", 0)
        reels_with_text = density_stats.get("reels_with_text", 0)
        total_scanned = density_stats.get("total_reels_scanned", 1)

        if reels_with_text > 0:
            text_pct = round(reels_with_text / total_scanned * 100)
            items.append(
                f"{text_pct}% of your feed contains on-screen text overlays. "
                "Captions, hot takes, product names, headlines — "
                "the algorithm is feeding you a textual layer you might not consciously notice."
            )

        if text_heavy > 3:
            text_heavy_terms = ocr_analysis.get("text_heavy_terms", [])
            if text_heavy_terms:
                term_str = ", ".join(t["term"] for t in text_heavy_terms[:5])
                items.append(
                    f"{text_heavy} reels are text-heavy (memes, quotes, hot takes). "
                    f"Top text-overlay topics: {term_str}. "
                    "These reels communicate through TEXT, not visuals — "
                    "the algorithm knows you read them."
                )

        top_hashtags = ocr_analysis.get("top_hashtags", [])
        if len(top_hashtags) >= 3:
            tag_str = ", ".join(h["tag"] for h in top_hashtags[:5])
            items.append(
                f"Hashtags detected in your feed: {tag_str}. "
                "These aren't your hashtags — they're the content creators' targeting labels "
                "that the algorithm matched to your profile."
            )

    # Audio fingerprint-derived narrative items
    audio_analysis = profile.get("audio_analysis")
    if audio_analysis:
        reuse_rate = audio_analysis.get("audio_reuse_rate", 0)
        total_fp = audio_analysis.get("total_fingerprinted", 0)

        if reuse_rate > 0.3 and total_fp > 0:
            items.append(
                f"{reuse_rate*100:.0f}% of your feed reuses the same audio across multiple reels. "
                "The algorithm is feeding you trending sounds it knows you'll engage with — "
                "audio hooks designed to keep you scrolling."
            )

        top_tracks = audio_analysis.get("top_tracks", [])
        if top_tracks:
            track_str = ", ".join(t["track"] for t in top_tracks[:5])
            items.append(
                f"Top tracks in your feed: {track_str}. "
                "The algorithm knows which sounds keep you watching."
            )

        top_artists = audio_analysis.get("top_artists", [])
        for artist_info in top_artists[:1]:
            if artist_info.get("count", 0) >= 3:
                items.append(
                    f"Artist '{artist_info['artist']}' appears in {artist_info['count']} reels — "
                    "this artist is linked to your engagement profile. "
                    "The algorithm will keep surfacing them."
                )

    # Engagement OCR-derived narrative items
    engagement_ocr = profile.get("engagement_ocr_analysis")
    if engagement_ocr:
        coverage = engagement_ocr.get("engagement_data_coverage", 0)
        virality = engagement_ocr.get("feed_virality_score", 0)

        if coverage >= 0.3:
            if virality > 3.5:
                items.append(
                    f"Your feed skews toward viral/high-engagement content "
                    f"(virality score: {virality:.1f}/5.0). "
                    "The algorithm is optimizing for engagement over relevance — "
                    "showing you what gets reactions, not what's good."
                )

            # Category-tier outliers
            crossref = engagement_ocr.get("category_tier_crossref", {})
            for cat, info in crossref.items():
                if info.get("avg_tier_score", 0) > 3.5 and info.get("count", 0) >= 5:
                    tier_label = info.get("avg_tier_label", "large")
                    items.append(
                        f"'{cat}' content in your feed averages '{tier_label}' tier — "
                        "the algorithm is serving you outrage bait / viral content in this category."
                    )

    # Ad detection-derived narrative items
    ad_analysis = profile.get("ad_analysis")
    if ad_analysis:
        ad_pct = ad_analysis.get("ad_percentage", 0)
        if ad_pct > 5:
            items.append(
                f"{ad_pct:.0f}% of your feed is paid advertising. "
                "The platform is monetizing your attention profile."
            )

        concentration = ad_analysis.get("ad_category_concentration", 0)
        if concentration > 0.3 and ad_analysis.get("ads_found", 0) >= 5:
            top_ad_cats = list(ad_analysis.get("ad_categories", {}).keys())[:2]
            if top_ad_cats:
                items.append(
                    f"Ads in your feed concentrate on {', '.join(top_ad_cats)} "
                    f"(HHI: {concentration:.2f}). "
                    "Advertisers have a specific model of what you'll buy."
                )

        # The gap: organic interests vs ad targeting
        organic_cats = list(ad_analysis.get("organic_categories", {}).keys())[:3]
        ad_cats = list(ad_analysis.get("ad_categories", {}).keys())[:3]
        organic_cats = [c for c in organic_cats if c != "unknown"]
        if organic_cats and ad_cats and set(organic_cats[:2]) != set(ad_cats[:2]):
            items.append(
                f"The algorithm thinks you're interested in {', '.join(organic_cats)}. "
                f"Advertisers think you'll buy {', '.join(ad_cats)}. "
                "These are two different models of you."
            )

        # Brand stalking
        top_brands = ad_analysis.get("top_brands", [])
        repeat_brands = [b for b in top_brands if b.get("count", 0) >= 3]
        if repeat_brands:
            brand_str = ", ".join(b["brand"] for b in repeat_brands[:3])
            items.append(
                f"Brands repeatedly targeting you: {brand_str}. "
                "They've purchased access to your attention profile."
            )

    # Aesthetic-derived narrative items
    aesthetic_analysis = profile.get("aesthetic_analysis")
    if aesthetic_analysis:
        total_valid = aesthetic_analysis.get("total_valid", 0)
        if total_valid >= 10:
            diversity_std = aesthetic_analysis.get("aesthetic_diversity_std", 0)
            avg_diversity = aesthetic_analysis.get("avg_color_diversity", 0)
            temp_dist = aesthetic_analysis.get("temperature_distribution", {})
            dominant_temp = max(temp_dist, key=temp_dist.get) if temp_dist else "neutral"
            dominant_temp_pct = round(temp_dist.get(dominant_temp, 0) * 100)

            if diversity_std < 0.08 and avg_diversity < 0.3:
                items.append(
                    f"Your feed has a locked-in visual aesthetic — low color diversity "
                    f"({avg_diversity:.2f}) with very little variation. "
                    "The algorithm has found a narrow visual style that keeps you watching."
                )
            elif avg_diversity > 0.5:
                items.append(
                    f"Your feed is visually diverse (diversity: {avg_diversity:.2f}). "
                    "The algorithm hasn't locked you into a single aesthetic yet — "
                    "or it's still probing your visual preferences."
                )

            if dominant_temp_pct > 60:
                items.append(
                    f"{dominant_temp_pct}% of your feed uses {dominant_temp} tones. "
                    "Color temperature influences mood — the algorithm has found "
                    "the visual temperature that keeps you scrolling."
                )

            # Category-aesthetic outlier
            crossref = aesthetic_analysis.get("category_aesthetic_crossref", {})
            for cat, info in crossref.items():
                if info.get("count", 0) >= 5 and info.get("avg_brightness", 0.5) < 0.3:
                    items.append(
                        f"'{cat}' content in your feed is visually dark "
                        f"(brightness: {info['avg_brightness']:.2f}). "
                        "Dark aesthetics signal mood manipulation — the algorithm "
                        "is setting a visual atmosphere for this category."
                    )

    # Audio mood-derived narrative items
    audio_mood_analysis = profile.get("audio_mood_analysis")
    if audio_mood_analysis:
        mood_hhi = audio_mood_analysis.get("mood_concentration_hhi", 0)
        avg_energy = audio_mood_analysis.get("avg_feed_energy", 0)
        mood_dist = audio_mood_analysis.get("mood_distribution", {})
        total_analyzed = audio_mood_analysis.get("total_analyzed", 0)

        if total_analyzed >= 10:
            if mood_hhi > 0.3:
                top_mood = max(mood_dist, key=mood_dist.get) if mood_dist else "neutral"
                top_pct = round(mood_dist.get(top_mood, 0) * 100)
                items.append(
                    f"Your feed's audio mood is {top_pct}% '{top_mood}' "
                    f"(concentration HHI: {mood_hhi:.2f}). "
                    "The algorithm has a strong model of what your feed should SOUND like."
                )

            # Energy by hour patterns
            energy_by_hour = audio_mood_analysis.get("energy_by_hour", {})
            if energy_by_hour:
                late_hours = [energy_by_hour.get(str(h)) for h in range(23, 24)]
                late_hours += [energy_by_hour.get(str(h)) for h in range(0, 4)]
                late_hours = [e for e in late_hours if e is not None]
                if late_hours and np.mean(late_hours) < 0.3:
                    items.append(
                        f"Your late-night feed shifts to low-energy audio "
                        f"(avg energy: {np.mean(late_hours):.2f}). "
                        "The algorithm adapts to your emotional state by time of day — "
                        "melancholic sounds when you're most vulnerable."
                    )

            if avg_energy > 0.6:
                items.append(
                    f"Your feed runs hot — average audio energy {avg_energy:.2f}/1.0. "
                    "High-energy audio keeps dopamine flowing. "
                    "The algorithm knows this keeps you scrolling."
                )

    if not items:
        items.append(
            "Not enough data yet for deep inferences. "
            "Record more sessions to see what the algorithm sees."
        )

    return {
        "note": "Things the algorithm infers that you might not say about yourself",
        "items": items,
    }


def _assess_vulnerabilities(reels: list[dict], profile: dict) -> dict:
    """Assess your algorithmic vulnerabilities — what the platform can exploit."""
    vulns = []

    basic = profile.get("engagement_patterns", {})
    temporal = profile.get("temporal_patterns", {})

    # Attention vulnerability: long sessions
    total_reels = len(reels)
    total_time = sum(r.get("duration_viewed_sec", 0) or 0 for r in reels)
    if total_time > 600:  # 10 minutes
        vulns.append({
            "type": "attention_capture",
            "severity": "high" if total_time > 1200 else "medium",
            "description": (
                f"You watched {total_reels} reels over {total_time/60:.0f} minutes in this session. "
                f"The algorithm successfully held your attention."
            ),
        })

    # Emotional vulnerability: engagement spikes on certain moods
    engagement = profile.get("engagement_analysis", {})
    dwell_by_mood = engagement.get("avg_dwell_by_mood", {})
    if dwell_by_mood:
        avg_overall = basic.get("avg_dwell_sec", 5)
        for mood, avg in dwell_by_mood.items():
            if avg > avg_overall * 1.5 and mood != "unknown":
                vulns.append({
                    "type": "emotional_trigger",
                    "severity": "medium",
                    "description": (
                        f"'{mood}' content holds you {avg:.1f}s vs your {avg_overall:.1f}s average. "
                        f"This is an emotional trigger the algorithm can exploit."
                    ),
                })

    # Predictability vulnerability
    categories = profile.get("primary_categories", [])
    if categories and categories[0].get("weight", 0) > 0.3:
        vulns.append({
            "type": "predictability",
            "severity": "high",
            "description": (
                f"Your top category is {categories[0]['weight']*100:.0f}% of your engagement. "
                "You are highly predictable. The algorithm barely has to try."
            ),
        })

    # Late-night vulnerability
    peak = basic.get("peak_hours", [])
    if any(h >= 23 or h <= 3 for h in peak):
        vulns.append({
            "type": "temporal_exploitation",
            "severity": "medium",
            "description": (
                "Your peak scroll time is late night when willpower and attention quality are lowest. "
                "The algorithm gets more engagement per reel during these hours."
            ),
        })

    return {
        "vulnerabilities": vulns,
        "total_vulnerabilities": len(vulns),
    }


def _analyze_transcripts(transcripts: list[dict]) -> dict:
    """Analyze transcript data across all reels.

    Returns audio type breakdown, language distribution, TF-IDF topics,
    and word count statistics.
    """
    if not transcripts:
        return {}

    # Audio type breakdown
    audio_types = Counter(t.get("audio_type", "silence") for t in transcripts)
    total = len(transcripts) or 1
    audio_type_breakdown = {
        k: round(v / total * 100, 1) for k, v in audio_types.most_common()
    }

    # Language distribution
    languages = Counter(
        t.get("detected_language", "unknown")
        for t in transcripts
        if t.get("detected_language")
    )
    language_distribution = dict(languages.most_common(5))

    # Word count stats
    word_counts = [t.get("word_count", 0) for t in transcripts]
    total_words = sum(word_counts)
    word_count_stats = {
        "total_words": total_words,
        "avg_per_reel": round(np.mean(word_counts), 1) if word_counts else 0,
        "max_per_reel": max(word_counts) if word_counts else 0,
        "reels_with_speech": sum(1 for w in word_counts if w > 0),
    }

    # TF-IDF topic extraction
    speech_texts = [t.get("transcript_text", "") for t in transcripts if t.get("word_count", 0) > 0]
    top_terms = []
    per_reel_terms = []

    if speech_texts:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(
                max_features=200,
                ngram_range=(1, 2),
                stop_words="english",
                min_df=1,
                max_df=0.95,
            )
            tfidf_matrix = vectorizer.fit_transform(speech_texts)
            feature_names = vectorizer.get_feature_names_out()

            # Global top terms
            avg_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
            top_indices = avg_scores.argsort()[-20:][::-1]
            top_terms = [
                {"term": feature_names[i], "score": round(float(avg_scores[i]), 4)}
                for i in top_indices if avg_scores[i] > 0
            ]

            # Per-reel top terms (top 5 for each)
            for doc_idx in range(min(len(speech_texts), tfidf_matrix.shape[0])):
                doc_scores = np.asarray(tfidf_matrix[doc_idx].todense()).flatten()
                doc_top = doc_scores.argsort()[-5:][::-1]
                reel_terms = [
                    feature_names[i] for i in doc_top if doc_scores[i] > 0
                ]
                per_reel_terms.append(reel_terms)
        except Exception:
            pass

    return {
        "audio_type_breakdown": audio_type_breakdown,
        "language_distribution": language_distribution,
        "word_count_stats": word_count_stats,
        "top_terms": top_terms,
        "per_reel_top_terms": per_reel_terms,
        "total_reels_transcribed": len(transcripts),
    }


def _analyze_ocr_text(ocr_results: list[dict]) -> dict:
    """Analyze OCR-extracted text across all reels.

    Returns text density stats, hashtag aggregation, TF-IDF topics,
    and text-heavy reel identification.
    """
    if not ocr_results:
        return {}

    # Text density stats
    densities = [r.get("text_density", 0.0) for r in ocr_results]
    text_heavy_count = sum(1 for d in densities if d > 0.6)
    with_text_count = sum(1 for r in ocr_results if r.get("combined_text", "").strip())

    density_stats = {
        "avg_density": round(float(np.mean(densities)), 3) if densities else 0,
        "max_density": round(float(max(densities)), 3) if densities else 0,
        "text_heavy_reels": text_heavy_count,
        "reels_with_text": with_text_count,
        "total_reels_scanned": len(ocr_results),
    }

    # Hashtag aggregation
    all_hashtags = []
    for r in ocr_results:
        raw = r.get("hashtags_extracted", "")
        if raw:
            all_hashtags.extend(tag.strip() for tag in raw.split(",") if tag.strip())

    hashtag_counts = Counter(all_hashtags)
    top_hashtags = [
        {"tag": tag, "count": count}
        for tag, count in hashtag_counts.most_common(20)
    ]

    # TF-IDF topic extraction from OCR text
    ocr_texts = [r.get("combined_text", "") for r in ocr_results if r.get("combined_text", "").strip()]
    top_terms = []

    if ocr_texts:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(
                max_features=200,
                ngram_range=(1, 2),
                stop_words="english",
                min_df=1,
                max_df=0.95,
            )
            tfidf_matrix = vectorizer.fit_transform(ocr_texts)
            feature_names = vectorizer.get_feature_names_out()

            # Global top terms
            avg_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
            top_indices = avg_scores.argsort()[-20:][::-1]
            top_terms = [
                {"term": feature_names[i], "score": round(float(avg_scores[i]), 4)}
                for i in top_indices if avg_scores[i] > 0
            ]
        except Exception:
            pass

    # Text-heavy reel topics (density > 0.6 — these reels are text-driven)
    text_heavy_texts = [
        r.get("combined_text", "")
        for r in ocr_results
        if r.get("text_density", 0) > 0.6 and r.get("combined_text", "").strip()
    ]
    text_heavy_terms = []
    if text_heavy_texts:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            v = TfidfVectorizer(
                max_features=100, ngram_range=(1, 2),
                stop_words="english", min_df=1, max_df=0.95,
            )
            m = v.fit_transform(text_heavy_texts)
            names = v.get_feature_names_out()
            scores = np.asarray(m.mean(axis=0)).flatten()
            top_idx = scores.argsort()[-10:][::-1]
            text_heavy_terms = [
                {"term": names[i], "score": round(float(scores[i]), 4)}
                for i in top_idx if scores[i] > 0
            ]
        except Exception:
            pass

    return {
        "density_stats": density_stats,
        "top_hashtags": top_hashtags,
        "top_terms": top_terms,
        "text_heavy_terms": text_heavy_terms,
        "total_reels_with_ocr": len(ocr_results),
    }


def _analyze_audio(audio_results: list[dict]) -> dict:
    """Analyze audio fingerprint data across all reels.

    Returns reuse rate, cluster counts, top tracks and artists.
    """
    if not audio_results:
        return {}

    fp_rows = [r for r in audio_results if r.get("fingerprint")]
    shazam_rows = [r for r in audio_results if r.get("shazam_track")]

    total_fingerprinted = len(fp_rows)

    # Cluster analysis — count reels that share a cluster with at least 1 other reel
    cluster_counts = Counter(r.get("cluster_id") for r in fp_rows if r.get("cluster_id") is not None)
    multi_clusters = {cid: count for cid, count in cluster_counts.items() if count > 1}
    reuse_reels = sum(multi_clusters.values())
    audio_reuse_rate = reuse_reels / total_fingerprinted if total_fingerprinted > 0 else 0.0

    # Top tracks and artists from Shazam
    track_counts = Counter()
    artist_counts = Counter()
    for r in shazam_rows:
        st = r.get("shazam_track", {})
        if st.get("title"):
            track_counts[st["title"]] += 1
        if st.get("artist"):
            artist_counts[st["artist"]] += 1

    top_tracks = [{"track": t, "count": c} for t, c in track_counts.most_common(10)]
    top_artists = [{"artist": a, "count": c} for a, c in artist_counts.most_common(10)]

    return {
        "total_fingerprinted": total_fingerprinted,
        "total_identified": len(shazam_rows),
        "audio_reuse_rate": round(audio_reuse_rate, 3),
        "reuse_clusters": len(multi_clusters),
        "reuse_reels": reuse_reels,
        "top_tracks": top_tracks,
        "top_artists": top_artists,
    }


def _analyze_engagement_ocr(engagement_rows: list[dict], reels: list[dict]) -> dict:
    """Analyze engagement OCR data across all reels.

    Returns tier distribution, feed virality score, data coverage,
    and category-tier cross-reference.
    """
    from mirror.enrich.engagement_ocr import TIER_SCORES

    if not engagement_rows:
        return {}

    # Tier distribution
    tier_counter = Counter(r.get("engagement_tier", "unknown") for r in engagement_rows)
    total = len(engagement_rows) or 1
    tier_distribution = {
        tier: round(count / total, 3)
        for tier, count in tier_counter.most_common()
    }

    # Feed virality score (mean of known tiers)
    known_rows = [r for r in engagement_rows if r.get("engagement_tier") not in ("unknown", None)]
    if known_rows:
        scores = [TIER_SCORES.get(r["engagement_tier"], 0) for r in known_rows]
        feed_virality_score = round(sum(scores) / len(scores), 2)
    else:
        feed_virality_score = 0.0

    # Data coverage
    with_count = sum(1 for r in engagement_rows if r.get("like_count") is not None)
    engagement_data_coverage = round(with_count / total, 3)

    # Category-tier cross-reference
    # Build reel_id -> engagement_tier lookup
    engagement_lookup = {}
    for row in engagement_rows:
        rid = row.get("reel_id")
        if rid:
            engagement_lookup[rid] = row

    # Group reels by content_type, compute mean tier score per category
    category_tiers = defaultdict(list)
    for reel in reels:
        rid = reel.get("id")
        eng = engagement_lookup.get(rid)
        if not eng or eng.get("engagement_tier") in ("unknown", None):
            continue
        tags = reel.get("corrected_tags") or reel.get("raw_tags") or {}
        if isinstance(tags, str):
            tags = json.loads(tags)
        content_type = tags.get("content_type", "unknown")
        tier_score = TIER_SCORES.get(eng["engagement_tier"], 0)
        category_tiers[content_type].append(tier_score)

    # Build top 10 categories by count
    tier_labels = {v: k for k, v in TIER_SCORES.items()}
    category_tier_crossref = {}
    sorted_cats = sorted(category_tiers.items(), key=lambda x: -len(x[1]))
    for cat, scores in sorted_cats[:10]:
        avg = round(sum(scores) / len(scores), 2)
        # Find closest tier label
        closest = min(TIER_SCORES.values(), key=lambda s: abs(s - avg))
        category_tier_crossref[cat] = {
            "avg_tier_score": avg,
            "avg_tier_label": tier_labels.get(closest, "unknown"),
            "count": len(scores),
        }

    return {
        "tier_distribution": tier_distribution,
        "feed_virality_score": feed_virality_score,
        "engagement_data_coverage": engagement_data_coverage,
        "category_tier_crossref": category_tier_crossref,
        "total_engagement_rows": len(engagement_rows),
    }


def _analyze_ads(ad_rows: list[dict], reels: list[dict]) -> dict:
    """Analyze ad detection data: organic vs ad category split.

    Returns organic_categories, ad_categories, ad_percentage,
    ad_category_concentration (HHI), and brand info.
    """
    if not ad_rows:
        return {}

    # Build reel_id -> ad lookup
    ad_lookup = {}
    for row in ad_rows:
        rid = row.get("reel_id")
        if rid:
            ad_lookup[rid] = row

    # Separate organic vs sponsored reels
    organic_counts = Counter()
    ad_cat_counts = Counter()
    brand_counts = Counter()
    ad_type_counts = Counter()

    total_scanned = len(ad_rows)
    ads_found = 0

    for reel in reels:
        rid = reel.get("id")
        ad = ad_lookup.get(rid)

        tags = reel.get("corrected_tags") or reel.get("raw_tags") or {}
        if isinstance(tags, str):
            tags = json.loads(tags)
        content_type = tags.get("content_type", "unknown")

        if ad and ad.get("is_sponsored"):
            ads_found += 1
            cat = ad.get("ad_category") or "other"
            ad_cat_counts[cat] += 1
            ad_type_counts[ad.get("ad_type", "sponsored")] += 1
            brand = ad.get("ad_brand")
            if brand:
                brand_counts[brand] += 1
        else:
            organic_counts[content_type] += 1

    # Normalize organic categories
    total_organic = sum(organic_counts.values()) or 1
    organic_categories = {
        k: round(v / total_organic, 3)
        for k, v in organic_counts.most_common(15)
    }

    # Normalize ad categories
    total_ads = sum(ad_cat_counts.values()) or 1
    ad_categories = {
        k: round(v / total_ads, 3)
        for k, v in ad_cat_counts.most_common(15)
    }

    # Ad percentage
    ad_percentage = round(ads_found / total_scanned * 100, 1) if total_scanned else 0.0

    # Ad category concentration (HHI)
    ad_shares = [v / total_ads for v in ad_cat_counts.values()] if ad_cat_counts else []
    ad_category_concentration = round(sum(s ** 2 for s in ad_shares), 3) if ad_shares else 0.0

    # Top brands
    top_brands = [
        {"brand": b, "count": c} for b, c in brand_counts.most_common(10)
    ]

    return {
        "organic_categories": organic_categories,
        "ad_categories": ad_categories,
        "ad_percentage": ad_percentage,
        "ad_category_concentration": ad_category_concentration,
        "ads_found": ads_found,
        "total_scanned": total_scanned,
        "ad_type_breakdown": dict(ad_type_counts),
        "top_brands": top_brands,
    }


def _analyze_aesthetics(aesthetic_rows: list[dict], reels: list[dict]) -> dict:
    """Analyze aesthetic data: color palette, temperature, diversity, clusters.

    Returns top_feed_colors, temperature_distribution, average metrics,
    aesthetic_diversity_score, category_aesthetic_crossref, cluster info.
    """
    from mirror.enrich.color_utils import name_color

    if not aesthetic_rows:
        return {}

    # Filter valid rows only for metrics
    valid_rows = [r for r in aesthetic_rows if r.get("aesthetic_valid")]

    # Top feed colors — count dominant_colors across all valid reels
    color_counter = Counter()
    for row in valid_rows:
        colors = row.get("dominant_colors")
        if colors:
            # Only count the top 2 dominant colors per reel
            for c in colors[:2]:
                named = name_color(c)
                color_counter[named] += 1

    total_valid = len(valid_rows) or 1
    top_feed_colors = [
        {"color": c, "count": n, "pct": round(n / total_valid, 3)}
        for c, n in color_counter.most_common(10)
    ]

    # Temperature distribution
    temp_counter = Counter()
    for row in valid_rows:
        temp = row.get("color_temperature", "neutral")
        temp_counter[temp] += 1
    temperature_distribution = {
        t: round(c / total_valid, 3)
        for t, c in temp_counter.most_common()
    }

    # Average metrics
    brightness_vals = [r["brightness"] for r in valid_rows if r.get("brightness") is not None]
    saturation_vals = [r["saturation"] for r in valid_rows if r.get("saturation") is not None]
    contrast_vals = [r["contrast"] for r in valid_rows if r.get("contrast") is not None]
    diversity_vals = [r["color_diversity"] for r in valid_rows if r.get("color_diversity") is not None]

    avg_brightness = round(float(np.mean(brightness_vals)), 3) if brightness_vals else 0.5
    avg_saturation = round(float(np.mean(saturation_vals)), 3) if saturation_vals else 0.5
    avg_contrast = round(float(np.mean(contrast_vals)), 3) if contrast_vals else 0.0
    avg_diversity = round(float(np.mean(diversity_vals)), 3) if diversity_vals else 0.0

    # Aesthetic diversity score: std of diversity values (0 = uniform, higher = varied)
    diversity_std = round(float(np.std(diversity_vals)), 3) if len(diversity_vals) >= 2 else 0.0

    # Category × aesthetic crossref
    reel_lookup = {}
    for reel in reels:
        reel_lookup[reel.get("id")] = reel

    cat_temps = defaultdict(list)
    cat_brightness = defaultdict(list)
    for row in valid_rows:
        reel = reel_lookup.get(row.get("reel_id"))
        if not reel:
            continue
        tags = reel.get("corrected_tags") or reel.get("raw_tags") or {}
        if isinstance(tags, str):
            tags = json.loads(tags)
        content_type = tags.get("content_type", "unknown")
        cat_temps[content_type].append(row.get("color_temperature", "neutral"))
        if row.get("brightness") is not None:
            cat_brightness[content_type].append(row["brightness"])

    category_aesthetic_crossref = {}
    for cat in sorted(cat_temps.keys(), key=lambda c: -len(cat_temps[c]))[:10]:
        temps = cat_temps[cat]
        temp_mode = Counter(temps).most_common(1)[0][0]
        avg_b = round(float(np.mean(cat_brightness[cat])), 3) if cat_brightness[cat] else 0.5
        category_aesthetic_crossref[cat] = {
            "count": len(temps),
            "dominant_temperature": temp_mode,
            "avg_brightness": avg_b,
        }

    # Cluster summary
    cluster_counter = Counter()
    for row in valid_rows:
        cid = row.get("aesthetic_cluster_id")
        if cid is not None:
            cluster_counter[cid] += 1
    n_clusters = len(cluster_counter)

    return {
        "top_feed_colors": top_feed_colors,
        "temperature_distribution": temperature_distribution,
        "avg_brightness": avg_brightness,
        "avg_saturation": avg_saturation,
        "avg_contrast": avg_contrast,
        "avg_color_diversity": avg_diversity,
        "aesthetic_diversity_std": diversity_std,
        "total_analyzed": len(aesthetic_rows),
        "total_valid": len(valid_rows),
        "n_clusters": n_clusters,
        "category_aesthetic_crossref": category_aesthetic_crossref,
    }


def _analyze_audio_mood(audio_mood_rows: list[dict], reels: list[dict]) -> dict:
    """Analyze audio mood data: type/mood distributions, energy patterns.

    Returns audio_type_distribution, mood_distribution, avg_feed_energy,
    avg_feed_tempo, energy_by_hour, mood_concentration_hhi.
    """
    from datetime import datetime as dt

    if not audio_mood_rows:
        return {}

    total = len(audio_mood_rows) or 1

    # Audio type distribution
    type_counter = Counter()
    for row in audio_mood_rows:
        type_counter[row.get("audio_type", "unknown")] += 1
    audio_type_distribution = {
        t: round(c / total, 3) for t, c in type_counter.most_common()
    }

    # Mood distribution
    mood_counter = Counter()
    for row in audio_mood_rows:
        mood_counter[row.get("mood_label", "neutral")] += 1
    mood_distribution = {
        m: round(c / total, 3) for m, c in mood_counter.most_common()
    }

    # Average feed energy
    energies = [r.get("energy", 0) for r in audio_mood_rows if r.get("energy") is not None]
    avg_feed_energy = round(float(np.mean(energies)), 3) if energies else 0.0

    # Average feed tempo (confident only)
    confident_tempos = [
        r["tempo_bpm"] for r in audio_mood_rows
        if r.get("tempo_confident") and r.get("tempo_bpm") is not None
    ]
    avg_feed_tempo = round(float(np.mean(confident_tempos)), 1) if confident_tempos else None

    # Energy by hour-of-day
    # Approximate reel time from session_date + timestamp offset
    reel_lookup = {}
    for reel in reels:
        reel_lookup[reel.get("id")] = reel

    hour_energies = defaultdict(list)
    for row in audio_mood_rows:
        if row.get("energy") is None:
            continue
        session_date_str = row.get("session_date", "")
        # Use timestamp from reels table (seconds into video)
        timestamp = row.get("timestamp") or 0
        reel = reel_lookup.get(row.get("reel_id"))
        if reel:
            timestamp = reel.get("timestamp") or timestamp
        # Coerce to float
        try:
            timestamp = float(timestamp)
        except (ValueError, TypeError):
            timestamp = 0

        try:
            # Parse session date and add reel offset to get approximate hour
            if session_date_str:
                base_dt = dt.fromisoformat(session_date_str.replace("Z", "+00:00"))
                from datetime import timedelta
                reel_dt = base_dt + timedelta(seconds=timestamp)
                hour = reel_dt.hour
                hour_energies[hour].append(row["energy"])
        except (ValueError, TypeError):
            pass

    energy_by_hour = {}
    if hour_energies:
        for h in range(24):
            vals = hour_energies.get(h, [])
            if vals:
                energy_by_hour[str(h)] = round(float(np.mean(vals)), 3)

    # Mood concentration (HHI)
    mood_shares = [c / total for c in mood_counter.values()]
    mood_concentration_hhi = round(sum(s ** 2 for s in mood_shares), 3)

    return {
        "audio_type_distribution": audio_type_distribution,
        "mood_distribution": mood_distribution,
        "avg_feed_energy": avg_feed_energy,
        "avg_feed_tempo": avg_feed_tempo,
        "confident_tempo_count": len(confident_tempos),
        "energy_by_hour": energy_by_hour,
        "mood_concentration_hhi": mood_concentration_hhi,
        "total_analyzed": total,
    }


def _fuse_embeddings(reels: list[dict], transcripts: list[dict],
                     ocr_results: list[dict] = None) -> np.ndarray | None:
    """Fuse CLIP visual embeddings with transcript and OCR text embeddings.

    For each reel with a CLIP embedding, concatenate available vectors:
    - CLIP only (512-dim): no text data available → pad to full width with zeros
    - CLIP + transcript (512 + 384 = 896-dim): no OCR
    - CLIP + OCR (512 + 384 = 896-dim): no transcript → pad transcript slot with zeros
    - CLIP + transcript + OCR (512 + 384 + 384 = 1280-dim): full fusion

    All vectors are L2-normalized before concatenation. Missing modalities
    are zero-padded so all output vectors have the same dimensionality.

    Returns:
        numpy array of shape (N, D) or None if insufficient data.
        D depends on which modalities are present across any reel.
    """
    # Build reel_id -> transcript embedding lookup
    transcript_lookup = {}
    for t in (transcripts or []):
        rid = t.get("reel_id")
        emb = t.get("transcript_embedding")
        if rid and emb:
            transcript_lookup[rid] = np.array(emb, dtype=np.float32)

    # Build reel_id -> OCR embedding lookup
    ocr_lookup = {}
    for o in (ocr_results or []):
        rid = o.get("reel_id")
        emb = o.get("ocr_embedding")
        if rid and emb:
            ocr_lookup[rid] = np.array(emb, dtype=np.float32)

    # Determine dimensionality: include transcript slot if any transcripts exist,
    # include OCR slot if any OCR results exist
    has_transcripts = bool(transcript_lookup)
    has_ocr = bool(ocr_lookup)

    fused = []
    for reel in reels:
        clip_emb = reel.get("embedding")
        if not clip_emb:
            continue

        clip_vec = np.array(clip_emb, dtype=np.float32)
        # L2-normalize CLIP
        clip_norm = np.linalg.norm(clip_vec)
        if clip_norm > 0:
            clip_vec = clip_vec / clip_norm

        parts = [clip_vec]
        reel_id = reel.get("id")

        # Transcript embedding (384-dim) or zero-pad
        if has_transcripts:
            text_vec = transcript_lookup.get(reel_id)
            if text_vec is not None:
                text_norm = np.linalg.norm(text_vec)
                if text_norm > 0:
                    text_vec = text_vec / text_norm
            else:
                text_vec = np.zeros(384, dtype=np.float32)
            parts.append(text_vec)

        # OCR embedding (384-dim) or zero-pad
        if has_ocr:
            ocr_vec = ocr_lookup.get(reel_id)
            if ocr_vec is not None:
                ocr_norm = np.linalg.norm(ocr_vec)
                if ocr_norm > 0:
                    ocr_vec = ocr_vec / ocr_norm
            else:
                ocr_vec = np.zeros(384, dtype=np.float32)
            parts.append(ocr_vec)

        fused.append(np.concatenate(parts))

    if not fused:
        return None

    return np.array(fused)


def _compute_coherence_score(profile: dict) -> float:
    """Coherence = how predictable you are. Higher = more mapped.

    Multi-dimensional weighted average across available data:
      content categories (0.40), audio mood (0.20),
      aesthetic (0.20), audio reuse (0.20).
    Missing dimensions redistribute weight proportionally.
    """
    dimensions = {}

    # Content category coherence (HHI)
    categories = profile.get("primary_categories", [])
    if categories:
        weights = [c.get("weight", 0) for c in categories]
        total = sum(weights) or 1.0
        shares = [w / total for w in weights]
        hhi = sum(s ** 2 for s in shares)
        n = len(shares)
        min_hhi = 1.0 / n if n > 0 else 0
        if 1.0 - min_hhi > 0:
            content_score = (hhi - min_hhi) / (1.0 - min_hhi)
        else:
            content_score = 0.5
        dimensions["content"] = (content_score, 0.40)

    # Audio mood coherence (HHI on mood distribution)
    audio_mood = profile.get("audio_mood_analysis", {})
    if audio_mood and audio_mood.get("total_analyzed", 0) > 0:
        mood_hhi = audio_mood.get("mood_concentration_hhi", 0)
        dimensions["audio_mood"] = (mood_hhi, 0.20)

    # Aesthetic coherence (1 - diversity = coherence)
    aesthetic = profile.get("aesthetic_analysis", {})
    if aesthetic and aesthetic.get("total_valid", 0) > 0:
        diversity = aesthetic.get("avg_color_diversity", 0.5)
        dimensions["aesthetic"] = (1.0 - diversity, 0.20)

    # Audio reuse coherence
    audio = profile.get("audio_analysis", {})
    if audio and audio.get("total_fingerprinted", 0) > 0:
        audio_reuse_rate = audio.get("audio_reuse_rate", 0)
        dimensions["audio_reuse"] = (audio_reuse_rate, 0.20)

    if not dimensions:
        return 0.0

    # Redistribute weights proportionally for available dimensions
    total_weight = sum(w for _, w in dimensions.values())
    if total_weight <= 0:
        return 0.0

    coherence = sum(
        score * (weight / total_weight) for score, weight in dimensions.values()
    )

    # Scale to 0-100
    return round(min(100, max(0, coherence * 100)), 1)
