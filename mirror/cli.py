"""
Mirror CLI — Counter-Ontology Mirror command line interface.

Know what the algorithm thinks of you. Then destroy it.

Usage:
    mirror ingest video session_recording.mp4
    mirror ingest youtube ~/Downloads/Takeout/
    mirror ingest instagram ~/Downloads/instagram/
    mirror ingest music ~/Downloads/apple_music/
    mirror analyze sessions
    mirror analyze profile
    mirror analyze compare user1 user2
    mirror setup participant
    mirror audit
    mirror wipe
    mirror dashboard
"""

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

# Windows consoles default to cp1252, which cannot encode characters Rich
# prints (check marks, arrows, box drawing). Force UTF-8 before any output.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

console = Console()

# Resolve data directory relative to project root
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


@click.group()
@click.version_option(version="0.1.0", prog_name="mirror")
def cli():
    """Counter-Ontology Mirror — Map your algorithmic citizenship. Then destroy it."""
    pass


# --- INGEST commands ---

@cli.group()
def ingest():
    """Ingest data from various sources."""
    pass


@ingest.command("video")
@click.argument("video_path", type=click.Path(exists=True))
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--date", default=None, help="Session date (ISO format)")
@click.option("--threshold", default=30.0, help="Scene change detection threshold")
@click.option("--no-thumbnails", is_flag=True, help="Skip saving thumbnails")
@click.option("--no-embeddings", is_flag=True, help="Skip CLIP embeddings (faster)")
@click.option("--encrypted", is_flag=True, help="Input is encrypted (requires private key)")
@click.option("--key", default=None, type=click.Path(), help="Path to private key (for --encrypted)")
@click.option("--transcribe", is_flag=True, help="Also transcribe audio after ingestion")
@click.option("--whisper-model", type=click.Choice(["tiny", "base", "small", "medium", "large-v3"]),
              default="base", help="Whisper model size for transcription")
@click.option("--ocr", "run_ocr", is_flag=True, help="Also run OCR on frames after ingestion")
@click.option("--fingerprint", is_flag=True, help="Also fingerprint audio after ingestion")
@click.option("--engagement-ocr", is_flag=True, help="Also extract engagement metrics after ingestion")
@click.option("--detect-ads", is_flag=True, help="Also detect sponsored content after ingestion")
@click.option("--aesthetics", is_flag=True, help="Also analyze visual aesthetics after ingestion")
@click.option("--audio-mood", is_flag=True, help="Also classify audio mood after ingestion")
@click.option("--enrich-all", is_flag=True, help="Run ALL enrichment features after ingestion")
@click.option("--platform", type=click.Choice(["instagram", "tiktok", "youtube_shorts"]),
              default="instagram", help="Social media platform (for engagement OCR / ad detection regions)")
def ingest_video(video_path, participant, date, threshold, no_thumbnails, no_embeddings,
                 encrypted, key, transcribe, whisper_model, run_ocr, fingerprint,
                 engagement_ocr, detect_ads, aesthetics, audio_mood, enrich_all, platform):
    """Process a screen recording into structured session data."""
    result = None
    if encrypted:
        if not key:
            console.print("[red]--key required for encrypted videos[/red]")
            sys.exit(1)
        from mirror.ingest.video import ingest_encrypted_video
        result = ingest_encrypted_video(
            video_path, key,
            participant_id=participant,
            session_date=date,
            save_thumbnails=not no_thumbnails,
            generate_embeddings=not no_embeddings,
            scene_threshold=threshold,
            data_dir=DATA_DIR,
        )
    else:
        from mirror.ingest.video import ingest_video as _ingest
        result = _ingest(
            video_path,
            participant_id=participant,
            session_date=date,
            save_thumbnails=not no_thumbnails,
            generate_embeddings=not no_embeddings,
            scene_threshold=threshold,
            data_dir=DATA_DIR,
        )

    if not result or not isinstance(result, dict) or not result.get("session_id"):
        return

    session_id = result["session_id"]

    # Map flags to feature names for the orchestrator
    FLAG_TO_FEATURE = {
        "transcribe": "transcribe",
        "run_ocr": "ocr",
        "fingerprint": "audio_id",
        "engagement_ocr": "engagement",
        "detect_ads": "ads",
        "aesthetics": "aesthetics",
        "audio_mood": "audio_mood",
    }

    flags = {
        "transcribe": transcribe, "run_ocr": run_ocr,
        "fingerprint": fingerprint, "engagement_ocr": engagement_ocr,
        "detect_ads": detect_ads, "aesthetics": aesthetics,
        "audio_mood": audio_mood,
    }

    # Collect requested features
    if enrich_all:
        requested = ["all"]
    else:
        requested = [FLAG_TO_FEATURE[k] for k, v in flags.items() if v]

    if not requested:
        return

    # Use orchestrator for shared resource management
    from mirror.enrich import enrich_session
    enrich_session(
        session_id, features=requested, platform=platform,
        data_dir=DATA_DIR, whisper_model=whisper_model,
    )


@ingest.command("browser")
@click.argument("path", type=click.Path(exists=True))
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--no-embeddings", is_flag=True, help="Skip CLIP image and caption embeddings (faster)")
@click.option("--force", is_flag=True, help="Re-ingest a session that was already ingested")
def ingest_browser(path, participant, no_embeddings, force):
    """Ingest a MirrorGlass export: a .zip, an unzipped folder, or a metadata-only .json.

    \b
    The ZIP can be ingested directly; there is no need to unzip it.
        mirror ingest browser mirror_<id>.zip -p me
    """
    from mirror.ingest.browser import ingest_browser_session
    ingest_browser_session(
        Path(path), participant,
        generate_embeddings=not no_embeddings,
        force=force,
        data_dir=DATA_DIR,
    )


@ingest.command("pull")
@click.option("--bucket", required=True, help="Firebase Storage bucket name (e.g. project-id.appspot.com)")
@click.option("--key", default="data/keys/researcher.key", help="Researcher private key (hex-encoded)")
@click.option("--dry-run", is_flag=True, help="List files without downloading")
def ingest_pull(bucket, key, dry_run):
    """Pull encrypted recordings from Firebase, decrypt to data/incoming/.

    Downloads .encrypted files uploaded by MirrorCapture iOS app,
    decrypts them with the researcher's private key, and places the
    resulting .mp4 files in data/incoming/{participant_id}/ ready
    for `mirror ingest batch`.
    """
    from mirror.ingest.pull import pull
    pull(bucket, key, dry_run)


@ingest.command("batch")
@click.argument("incoming_dir", type=click.Path(), required=False, default=None)
@click.option("--manifest", "-m", type=click.Path(exists=True), default=None,
              help="CSV manifest mapping files to participants (columns: file, participant, date, notes)")
@click.option("--threshold", default=30.0, help="Scene change detection threshold")
@click.option("--no-thumbnails", is_flag=True, help="Skip saving thumbnails")
@click.option("--no-embeddings", is_flag=True, help="Skip CLIP embeddings (faster)")
def ingest_batch(incoming_dir, manifest, threshold, no_thumbnails, no_embeddings):
    """Batch ingest recordings from multiple participants.

    \b
    Directory convention (default):
        data/incoming/{participant_id}/{recording}.mp4
        Folder name = participant ID.

    \b
    Manifest CSV (--manifest):
        file,participant,date,notes
        recordings/alice_01.mp4,alice,2026-02-27,evening session
        recordings/bob_01.mp4,bob,2026-02-27,morning scroll

    Both can be used together — manifest overrides directory for shared files.
    Already-processed recordings are automatically skipped.
    """
    from mirror.ingest.video import batch_ingest
    batch_ingest(
        incoming_dir=incoming_dir,
        manifest_path=manifest,
        save_thumbnails=not no_thumbnails,
        generate_embeddings=not no_embeddings,
        scene_threshold=threshold,
        data_dir=DATA_DIR,
    )


@ingest.command("reclassify")
@click.argument("session_dir", type=click.Path(exists=True))
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--date", default=None, help="Session date (ISO format)")
@click.option("--no-embeddings", is_flag=True, help="Skip CLIP embeddings (faster)")
def ingest_reclassify(session_dir, participant, date, no_embeddings):
    """Re-classify saved thumbnails with current CLIP prompts.

    Use when the original video is gone but thumbnails survive in data/frames/.
    Content tags will be accurate; dwell times will be placeholders.
    """
    from mirror.ingest.video import reclassify_from_thumbnails
    reclassify_from_thumbnails(
        session_dir,
        participant_id=participant,
        session_date=date,
        generate_embeddings=not no_embeddings,
        data_dir=DATA_DIR,
    )


@ingest.command("youtube")
@click.argument("takeout_path", type=click.Path(exists=True))
@click.option("--participant", "-p", default="default", help="Participant ID")
def ingest_youtube(takeout_path, participant):
    """Import YouTube watch/search history from Google Takeout."""
    from mirror.ingest.youtube import parse_watch_history
    parse_watch_history(takeout_path, participant_id=participant)


@ingest.command("instagram")
@click.argument("export_path", type=click.Path(exists=True))
@click.option("--participant", "-p", default="default", help="Participant ID")
def ingest_instagram(export_path, participant):
    """Import Instagram data download (likes, saves, follows, searches)."""
    from mirror.ingest.instagram import parse_instagram_export
    parse_instagram_export(export_path, participant_id=participant)


@ingest.command("music")
@click.argument("export_path", type=click.Path(exists=True))
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--platform", type=click.Choice(["apple", "spotify", "auto"]),
              default="auto", help="Music platform")
def ingest_music(export_path, participant, platform):
    """Import music listening history (Apple Music or Spotify)."""
    from mirror.ingest.music import parse_apple_music, parse_spotify

    if platform == "auto":
        # Try to auto-detect
        export = Path(export_path)
        files = list(export.rglob("*"))
        names = [f.name.lower() for f in files]

        if any("spotify" in n or "streaming_history" in n or "endsong" in n for n in names):
            platform = "spotify"
        else:
            platform = "apple"

    if platform == "spotify":
        parse_spotify(export_path, participant_id=participant)
    else:
        parse_apple_music(export_path, participant_id=participant)


# --- ANALYZE commands ---

@cli.group()
def analyze():
    """Run analysis on ingested data."""
    pass


@analyze.command("sessions")
@click.option("--participant", "-p", default="default", help="Participant ID")
def analyze_sessions(participant):
    """Classify and enrich session data."""
    from mirror.analyze.classify import classify_sessions
    classify_sessions(participant_id=participant)


@analyze.command("profile")
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--full", is_flag=True, help="Show full profile (all dimensions)")
def analyze_profile(participant, full):
    """Generate or update your algorithmic profile."""
    from mirror.analyze.profile import generate_profile
    profile = generate_profile(participant_id=participant)

    if not profile or not profile.get("primary_categories"):
        return

    # Coherence score
    coherence = profile.get("coherence_score", 0)
    console.print(f"\n[bold]COHERENCE: {coherence:.0f}%[/bold]", end="")
    if coherence >= 70:
        console.print(" [red](fully mapped)[/red]")
    elif coherence >= 40:
        console.print(" [yellow](partially mapped)[/yellow]")
    else:
        console.print(" [green](hard to read)[/green]")

    # Primary categories
    console.print("\n[bold]CONTENT IDENTITY[/bold]")
    for cat in profile["primary_categories"][:8]:
        bar = "#" * int(cat["weight"] * 60)
        console.print(f"  {cat['label']:20s} {cat['weight']:5.1%} {bar}")

    # Engagement
    ea = profile.get("engagement_analysis", {})
    if ea:
        console.print(f"\n[bold]ENGAGEMENT[/bold]")
        console.print(f"  Total reels:      {ea.get('total_reels', 0)}")
        console.print(f"  Watched (4s+):    {ea.get('watched_4s_plus', 0)}")
        console.print(f"  Skipped (<2s):    {ea.get('skipped_under_2s', 0)}")
        console.print(f"  Lingered (10s+):  {ea.get('lingered_10s_plus', 0)}")

        watch = ea.get("what_you_linger_on", {}).get("content", {})
        if watch:
            console.print(f"\n  [bold]What holds you:[/bold]")
            for k, v in list(watch.items())[:5]:
                console.print(f"    {k:20s} {v:.0f}%")

        skip = ea.get("what_you_skip", {}).get("content", {})
        if skip:
            console.print(f"\n  [bold]What you skip:[/bold]")
            for k, v in list(skip.items())[:5]:
                console.print(f"    {k:20s} {v:.0f}%")

    # Content dimensions (if --full)
    if full:
        bd = profile.get("content_breakdown", {})
        for dim in ["mood", "visual_style", "people", "production", "intent"]:
            data = bd.get(dim, {})
            if data:
                console.print(f"\n  [bold]{dim.upper().replace('_', ' ')}[/bold]")
                for k, v in list(data.items())[:5]:
                    console.print(f"    {k:20s} {v['pct']:5.1f}%")

    # Temporal
    tp = profile.get("temporal_patterns", {})
    if tp:
        console.print(f"\n[bold]TEMPORAL[/bold]")
        decay = tp.get("engagement_decay_pct", 0)
        if decay < 0:
            console.print(f"  Engagement decay:  {abs(decay):.0f}% drop over session")
        elif decay > 0:
            console.print(f"  Engagement ramp:   {decay:.0f}% increase over session")
        streak = tp.get("max_skip_streak", 0)
        if streak > 2:
            console.print(f"  Max skip streak:   {streak} reels in a row")

    # Vulnerabilities
    va = profile.get("vulnerability_assessment", {})
    vulns = va.get("vulnerabilities", [])
    if vulns:
        console.print(f"\n[bold]VULNERABILITIES ({len(vulns)})[/bold]")
        for v in vulns:
            sev = v.get("severity", "?")
            icon = "[red]HIGH[/red]" if sev == "high" else "[yellow]MED[/yellow]"
            console.print(f"  {icon} {v['description']}")

    # Shadow profile
    shadow = profile.get("shadow_profile", {})
    if shadow.get("items"):
        console.print(f"\n[bold red]SHADOW PROFILE[/bold red]")
        console.print("[dim]What the algorithm infers that you might not say about yourself[/dim]")
        for item in shadow["items"]:
            console.print(f"\n  {item}")

    console.print(f"\n[dim]Full profile: data/profiles/user_{participant}.json[/dim]")


@analyze.command("compare")
@click.argument("user1")
@click.argument("user2")
def analyze_compare(user1, user2):
    """Compare algorithmic profiles of two participants."""
    from mirror.analyze.compare import compare_profiles
    compare_profiles(user1, user2)


@analyze.command("coherence")
@click.option("--participant", "-p", default="default", help="Participant ID")
def analyze_coherence(participant):
    """Calculate your coherence score — how well the algorithm knows you."""
    from mirror.analyze.coherence import compute_coherence
    compute_coherence(participant_id=participant)


@analyze.command("audio-reuse")
@click.option("--participant", "-p", default="default", help="Participant ID")
def analyze_audio_reuse(participant):
    """Show audio reuse clusters — which reels share the same sounds.

    \b
    Reads existing fingerprint data from the database. Run
    'mirror enrich audio' first to generate fingerprints.
    """
    from mirror.db.models import get_connection, get_participant_audio
    from collections import Counter

    with get_connection() as conn:
        audio_rows = get_participant_audio(conn, participant)

    if not audio_rows:
        console.print(f"[yellow]No audio data for '{participant}'.[/yellow]")
        console.print("  Run: mirror enrich audio --participant " + participant)
        return

    fp_rows = [r for r in audio_rows if r.get("fingerprint")]
    shazam_rows = [r for r in audio_rows if r.get("shazam_track")]

    console.print(f"\n[bold green]Mirror[/bold green] Audio Reuse Report: {participant}")
    console.print(f"  Fingerprinted reels: {len(fp_rows)}")
    console.print(f"  Songs identified: {len(shazam_rows)}")

    # Cluster analysis
    cluster_counts = Counter(r.get("cluster_id") for r in fp_rows if r.get("cluster_id") is not None)
    multi_clusters = {cid: count for cid, count in cluster_counts.items() if count > 1}

    if multi_clusters:
        table = Table(title="Audio Reuse Clusters", show_header=True)
        table.add_column("Cluster", justify="right")
        table.add_column("Reels", justify="right")
        table.add_column("Sessions", justify="right")
        table.add_column("Best Sim", justify="right")
        table.add_column("Track", style="dim")

        for cid, count in sorted(multi_clusters.items(), key=lambda x: -x[1]):
            cluster_reels = [r for r in fp_rows if r.get("cluster_id") == cid]
            session_ids = set(r.get("session_id") for r in cluster_reels)
            best_sim = max((r.get("best_similarity", 0) for r in cluster_reels), default=0)

            # Check if any reel in cluster has Shazam data
            track_name = "-"
            for r in cluster_reels:
                st = r.get("shazam_track")
                if st:
                    track_name = f"{st.get('artist', '?')} - {st.get('title', '?')}"
                    break

            table.add_row(
                str(cid), str(count), str(len(session_ids)),
                f"{best_sim:.2f}", track_name,
            )

        console.print(table)

        reuse_count = sum(multi_clusters.values())
        reuse_rate = reuse_count / len(fp_rows) * 100 if fp_rows else 0
        console.print(f"\n  Reuse rate: {reuse_rate:.1f}% of fingerprinted reels share audio")
    else:
        console.print("\n  No audio reuse detected across reels.")

    # Top tracks
    if shazam_rows:
        track_counts = Counter()
        artist_counts = Counter()
        for r in shazam_rows:
            st = r.get("shazam_track", {})
            if st.get("title"):
                track_counts[f"{st.get('artist', '?')} - {st['title']}"] += 1
            if st.get("artist"):
                artist_counts[st["artist"]] += 1

        if track_counts:
            console.print("\n[bold]Top Identified Tracks[/bold]")
            for track, count in track_counts.most_common(10):
                console.print(f"  {count}x {track}")

        if artist_counts:
            console.print("\n[bold]Top Artists[/bold]")
            for artist, count in artist_counts.most_common(10):
                console.print(f"  {count}x {artist}")


@analyze.command("virality")
@click.option("--participant", "-p", default="default", help="Participant ID")
def analyze_virality(participant):
    """Show engagement tier distribution and feed virality score.

    \b
    Reads existing engagement data from the database. Run
    'mirror enrich engagement' first to extract metrics.
    """
    from mirror.db.models import get_connection, get_participant_engagement
    from mirror.enrich.engagement_ocr import TIER_SCORES, ENGAGEMENT_TIERS
    from collections import Counter

    with get_connection() as conn:
        rows = get_participant_engagement(conn, participant)

    if not rows:
        console.print(f"[yellow]No engagement data for '{participant}'.[/yellow]")
        console.print("  Run: mirror enrich engagement --participant " + participant)
        return

    console.print(f"\n[bold green]Mirror[/bold green] Feed Virality Report: {participant}")
    console.print(f"  Reels with engagement data: {len(rows)}")

    # Tier distribution
    tier_counts = Counter(r.get("engagement_tier", "unknown") for r in rows)
    known_rows = [r for r in rows if r.get("engagement_tier") != "unknown" and r.get("like_count") is not None]

    table = Table(title="Engagement Tier Distribution", show_header=True)
    table.add_column("Tier", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Percentage", justify="right")
    table.add_column("Range")

    tier_order = ["micro", "small", "medium", "large", "viral", "unknown"]
    for tier in tier_order:
        count = tier_counts.get(tier, 0)
        if count == 0:
            continue
        pct = count / len(rows) * 100
        if tier in ENGAGEMENT_TIERS:
            low, high = ENGAGEMENT_TIERS[tier]
            range_str = f"{low:,} - {high:,.0f}" if high != float("inf") else f"{low:,}+"
        else:
            range_str = "N/A"
        table.add_row(tier, str(count), f"{pct:.1f}%", range_str)

    console.print(table)

    # Virality score
    if known_rows:
        scores = [TIER_SCORES.get(r["engagement_tier"], 0) for r in known_rows]
        virality_score = sum(scores) / len(scores)
        console.print(f"\n  [bold]Feed Virality Score: {virality_score:.2f}[/bold] / 5.0")
        if virality_score >= 3.5:
            console.print("  [red]High virality — the algorithm is serving you high-engagement content.[/red]")
        elif virality_score >= 2.5:
            console.print("  [yellow]Moderate virality — a mix of popular and niche content.[/yellow]")
        else:
            console.print("  [green]Low virality — your feed skews toward niche/smaller creators.[/green]")
    else:
        console.print("\n  [yellow]No valid engagement counts extracted — virality score unavailable.[/yellow]")

    coverage = sum(1 for r in rows if r.get("like_count") is not None) / len(rows) * 100
    console.print(f"\n  Data coverage: {coverage:.0f}% of reels have extracted like counts.")


@analyze.command("ad-profile")
@click.option("--participant", "-p", default="default", help="Participant ID")
def analyze_ad_profile(participant):
    """Show organic vs. ad targeting profile comparison.

    \b
    Reads existing ad detection data from the database. Run
    'mirror enrich ads' first to detect sponsored content.
    """
    from mirror.db.models import get_connection, get_participant_ads, get_all_reels
    from mirror.enrich.ad_detect import CLIP_TAG_TO_AD_CATEGORY
    from collections import Counter

    with get_connection() as conn:
        ad_rows = get_participant_ads(conn, participant)
        reels = get_all_reels(conn, participant)

    if not ad_rows:
        console.print(f"[yellow]No ad detection data for '{participant}'.[/yellow]")
        console.print("  Run: mirror enrich ads --participant " + participant)
        return

    # Build reel_id -> ad_row lookup
    ad_lookup = {r["reel_id"]: r for r in ad_rows}

    # Separate organic vs sponsored reels
    sponsored_reels = []
    organic_reels = []
    for reel in reels:
        ad = ad_lookup.get(reel["id"])
        if ad and ad.get("is_sponsored"):
            sponsored_reels.append(reel)
        else:
            organic_reels.append(reel)

    total_scanned = len(ad_rows)
    ads_found = sum(1 for r in ad_rows if r.get("is_sponsored"))
    ad_pct = ads_found / total_scanned * 100 if total_scanned else 0

    console.print(f"\n[bold green]Mirror[/bold green] Ad Profile Report: {participant}")
    console.print(f"  Reels scanned: {total_scanned}")
    console.print(f"  Ads detected: {ads_found} ({ad_pct:.1f}%)")
    console.print(f"  Organic reels: {total_scanned - ads_found}")

    # Organic content categories
    organic_counts = Counter()
    for reel in organic_reels:
        tags = reel.get("corrected_tags") or reel.get("raw_tags") or {}
        if isinstance(tags, str):
            import json
            tags = json.loads(tags)
        ct = tags.get("content_type", "unknown")
        organic_counts[ct] += 1

    # Ad categories
    ad_cat_counts = Counter()
    ad_type_counts = Counter()
    brand_counts = Counter()
    for r in ad_rows:
        if r.get("is_sponsored"):
            cat = r.get("ad_category") or "other"
            ad_cat_counts[cat] += 1
            ad_type_counts[r.get("ad_type", "sponsored")] += 1
            brand = r.get("ad_brand")
            if brand:
                brand_counts[brand] += 1

    # Print organic profile
    if organic_counts:
        console.print("\n[bold]ORGANIC CONTENT (Algorithm's model of you)[/bold]")
        organic_table = Table(show_header=True)
        organic_table.add_column("Category", style="cyan")
        organic_table.add_column("Count", justify="right")
        organic_table.add_column("Percentage", justify="right")
        total_organic = sum(organic_counts.values())
        for cat, count in organic_counts.most_common(10):
            organic_table.add_row(cat, str(count), f"{count / total_organic * 100:.1f}%")
        console.print(organic_table)

    # Print ad profile
    if ad_cat_counts:
        console.print("\n[bold]AD TARGETING (Advertisers' model of you)[/bold]")
        ad_table = Table(show_header=True)
        ad_table.add_column("Ad Category", style="red")
        ad_table.add_column("Count", justify="right")
        ad_table.add_column("Percentage", justify="right")
        total_ads = sum(ad_cat_counts.values())
        for cat, count in ad_cat_counts.most_common(10):
            ad_table.add_row(cat, str(count), f"{count / total_ads * 100:.1f}%")
        console.print(ad_table)

    # Ad types breakdown
    if ad_type_counts:
        console.print("\n[bold]Ad Types[/bold]")
        for at, count in ad_type_counts.most_common():
            console.print(f"  {at}: {count}")

    # Brands targeting you
    if brand_counts:
        console.print("\n[bold]Brands Targeting You[/bold]")
        for brand, count in brand_counts.most_common(10):
            console.print(f"  {count}x {brand}")

    # The gap
    if organic_counts and ad_cat_counts:
        organic_top = [k for k in list(organic_counts.keys())[:3] if k != "unknown"]
        ad_top = list(ad_cat_counts.keys())[:3]
        if organic_top and ad_top:
            console.print(f"\n[bold yellow]THE GAP[/bold yellow]")
            console.print(
                f"  Algorithm thinks you like: {', '.join(organic_top)}\n"
                f"  Advertisers think you'll buy: {', '.join(ad_top)}"
            )


@analyze.command("aesthetics")
@click.option("--participant", "-p", default="default", help="Participant ID")
def analyze_aesthetics_cmd(participant):
    """Show visual aesthetic profile — color palette, temperature, saturation.

    \b
    Reads existing aesthetic data from the database. Run
    'mirror enrich aesthetics' first to extract color data.
    """
    import numpy as np
    from mirror.db.models import get_connection, get_participant_aesthetics
    from mirror.enrich.color_utils import name_color
    from collections import Counter

    with get_connection() as conn:
        rows = get_participant_aesthetics(conn, participant)

    if not rows:
        console.print(f"[yellow]No aesthetic data for '{participant}'.[/yellow]")
        console.print("  Run: mirror enrich aesthetics --participant " + participant)
        return

    valid_rows = [r for r in rows if r.get("aesthetic_valid")]

    console.print(f"\n[bold green]Mirror[/bold green] Aesthetic Report: {participant}")
    console.print(f"  Reels analyzed: {len(rows)}")
    console.print(f"  Valid frames: {len(valid_rows)}")

    # Temperature distribution
    temp_counts = Counter(r.get("color_temperature", "neutral") for r in valid_rows)
    total = len(valid_rows) or 1
    console.print(f"\n[bold]Color Temperature[/bold]")
    for temp in ["warm", "neutral", "cool"]:
        count = temp_counts.get(temp, 0)
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        console.print(f"  {temp:8s} {pct:5.1f}% {bar}")

    # Average metrics
    if valid_rows:
        avg_bright = np.mean([r.get("brightness", 0) for r in valid_rows])
        avg_sat = np.mean([r.get("saturation", 0) for r in valid_rows])
        avg_contrast = np.mean([r.get("contrast", 0) for r in valid_rows])
        avg_diversity = np.mean([r.get("color_diversity", 0) for r in valid_rows])

        console.print(f"\n[bold]Average Metrics[/bold]")
        console.print(f"  Brightness:      {avg_bright:.2f}")
        console.print(f"  Saturation:      {avg_sat:.2f}")
        console.print(f"  Contrast:        {avg_contrast:.2f}")
        console.print(f"  Color diversity: {avg_diversity:.2f}")

    # Top feed colors
    all_colors = []
    for r in valid_rows:
        colors = r.get("dominant_colors", [])
        if colors:
            all_colors.extend(colors)

    color_counts = Counter(all_colors)
    if color_counts:
        console.print(f"\n[bold]Top Feed Colors[/bold]")
        for color, count in color_counts.most_common(10):
            name = name_color(color)
            console.print(f"  {color} ({name:10s}) — {count}x")

    # Aesthetic clusters
    cluster_counts = Counter(r.get("aesthetic_cluster_id") for r in valid_rows
                            if r.get("aesthetic_cluster_id") is not None)
    if cluster_counts:
        console.print(f"\n[bold]Aesthetic Clusters[/bold]")
        for cid, count in cluster_counts.most_common():
            pct = count / total * 100
            console.print(f"  Cluster {cid}: {count} reels ({pct:.1f}%)")

    distinct_clusters = len(cluster_counts)
    diversity_score = distinct_clusters / total if total > 0 else 0
    console.print(f"\n  Aesthetic diversity score: {diversity_score:.3f}")
    if diversity_score < 0.1:
        console.print("  [red]Very low — the algorithm has locked your visual style.[/red]")
    elif diversity_score < 0.3:
        console.print("  [yellow]Moderate — some visual variety, but patterns are clear.[/yellow]")
    else:
        console.print("  [green]High — your feed has diverse visual aesthetics.[/green]")


@analyze.command("soundscape")
@click.option("--participant", "-p", default="default", help="Participant ID")
def analyze_soundscape_cmd(participant):
    """Show audio mood report — what your feed SOUNDS like.

    \b
    Reads existing audio mood data from the database. Run
    'mirror enrich audio-mood' first to classify audio.
    """
    import numpy as np
    from collections import Counter
    from mirror.db.models import get_connection, get_participant_audio_moods

    with get_connection() as conn:
        rows = get_participant_audio_moods(conn, participant)

    if not rows:
        console.print(f"[yellow]No audio mood data for '{participant}'.[/yellow]")
        console.print("  Run: mirror enrich audio-mood --participant " + participant)
        return

    console.print(f"\n[bold green]Mirror[/bold green] Soundscape Report: {participant}")
    console.print(f"  Reels analyzed: {len(rows)}")

    # Audio type distribution
    type_counts = Counter(r.get("audio_type", "unknown") for r in rows)
    total = len(rows) or 1
    console.print(f"\n[bold]Audio Type Distribution[/bold]")
    table = Table(show_header=True, header_style="bold")
    table.add_column("Type")
    table.add_column("Count", justify="right")
    table.add_column("Pct", justify="right")
    table.add_column("", width=30)
    for atype, count in type_counts.most_common():
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        table.add_row(atype, str(count), f"{pct:.1f}%", bar)
    console.print(table)

    # Mood distribution
    mood_counts = Counter(r.get("mood_label", "neutral") for r in rows)
    console.print(f"\n[bold]Mood Distribution[/bold]")
    mood_table = Table(show_header=True, header_style="bold")
    mood_table.add_column("Mood")
    mood_table.add_column("Count", justify="right")
    mood_table.add_column("Pct", justify="right")
    mood_table.add_column("", width=30)
    for mood, count in mood_counts.most_common():
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        mood_table.add_row(mood, str(count), f"{pct:.1f}%", bar)
    console.print(mood_table)

    # Average metrics
    energies = [r.get("energy", 0) for r in rows if r.get("energy") is not None]
    tempo_rows = [r for r in rows if r.get("tempo_confident") and r.get("tempo_bpm") is not None]
    tempos = [r["tempo_bpm"] for r in tempo_rows]

    console.print(f"\n[bold]Feed Audio Metrics[/bold]")
    if energies:
        console.print(f"  Average energy:  {np.mean(energies):.2f}")
    if tempos:
        console.print(f"  Average tempo:   {np.mean(tempos):.0f} BPM ({len(tempos)} confident)")
    else:
        console.print(f"  Average tempo:   insufficient confident BPM data")

    # Mood concentration (HHI)
    mood_shares = [c / total for c in mood_counts.values()]
    hhi = sum(s ** 2 for s in mood_shares)
    console.print(f"  Mood concentration (HHI): {hhi:.3f}")
    if hhi > 0.3:
        console.print("  [red]High — the algorithm has a strong audio-mood model of you.[/red]")
    elif hhi > 0.2:
        console.print("  [yellow]Moderate — some mood patterns visible.[/yellow]")
    else:
        console.print("  [green]Low — your feed has diverse audio moods.[/green]")


# --- ENRICH commands ---

@cli.group()
def enrich():
    """Enrich ingested data with additional analysis."""
    pass


@enrich.command("run")
@click.option("--session", "-s", type=int, default=None, help="Session ID to enrich")
@click.option("--participant", "-p", default=None, help="Enrich all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Enrich all sessions")
@click.option("--features", "-f", default="all",
              help="Comma-separated features: transcribe,ocr,comments,audio_id,engagement,ads,aesthetics,audio_mood or 'all'")
@click.option("--platform", type=click.Choice(["instagram", "tiktok", "youtube_shorts"]),
              default="instagram", help="Social media platform")
@click.option("--force", is_flag=True, help="Re-process even if data exists")
@click.option("--whisper-model", type=click.Choice(["tiny", "base", "small", "medium", "large-v3"]),
              default="base", help="Whisper model size")
def enrich_run(session, participant, all_sessions, features, platform, force, whisper_model):
    """Run multiple enrichment features with shared resource management.

    \b
    Uses the orchestrator to extract audio once, load easyocr once,
    and manage memory between phases.

    \b
    Examples:
        mirror enrich run --session 2 --features all
        mirror enrich run --all --features transcribe,ocr,aesthetics
        mirror enrich run --participant user2 --features all --platform tiktok
    """
    from mirror.enrich import enrich_session, enrich_all_sessions

    feature_list = [f.strip() for f in features.split(",")]

    if session:
        enrich_session(
            session, features=feature_list, platform=platform, force=force,
            data_dir=DATA_DIR, whisper_model=whisper_model,
        )
    elif participant:
        enrich_all_sessions(
            participant, features=feature_list, platform=platform, force=force,
            data_dir=DATA_DIR, whisper_model=whisper_model,
        )
    elif all_sessions:
        enrich_all_sessions(
            features=feature_list, platform=platform, force=force,
            data_dir=DATA_DIR, whisper_model=whisper_model,
        )
    else:
        console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
        console.print("  mirror enrich run --help")


@enrich.command("status")
def enrich_status():
    """Show enrichment status for all sessions.

    \b
    Color-coded table showing which features have been run on each session.
    """
    from mirror.enrich import get_enrichment_status

    status_rows = get_enrichment_status()
    if not status_rows:
        console.print("[dim]No sessions found.[/dim]")
        return

    table = Table(title="Enrichment Status", show_header=True)
    table.add_column("Session", style="cyan")
    table.add_column("Date")
    table.add_column("Reels", justify="right")
    status_features = ["transcribe", "ocr", "comments", "audio_id", "engagement", "ads",
                       "aesthetics", "audio_mood"]
    for feat in status_features:
        table.add_column(feat, justify="center")

    for row in status_rows:
        cells = [
            str(row["session_id"]),
            row["date"],
            str(row["reels"]),
        ]
        for feat in status_features:
            if row.get(feat):
                cells.append("[green]✓[/green]")
            else:
                cells.append("[red]✗[/red]")
        table.add_row(*cells)

    console.print(table)
    console.print(
        "\n  Run [bold]mirror enrich run --session <id> --features <features>[/bold] "
        "to fill gaps."
    )


@enrich.command("text-clip")
@click.option("--session", "-s", type=int, default=None, help="Session ID")
@click.option("--participant", "-p", default=None, help="All sessions for a participant")
@click.option("--all", "all_sessions", is_flag=True, help="All sessions for all participants")
@click.option("--force", is_flag=True, help="Re-embed even if embeddings exist")
def enrich_text_clip(session, participant, all_sessions, force):
    """Embed OCR and transcript text with CLIP so text joins the visual wave space.

    Run after enrichment (OCR, transcribe). Also fills caption embeddings for
    browser sessions ingested with --no-embeddings.
    """
    from mirror.enrich.text_clip import embed_reel_texts, embed_texts_all_sessions

    if session:
        counts = embed_reel_texts(session, force=force)
        console.print(f"Session {session}: {counts['ocr']} OCR, {counts['transcript']} transcript, "
                      f"{counts['caption']} caption embeddings written.")
    elif participant or all_sessions:
        totals = embed_texts_all_sessions(participant if not all_sessions else None, force=force)
        console.print(f"{totals['sessions']} sessions: {totals['ocr']} OCR, "
                      f"{totals['transcript']} transcript, {totals['caption']} caption embeddings written.")
    else:
        console.print("[yellow]Specify --session, --participant, or --all[/yellow]")
        return
    console.print("[dim]Next: mirror waves compute -p <participant>[/dim]")


@enrich.command("comments")
@click.option("--session", "-s", type=int, default=None, help="Session ID")
@click.option("--participant", "-p", default=None, help="All sessions for a participant")
@click.option("--all", "all_sessions", is_flag=True, help="All sessions for all participants")
@click.option("--force", is_flag=True, help="Re-read comments already read")
def enrich_comments(session, participant, all_sessions, force):
    """Read comments off the comment sheet (phone recordings), as text only.

    \b
    Needs the original recording and easyocr. Commenter handles, avatars, and
    frames of the comment list are never stored.
    """
    from mirror.enrich.comments import read_comments_session, read_comments_all_sessions

    if session:
        from mirror.enrich.comments import restore_held_thumbnails
        try:
            st = read_comments_session(session, force=force)
        finally:
            restore_held_thumbnails(session)
        console.print(f"Session {session}: {st.get('confirmed', 0)} sheet(s), "
                      f"{st.get('comments', 0)} comments.")
    elif participant or all_sessions:
        tot = read_comments_all_sessions(participant if not all_sessions else None, force=force)
        console.print(f"{tot['sessions']} sessions: {tot['confirmed']} sheet(s), "
                      f"{tot['comments']} comments.")
    else:
        console.print("[yellow]Specify --session, --participant, or --all[/yellow]")


@enrich.command("discourse")
@click.option("--session", "-s", type=int, default=None, help="Session ID")
@click.option("--participant", "-p", default=None, help="All sessions for a participant")
@click.option("--all", "all_sessions", is_flag=True, help="All sessions for all participants")
@click.option("--force", is_flag=True, help="Re-embed even if embeddings exist")
def enrich_discourse(session, participant, all_sessions, force):
    """Embed what reels say (speech, on-screen text, captions) and their comments.

    \b
    Multilingual sentence model over the full text, for discourse waves.
    Run after transcribe/OCR/comments. No video needed.
    """
    from mirror.enrich.discourse import embed_discourse_session, embed_discourse_all

    if session:
        counts = embed_discourse_session(session, force=force)
        label = "Session " + str(session)
    elif participant or all_sessions:
        counts = embed_discourse_all(participant if not all_sessions else None, force=force)
        label = f"{counts.pop('sessions')} sessions"
    else:
        console.print("[yellow]Specify --session, --participant, or --all[/yellow]")
        return
    console.print(f"{label}: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + " written.")
    console.print("[dim]Next: mirror waves compute -p <participant> --layer discourse[/dim]")


@enrich.command("transcribe")
@click.option("--session", "-s", type=int, default=None, help="Session ID to transcribe")
@click.option("--participant", "-p", default=None, help="Transcribe all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Transcribe all sessions for all participants")
@click.option("--model", type=click.Choice(["tiny", "base", "small", "medium", "large-v3"]),
              default="base", help="Whisper model size")
@click.option("--force", is_flag=True, help="Re-transcribe even if transcripts exist")
def enrich_transcribe(session, participant, all_sessions, model, force):
    """Transcribe audio from screen recordings using Whisper.

    \b
    Examples:
        mirror enrich transcribe --session 2
        mirror enrich transcribe --participant user2
        mirror enrich transcribe --all
        mirror enrich transcribe --all --model medium --force
    """
    from mirror.enrich.transcribe import transcribe_session, transcribe_all_sessions

    if session:
        transcribe_session(session, model_size=model, force=force, data_dir=DATA_DIR)
    elif participant:
        transcribe_all_sessions(participant, model_size=model, force=force, data_dir=DATA_DIR)
    elif all_sessions:
        from mirror.db.models import get_connection, get_participants
        with get_connection() as conn:
            participants = get_participants(conn)
        for p in participants:
            transcribe_all_sessions(p["id"], model_size=model, force=force, data_dir=DATA_DIR)
    else:
        console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
        console.print("  mirror enrich transcribe --help")


@enrich.command("ocr")
@click.option("--session", "-s", type=int, default=None, help="Session ID to OCR")
@click.option("--participant", "-p", default=None, help="OCR all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="OCR all sessions for all participants")
@click.option("--force", is_flag=True, help="Re-run OCR even if results exist")
@click.option("--show-zones", is_flag=True, help="Save debug image with exclusion zones drawn")
def enrich_ocr(session, participant, all_sessions, force, show_zones):
    """Extract on-screen text from reel frames using OCR.

    \b
    Captures captions, text overlays, meme text, hot takes, product names.
    UI elements (status bar, nav bar, action buttons) are automatically masked.

    \b
    Examples:
        mirror enrich ocr --session 2
        mirror enrich ocr --participant user2
        mirror enrich ocr --all
        mirror enrich ocr --session 2 --show-zones
    """
    from mirror.enrich.ocr import ocr_session, ocr_all_sessions

    if session:
        ocr_session(session, force=force, show_zones=show_zones, data_dir=DATA_DIR)
    elif participant:
        ocr_all_sessions(participant, force=force, data_dir=DATA_DIR)
    elif all_sessions:
        ocr_all_sessions(force=force, data_dir=DATA_DIR)
    else:
        console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
        console.print("  mirror enrich ocr --help")


@enrich.command("audio")
@click.option("--session", "-s", type=int, default=None, help="Session ID to fingerprint")
@click.option("--participant", "-p", default=None, help="Fingerprint all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Fingerprint all sessions for all participants")
@click.option("--force", is_flag=True, help="Re-fingerprint even if data exists")
@click.option("--threshold", type=float, default=0.80, help="Similarity threshold for clustering (0.0-1.0)")
@click.option("--identify", is_flag=True, help="Also identify songs via Shazam (network, consent required)")
def enrich_audio(session, participant, all_sessions, force, threshold, identify):
    """Fingerprint reel audio to detect audio reuse across your feed.

    \b
    Same trending audio in multiple reels = deep in a content cluster.
    Cross-category audio reuse reveals algorithmic bundling.

    \b
    Requires fpcalc (Chromaprint CLI):
        macOS:   brew install chromaprint
        Ubuntu:  sudo apt install libchromaprint-tools
        Windows: https://acoustid.org/chromaprint

    \b
    Examples:
        mirror enrich audio --session 2
        mirror enrich audio --participant user2
        mirror enrich audio --all --threshold 0.85
        mirror enrich audio --session 2 --identify
    """
    from mirror.enrich.audio_id import fingerprint_session, fingerprint_all_sessions, identify_session

    if session:
        fingerprint_session(session, threshold=threshold, force=force, data_dir=DATA_DIR)
        if identify:
            identify_session(session, force=force, data_dir=DATA_DIR)
    elif participant:
        fingerprint_all_sessions(participant, threshold=threshold, force=force, data_dir=DATA_DIR)
    elif all_sessions:
        fingerprint_all_sessions(threshold=threshold, force=force, data_dir=DATA_DIR)
    else:
        console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
        console.print("  mirror enrich audio --help")


@enrich.command("engagement")
@click.option("--session", "-s", type=int, default=None, help="Session ID to extract engagement from")
@click.option("--participant", "-p", default=None, help="Extract engagement for all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Extract engagement for all sessions")
@click.option("--platform", type=click.Choice(["instagram", "tiktok", "youtube_shorts"]),
              default="instagram", help="Social media platform (for engagement OCR regions)")
@click.option("--force", is_flag=True, help="Re-extract even if engagement data exists")
def enrich_engagement(session, participant, all_sessions, platform, force):
    """Extract visible engagement metrics (like counts) from reel frames.

    \b
    Uses OCR on platform-specific screen regions to read like counts,
    then classifies them into tiers: micro, small, medium, large, viral.

    \b
    Examples:
        mirror enrich engagement --session 2
        mirror enrich engagement --participant user2 --platform instagram
        mirror enrich engagement --all --platform tiktok
    """
    from mirror.enrich.engagement_ocr import extract_engagement_session, extract_engagement_all_sessions

    if session:
        extract_engagement_session(session, platform=platform, force=force, data_dir=DATA_DIR)
    elif participant:
        extract_engagement_all_sessions(participant, platform=platform, force=force, data_dir=DATA_DIR)
    elif all_sessions:
        extract_engagement_all_sessions(platform=platform, force=force, data_dir=DATA_DIR)
    else:
        console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
        console.print("  mirror enrich engagement --help")


@enrich.command("ads")
@click.option("--session", "-s", type=int, default=None, help="Session ID to scan for ads")
@click.option("--participant", "-p", default=None, help="Scan all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Scan all sessions for all participants")
@click.option("--platform", type=click.Choice(["instagram", "tiktok", "youtube_shorts"]),
              default="instagram", help="Social media platform (for ad detection crop regions)")
@click.option("--force", is_flag=True, help="Re-scan even if ad data exists")
def enrich_ads(session, participant, all_sessions, platform, force):
    """Detect sponsored/ad content in reel frames.

    \b
    Uses OCR on the account info region to detect "Sponsored" labels
    and CTA buttons like "Shop Now". Separates the organic algorithmic
    profile from the paid advertising profile.

    \b
    Examples:
        mirror enrich ads --session 2
        mirror enrich ads --participant user2 --platform instagram
        mirror enrich ads --all --platform tiktok
    """
    from mirror.enrich.ad_detect import detect_ads_session, detect_ads_all_sessions

    if session:
        detect_ads_session(session, platform=platform, force=force, data_dir=DATA_DIR)
    elif participant:
        detect_ads_all_sessions(participant, platform=platform, force=force, data_dir=DATA_DIR)
    elif all_sessions:
        detect_ads_all_sessions(platform=platform, force=force, data_dir=DATA_DIR)
    else:
        console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
        console.print("  mirror enrich ads --help")


@enrich.command("aesthetics")
@click.option("--session", "-s", type=int, default=None, help="Session ID to analyze")
@click.option("--participant", "-p", default=None, help="Analyze all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Analyze all sessions for all participants")
@click.option("--force", is_flag=True, help="Re-analyze even if aesthetic data exists")
def enrich_aesthetics(session, participant, all_sessions, force):
    """Extract color palettes and aesthetic signatures from reel thumbnails.

    \b
    Discovers the visual style the algorithm has locked you into:
    color temperature, brightness, saturation, contrast, color diversity.
    Works from thumbnail JPGs — no source video required.

    \b
    Examples:
        mirror enrich aesthetics --session 2
        mirror enrich aesthetics --participant user2
        mirror enrich aesthetics --all
    """
    from mirror.enrich.aesthetics import analyze_aesthetics_session, analyze_aesthetics_all_sessions

    if session:
        analyze_aesthetics_session(session, force=force)
    elif participant:
        analyze_aesthetics_all_sessions(participant, force=force)
    elif all_sessions:
        analyze_aesthetics_all_sessions(force=force)
    else:
        console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
        console.print("  mirror enrich aesthetics --help")


@enrich.command("audio-mood")
@click.option("--session", "-s", type=int, default=None, help="Session ID to classify")
@click.option("--participant", "-p", default=None, help="Classify all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Classify all sessions for all participants")
@click.option("--force", is_flag=True, help="Re-classify even if audio mood data exists")
def enrich_audio_mood(session, participant, all_sessions, force):
    """Classify audio mood and type from spectral features.

    \b
    What does your feed SOUND like? Extracts energy, tempo, spectral
    features from per-reel audio. Classifies mood (chill/hype/melancholic/etc.)
    and audio type (speech/music/silence/etc.).

    \b
    Requires librosa: pip install counter-ontology-mirror[audio-mood]

    \b
    Examples:
        mirror enrich audio-mood --session 2
        mirror enrich audio-mood --participant user2
        mirror enrich audio-mood --all
    """
    from mirror.enrich.audio_mood import (
        classify_audio_mood_session, classify_audio_mood_all_sessions,
    )

    if session:
        classify_audio_mood_session(session, force=force)
    elif participant:
        classify_audio_mood_all_sessions(participant, force=force)
    elif all_sessions:
        classify_audio_mood_all_sessions(force=force)
    else:
        console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
        console.print("  mirror enrich audio-mood --help")


# --- INTERPRET commands ---

@cli.group()
def interpret():
    """Interpretive analysis of scroll sessions."""
    pass


@interpret.command("annotate")
@click.option("--session", "-s", type=int, default=None, help="Session ID to annotate")
@click.option("--participant", "-p", default=None, help="Annotate all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Annotate all unannotated sessions")
@click.option("--model", default="ollama:llama3.1:70b",
              help="LLM model (ollama:name or claude-*/gpt-*)")
@click.option("--send-frames", is_flag=True,
              help="Include reel thumbnails (vision models only)")
@click.option("--force", is_flag=True, help="Re-annotate even if annotations exist")
def interpret_annotate(session, participant, all_sessions, model, send_frames, force):
    """Generate interpretive annotations for reels.

    \b
    Transforms enrichment data into critical readings via LLM.
    The question is never "what is this?" but "what does this do?"

    \b
    Models:
        ollama:llama3.1:70b    Default local (strong readings, free)
        ollama:llama3.1:8b     Quick local (thin annotations)
        claude-sonnet-4-20250514    API (good depth, $$)
        claude-opus-4-20250514      API (exceptional, $$$)

    \b
    Examples:
        mirror interpret annotate --session 2
        mirror interpret annotate --session 2 --model claude-sonnet-4-20250514
        mirror interpret annotate --participant user2
        mirror interpret annotate --all
        mirror interpret annotate --session 2 --model claude-sonnet-4-20250514 --send-frames
    """
    from mirror.db.models import get_connection
    from mirror.interpret.annotate import (
        annotate_session, annotate_all_sessions, annotate_reel,
    )

    # Safety check: --send-frames with external API requires confirmation
    if send_frames and not model.startswith("ollama:"):
        provider = model.split("-")[0]
        click.confirm(
            f"\n  \u26a0\ufe0f  --send-frames will send reel thumbnail images to {provider}'s API. "
            f"This means visual data from your scroll session leaves your device. Proceed?",
            abort=True,
        )

    with get_connection() as conn:
        if session:
            annotate_session(
                conn, session, model=model, send_frames=send_frames, force=force,
            )
        elif participant:
            annotate_all_sessions(
                conn, participant, model=model, send_frames=send_frames, force=force,
            )
        elif all_sessions:
            annotate_all_sessions(
                conn, model=model, send_frames=send_frames, force=force,
            )
        else:
            console.print("[yellow]Specify --session, --participant, or --all.[/yellow]")
            console.print("  mirror interpret annotate --help")


@interpret.command("review")
@click.option("--session", "-s", type=int, required=True, help="Session ID to review")
def interpret_review(session):
    """Review and correct annotations for a session.

    \b
    Interactive review: for each annotation, you can:
      [a] Accept — reading is good
      [e] Edit — opens $EDITOR with annotation JSON
      [r] Reject — mark as bad reading
      [n] Note — attach freeform text
      [s] Skip — move to next
      [q] Quit

    \b
    Corrections accumulate and inform prompt refinement.

    \b
    Examples:
        mirror interpret review --session 2
    """
    from mirror.db.models import get_connection
    from mirror.interpret.correct import review_session

    with get_connection() as conn:
        review_session(conn, session)


@interpret.command("prompt-report")
def interpret_prompt_report():
    """Generate a summary of correction patterns.

    \b
    Shows which fields you correct most, recurring value changes,
    and patterns that suggest prompt version updates.

    \b
    This report is advisory. Prompt changes are manual and versioned.
    """
    from mirror.db.models import get_connection
    from mirror.interpret.correct import prompt_report

    with get_connection() as conn:
        prompt_report(conn)


@interpret.command("status")
def interpret_status():
    """Show annotation status for all sessions.

    \b
    Which sessions have been annotated, with what model and version.
    """
    from mirror.db.models import get_connection, get_all_sessions

    with get_connection() as conn:
        sessions = get_all_sessions(conn)
        if not sessions:
            console.print("[dim]No sessions found.[/dim]")
            return

        table = Table(title="Annotation Status", show_header=True)
        table.add_column("Session", style="cyan")
        table.add_column("Participant")
        table.add_column("Date")
        table.add_column("Reels", justify="right")
        table.add_column("Annotated", justify="right")
        table.add_column("Model")
        table.add_column("Version")

        for session in sessions:
            sid = session["id"]
            reel_count = conn.execute(
                "SELECT COUNT(*) FROM reels WHERE session_id = ?", (sid,)
            ).fetchone()[0]
            ann_count = conn.execute(
                """SELECT COUNT(DISTINCT ra.reel_id) FROM reel_annotations ra
                   JOIN reels r ON ra.reel_id = r.id
                   WHERE r.session_id = ?""", (sid,)
            ).fetchone()[0]

            # Get model/version from most recent annotation
            latest = conn.execute(
                """SELECT model_used, annotation_version FROM reel_annotations ra
                   JOIN reels r ON ra.reel_id = r.id
                   WHERE r.session_id = ?
                   ORDER BY ra.created_at DESC LIMIT 1""", (sid,)
            ).fetchone()

            model_str = dict(latest)["model_used"] if latest else "—"
            version_str = dict(latest)["annotation_version"] if latest else "—"

            # Color code coverage
            if ann_count == 0:
                coverage = "[red]0[/red]"
            elif ann_count >= reel_count:
                coverage = f"[green]{ann_count}[/green]"
            else:
                coverage = f"[yellow]{ann_count}[/yellow]"

            table.add_row(
                str(sid),
                session.get("participant_id", "?"),
                (session.get("session_date") or "")[:10],
                str(reel_count),
                coverage,
                model_str,
                version_str,
            )

        console.print(table)
        console.print(
            "\n  Run [bold]mirror interpret annotate --session <id>[/bold] "
            "to annotate a session."
        )


# --- SETUP commands ---

@cli.group()
def setup():
    """Set up participants and encryption."""
    pass


@setup.command("keygen")
@click.option("--out", default="data/keys/researcher", help="Output path prefix for keypair")
def setup_keygen(out):
    """Generate a researcher keypair for the MirrorCapture iOS flow.

    Creates hex-encoded .pub and .key files. Paste the public key hex
    into CryptoService.swift's researcherPublicKeyHex.
    """
    from crypto.decrypt_stream import keygen
    keygen(out)


@setup.command("participant")
@click.option("--id", "participant_id", prompt="Participant ID", help="Unique participant identifier")
@click.option("--name", "display_name", prompt="Display name", help="Display name")
def setup_participant(participant_id, display_name):
    """Generate encryption keys and create a participant profile."""
    from crypto.keys import generate_keypair, save_keypair
    from mirror.db.models import get_connection, add_participant

    console.print(f"\n[bold green]Mirror[/bold green] Setting up participant: {participant_id}")

    # Generate keypair
    keypair = generate_keypair()
    key_dir = DATA_DIR / "keys" / participant_id
    paths = save_keypair(keypair, key_dir, participant_id)

    console.print(f"  Private key: {paths['private_key_path']}")
    console.print(f"  Public key: {paths['public_key_path']}")
    console.print(f"\n  [bold red]IMPORTANT:[/bold red] The private key STAYS ON THE PARTICIPANT'S DEVICE.")
    console.print(f"  Never share or transmit the private key file.")

    # Register in database
    with get_connection() as conn:
        add_participant(conn, participant_id, display_name, keypair["public_key"])

    console.print(f"\n[bold green]Done.[/bold green] Participant '{participant_id}' is ready.")


# --- SHOCK commands (skeleton for Phase 3) ---

@cli.group()
def shock():
    """Algorithmic shock therapy. (Phase 3 — coming soon)"""
    pass


@shock.command("generate")
@click.option("--participant", "-p", default="default", help="Participant ID")
def shock_generate(participant):
    """Generate shock recommendations to disrupt your algorithmic profile."""
    console.print("[yellow]Shock generator is a Phase 3 feature. Coming after profile data accumulates.[/yellow]")
    console.print("For now, try this: watch 10 reels you'd normally skip for 15+ seconds each.")


@shock.command("measure")
@click.option("--participant", "-p", default="default", help="Participant ID")
def shock_measure(participant):
    """Measure the effect of shock therapy on your profile coherence."""
    console.print("[yellow]Shock measurement is a Phase 3 feature. Needs longitudinal data.[/yellow]")


# --- AUDIT command ---

@cli.command()
def audit():
    """Show exactly what data exists, for whom, and who holds the keys."""
    from mirror.db.models import get_connection, get_audit_summary

    console.print(Panel(
        "[bold]Mirror Data Audit[/bold]\n"
        "What exists on this machine, for whom, in what form.",
        border_style="green",
    ))

    with get_connection() as conn:
        summary = get_audit_summary(conn)

    if not summary.get("participants"):
        console.print("[dim]No data found. Run 'mirror setup participant' to get started.[/dim]")
        return

    # Participants table
    table = Table(title="Participants", show_header=True)
    table.add_column("ID", style="cyan")
    table.add_column("Has Key", justify="center")
    table.add_column("Sessions", justify="right")
    table.add_column("Reels", justify="right")
    table.add_column("Imports", justify="right")
    table.add_column("Transcripts", justify="right")
    table.add_column("OCR", justify="right")
    table.add_column("Audio", justify="right")
    table.add_column("Engagement", justify="right")
    table.add_column("Ads", justify="right")
    table.add_column("Aesthetics", justify="right")
    table.add_column("Audio Mood", justify="right")
    table.add_column("Profiles", justify="right")

    for p in summary["participants"]:
        table.add_row(
            p["id"],
            "✓" if p.get("has_key") else "—",
            str(p.get("sessions", 0)),
            str(p.get("reels", 0)),
            str(p.get("imports", 0)),
            str(p.get("transcripts", 0)),
            str(p.get("ocr", 0)),
            str(p.get("audio", 0)),
            str(p.get("engagement", 0)),
            str(p.get("ads", 0)),
            str(p.get("aesthetics", 0)),
            str(p.get("audio_mood", 0)),
            str(p.get("profiles", 0)),
        )

    console.print(table)

    # Totals
    console.print(f"\n  Total sessions: {summary['total_sessions']}")
    console.print(f"  Total reels: {summary['total_reels']}")
    console.print(f"  Total imports: {summary['total_imports']}")
    console.print(f"  Total transcripts: {summary.get('total_transcripts', 0)}")
    console.print(f"  Total OCR: {summary.get('total_ocr', 0)}")
    console.print(f"  Total audio: {summary.get('total_audio', 0)}")
    console.print(f"  Total engagement: {summary.get('total_engagement', 0)}")
    console.print(f"  Total ads scanned: {summary.get('total_ads', 0)}")
    console.print(f"  Total aesthetics: {summary.get('total_aesthetics', 0)}")
    console.print(f"  Total audio mood: {summary.get('total_audio_mood', 0)}")
    console.print(f"  Total corrections: {summary['total_corrections']}")

    # Data directory info
    console.print(f"\n  Database: {Path(__file__).parent / 'db' / 'mirror.db'}")
    console.print(f"  Data dir: {DATA_DIR}")

    # Check for key files
    key_dir = DATA_DIR / "keys"
    if key_dir.exists():
        key_files = list(key_dir.rglob("*.key"))
        private_keys = [f for f in key_files if "private" in f.name]
        public_keys = [f for f in key_files if "public" in f.name]
        console.print(f"\n  Key files: {len(private_keys)} private, {len(public_keys)} public")
        if private_keys:
            console.print(f"  [bold yellow]WARNING:[/bold yellow] Private key files found on this machine.")
            console.print(f"  Private keys should only exist on the participant's own device.")
            for pk in private_keys:
                console.print(f"    {pk}")

    console.print(f"\n  [dim]No data leaves this machine. No network calls. No telemetry.[/dim]")


# --- WIPE command ---

@cli.command()
@click.option("--participant", "-p", default=None, help="Wipe data for specific participant only")
@click.option("--confirm", is_flag=True, help="Skip confirmation prompt")
def wipe(participant, confirm):
    """Delete all data. Nuclear option. Respects your autonomy."""
    from mirror.db.models import get_connection, wipe_all, wipe_participant
    import shutil

    if participant:
        target = f"all data for participant '{participant}'"
    else:
        target = "ALL data for ALL participants"

    if not confirm:
        click.confirm(f"This will permanently delete {target}. Continue?", abort=True)

    with get_connection() as conn:
        if participant:
            wipe_participant(conn, participant)
            console.print(f"[bold]Wiped all data for '{participant}'.[/bold]")
        else:
            wipe_all(conn)
            console.print("[bold]Wiped all data.[/bold]")

    # Also delete data files if wiping everything
    if not participant:
        for subdir in ["sessions", "frames", "profiles", "corrections", "imports"]:
            target_dir = DATA_DIR / subdir
            if target_dir.exists():
                shutil.rmtree(target_dir)
                target_dir.mkdir(parents=True, exist_ok=True)
        console.print("Data directories cleared.")

    console.print("[dim]Gone. No traces.[/dim]")


# --- DASHBOARD command ---

@cli.command()
@click.option("--port", default=8501, help="Dashboard port")
@click.option("--participant", "-p", default="default", help="Participant to display")
def dashboard(port, participant):
    """Launch the Mirror dashboard (Streamlit)."""
    import subprocess
    dashboard_path = Path(__file__).parent / "dashboard" / "app.py"

    console.print(f"[bold green]Mirror[/bold green] Launching dashboard...")
    console.print(f"  Participant: {participant}")
    console.print(f"  URL: http://localhost:{port}")

    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(dashboard_path),
        "--server.port", str(port),
        "--server.headless", "true",
        "--",
        "--participant", participant,
    ])


# --- EXPORT command ---

@cli.command("export")
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--format", "fmt", type=click.Choice(["json"]), default="json")
@click.option("--output", "-o", default=None, help="Output file path")
def export_profile(participant, fmt, output):
    """Export your algorithmic profile."""
    from mirror.db.models import get_connection, get_latest_profile

    with get_connection() as conn:
        profile = get_latest_profile(conn, participant)

    if not profile:
        console.print("[yellow]No profile found. Run 'mirror analyze profile' first.[/yellow]")
        return

    data = json.dumps(profile["profile_data"], indent=2, default=str)

    if output:
        Path(output).write_text(data)
        console.print(f"Profile exported to {output}")
    else:
        console.print(data)


# --- WAVES commands ---

@cli.group()
def waves():
    """Waves: recurring clusters of similar reels across sessions (visual and discourse)."""
    pass


@waves.command("compute")
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--layer", type=click.Choice(["all", "visual", "discourse"]), default="all",
              show_default=True,
              help="visual = what reels look like; discourse = what they say")
@click.option("--min-cluster-size", default=5, show_default=True,
              help="Smallest group of reels that counts as a wave")
@click.option("--text-weight", default=0.5, show_default=True,
              help="Visual layer: weight of caption/OCR/transcript text relative to the image "
                   "(0 = image only)")
def waves_compute(participant, layer, min_cluster_size, text_weight):
    """Cluster reels into waves and store a new run per layer."""
    if layer in ("all", "visual"):
        from mirror.analyze.waves import compute_visual_waves
        compute_visual_waves(participant, min_cluster_size=min_cluster_size,
                             text_weight=text_weight)
    if layer in ("all", "discourse"):
        from mirror.analyze.discourse import compute_discourse_waves
        compute_discourse_waves(participant, min_cluster_size=min_cluster_size)


@waves.command("list")
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--layer", type=click.Choice(["visual", "discourse"]), default="visual",
              show_default=True, help="Which layer's latest run to show")
@click.option("--run", "run_id", type=int, default=None, help="Run ID (default: latest of the layer)")
def waves_list(participant, layer, run_id):
    """List waves in a run, largest first, including the unclustered row."""
    from mirror.db.models import get_connection, get_latest_wave_run, get_wave_run, get_run_waves

    with get_connection() as conn:
        run = get_wave_run(conn, run_id) if run_id else get_latest_wave_run(conn, participant, layer)
        if not run:
            console.print(f"[yellow]No {layer} wave runs yet. Run: "
                          f"mirror waves compute -p {participant} --layer {layer}[/yellow]")
            return
        rows = get_run_waves(conn, run["id"])

    extra = ""
    if run["layer"] == "discourse":
        extra = f", {run['params'].get('no_words', 0)} with no words"
    console.print(
        f"[dim]One algorithm's slice for one person. Not a sample of culture.[/dim]\n"
        f"{run['layer'].capitalize()} run {run['id']} ({run['created_at']}): {run['n_reels']} reels, "
        f"{run['n_waves']} waves, {run['noise_count']} unclustered{extra}"
    )
    table = Table(show_header=True)
    table.add_column("Wave", justify="right", style="cyan")
    table.add_column("Label")
    table.add_column("Reels", justify="right")
    table.add_column("Sessions", justify="right")
    table.add_column("First seen")
    table.add_column("Last seen")
    table.add_column("Dwell share", justify="right")
    table.add_column("Reel share", justify="right")
    for w in rows:
        linger = w["dwell_share"] > w["reel_share"] * 1.5 and w["wave_id"] >= 0
        table.add_row(
            {-1: "--", -2: "··"}.get(w["wave_id"], str(w["wave_id"])),
            (w["label"] or "") + ("  [dim](renamed)[/dim]" if w.get("human_label") else ""),
            str(w["reel_count"]),
            str(w["session_count"]),
            (w["first_seen"] or "")[:16],
            (w["last_seen"] or "")[:16],
            f"[bold]{w['dwell_share']:.0%}[/bold]" if linger else f"{w['dwell_share']:.0%}",
            f"{w['reel_share']:.0%}",
        )
    console.print(table)
    console.print("[dim]Bold dwell share: the thumb lingers here (dwell share > 1.5x reel share).[/dim]")


@waves.command("rename")
@click.argument("run_id", type=int)
@click.argument("wave_id", type=int)
@click.argument("name")
def waves_rename(run_id, wave_id, name):
    """Give a wave a human label (replaces the auto label in every view)."""
    from mirror.db.models import get_connection, set_wave_human_label

    with get_connection() as conn:
        ok = set_wave_human_label(conn, run_id, wave_id, name.strip() or None)
    if ok:
        console.print(f"Run {run_id}, wave {wave_id} -> [bold]{name}[/bold]")
    else:
        console.print(f"[red]No wave {wave_id} in run {run_id}.[/red]")
        sys.exit(1)


# --- WATCH commands ---

@cli.command("watch")
@click.option("--inbox", default=None, type=click.Path(),
              help="Folder to watch. Default on Windows: iCloudDrive/Mirror/inbox "
                   "(iCloud for Windows); on macOS: iCloud Drive/Mirror/inbox")
@click.option("--participant", "-p", default="default", help="Participant ID")
@click.option("--archive", default=None, type=click.Path(),
              help="Folder for kept files (default: inbox/../archive)")
@click.option("--annotate/--no-annotate", default=False, show_default=True,
              help="Run LLM annotation on phone sessions (needs Ollama or an API key)")
@click.option("--model", default="ollama:llama3.1:70b",
              help="LLM model for annotation (default: ollama:llama3.1:70b)")
@click.option("--keep-video", is_flag=True,
              help="Keep the raw recording (moved to the archive) instead of deleting it")
@click.option("--force", is_flag=True, help="Re-ingest files that were already ingested")
def watch(inbox, participant, archive, annotate, model, keep_video, force):
    """Watch a folder for phone recordings and MirrorGlass exports and auto-ingest them.

    \b
    Phone recording:  ingest -> enrich -> text-clip -> delete the raw video
    MirrorGlass ZIP:  mirror ingest browser (same code path)

    \b
    Example (Windows, iCloud for Windows):
        mirror watch -p me
    Example (any folder):
        mirror watch -p me --inbox ~/mirror-inbox/
    """
    from mirror.tools.inbox_watcher import watch_inbox, default_inbox

    if inbox:
        inbox_path = Path(inbox).expanduser()
    else:
        try:
            inbox_path = default_inbox()
        except FileNotFoundError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)
    archive_path = Path(archive).expanduser() if archive else None
    watch_inbox(inbox_path, archive=archive_path, annotate=annotate, model=model,
                participant_id=participant, keep_video=keep_video, force=force)


if __name__ == "__main__":
    cli()
