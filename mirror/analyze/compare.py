"""
Multi-user profile comparison.

Side-by-side view of algorithmic profiles. Shows where two users overlap,
where they diverge, and what the algorithm treats differently about them.

"You and Friend1 both get served political content, but yours leans left commentary
and theirs leans outrage bait. The algorithm has sorted you into different
engagement funnels for the same topic."
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text

from mirror.db.models import get_connection, get_latest_profile

console = Console()


def compare_profiles(user1: str, user2: str, db_path: Path = None) -> dict:
    """Compare algorithmic profiles of two participants."""
    with get_connection(db_path) as conn:
        p1 = get_latest_profile(conn, user1)
        p2 = get_latest_profile(conn, user2)

    if not p1:
        console.print(f"[yellow]No profile found for {user1}. Run 'mirror analyze profile' first.[/yellow]")
        return {}
    if not p2:
        console.print(f"[yellow]No profile found for {user2}. Run 'mirror analyze profile' first.[/yellow]")
        return {}

    pd1 = p1["profile_data"]
    pd2 = p2["profile_data"]

    comparison = _build_comparison(user1, user2, pd1, pd2)
    _print_comparison(user1, user2, pd1, pd2, comparison)

    # Save comparison JSON
    out_path = Path(__file__).parent.parent.parent / "data" / "profiles" / f"compare_{user1}_vs_{user2}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(comparison, indent=2, default=str))

    return comparison


def _build_comparison(user1: str, user2: str, pd1: dict, pd2: dict) -> dict:
    """Build the structured comparison dict."""
    cats1 = {c["label"]: c["weight"] for c in pd1.get("primary_categories", [])}
    cats2 = {c["label"]: c["weight"] for c in pd2.get("primary_categories", [])}

    overlap = set(cats1.keys()) & set(cats2.keys())
    only1 = set(cats1.keys()) - set(cats2.keys())
    only2 = set(cats2.keys()) - set(cats1.keys())

    # Cosine similarity over shared category space
    all_cats = sorted(set(cats1.keys()) | set(cats2.keys()))
    v1 = np.array([cats1.get(c, 0) for c in all_cats])
    v2 = np.array([cats2.get(c, 0) for c in all_cats])
    norm = (np.linalg.norm(v1) * np.linalg.norm(v2))
    cosine_sim = float(np.dot(v1, v2) / norm) if norm > 0 else 0.0

    # Mood vectors
    mood1 = _dim_pcts(pd1, "mood")
    mood2 = _dim_pcts(pd2, "mood")
    mood_sim = _cosine(mood1, mood2)

    # Intent vectors
    intent1 = _dim_pcts(pd1, "intent")
    intent2 = _dim_pcts(pd2, "intent")
    intent_sim = _cosine(intent1, intent2)

    # Style vectors
    style1 = _dim_pcts(pd1, "visual_style")
    style2 = _dim_pcts(pd2, "visual_style")
    style_sim = _cosine(style1, style2)

    e1 = pd1.get("engagement_analysis", {})
    e2 = pd2.get("engagement_analysis", {})
    b1 = pd1.get("engagement_patterns", {})
    b2 = pd2.get("engagement_patterns", {})
    t1 = pd1.get("temporal_patterns", {})
    t2 = pd2.get("temporal_patterns", {})

    # Biggest divergences
    divergences = []
    for cat in all_cats:
        w1 = cats1.get(cat, 0)
        w2 = cats2.get(cat, 0)
        diff = abs(w1 - w2)
        if diff > 0.03:
            who = user1 if w1 > w2 else user2
            divergences.append({"category": cat, "diff": round(diff, 3), "dominant": who})
    divergences.sort(key=lambda x: -x["diff"])

    return {
        "user1": user1,
        "user2": user2,
        "content_similarity": round(cosine_sim * 100, 1),
        "mood_similarity": round(mood_sim * 100, 1),
        "intent_similarity": round(intent_sim * 100, 1),
        "style_similarity": round(style_sim * 100, 1),
        "overall_similarity": round(np.mean([cosine_sim, mood_sim, intent_sim, style_sim]) * 100, 1),
        "overlapping_categories": sorted(overlap),
        f"only_{user1}": {c: cats1[c] for c in sorted(only1, key=lambda x: -cats1[x])},
        f"only_{user2}": {c: cats2[c] for c in sorted(only2, key=lambda x: -cats2[x])},
        "biggest_divergences": divergences[:8],
        "behavioral": {
            user1: {
                "reels": e1.get("total_reels", 0),
                "skip_rate": b1.get("skip_rate", 0),
                "avg_dwell": b1.get("avg_dwell_sec", 0),
                "coherence": pd1.get("coherence_score", 0),
                "decay": t1.get("engagement_decay_pct", 0),
                "max_skip_streak": t1.get("max_skip_streak", 0),
                "vulnerabilities": pd1.get("vulnerability_assessment", {}).get("total_vulnerabilities", 0),
            },
            user2: {
                "reels": e2.get("total_reels", 0),
                "skip_rate": b2.get("skip_rate", 0),
                "avg_dwell": b2.get("avg_dwell_sec", 0),
                "coherence": pd2.get("coherence_score", 0),
                "decay": t2.get("engagement_decay_pct", 0),
                "max_skip_streak": t2.get("max_skip_streak", 0),
                "vulnerabilities": pd2.get("vulnerability_assessment", {}).get("total_vulnerabilities", 0),
            },
        },
    }


def _print_comparison(user1: str, user2: str, pd1: dict, pd2: dict, comp: dict):
    """Rich terminal output for the comparison."""
    b1 = comp["behavioral"][user1]
    b2 = comp["behavioral"][user2]

    # Header
    console.print()
    console.print(Panel(
        f"[bold]{user1}[/bold] vs [bold]{user2}[/bold]\n"
        f"Two feeds. Two funnels. Same algorithm.",
        border_style="green",
        title="Mirror Comparison",
    ))

    # --- Similarity scores ---
    console.print("\n[bold]SIMILARITY[/bold]")
    _sim_bar("Content", comp["content_similarity"])
    _sim_bar("Mood", comp["mood_similarity"])
    _sim_bar("Intent", comp["intent_similarity"])
    _sim_bar("Visual style", comp["style_similarity"])
    console.print(f"  {'OVERALL':20s} [bold]{comp['overall_similarity']:.0f}%[/bold]")

    # --- Behavioral side-by-side ---
    console.print(f"\n[bold]BEHAVIOR[/bold]")
    table = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    table.add_column("", style="dim", width=22)
    table.add_column(user1, justify="right", width=12)
    table.add_column(user2, justify="right", width=12)
    table.add_column("", width=30)

    table.add_row("Reels analyzed", str(b1["reels"]), str(b2["reels"]), "")
    table.add_row("Avg dwell", f"{b1['avg_dwell']:.1f}s", f"{b2['avg_dwell']:.1f}s",
                  _arrow_note(b1["avg_dwell"], b2["avg_dwell"], "more patient", "more patient"))
    table.add_row("Skip rate", f"{b1['skip_rate']:.0%}", f"{b2['skip_rate']:.0%}",
                  _arrow_note(b1["skip_rate"], b2["skip_rate"], "pickier", "pickier"))
    table.add_row("Engagement decay", f"{b1['decay']:.0f}%", f"{b2['decay']:.0f}%",
                  _arrow_note(abs(b1["decay"]), abs(b2["decay"]), "more doom-scroll", "more doom-scroll"))
    table.add_row("Max skip streak", str(b1["max_skip_streak"]), str(b2["max_skip_streak"]), "")
    table.add_row("Coherence", f"{b1['coherence']:.0f}%", f"{b2['coherence']:.0f}%",
                  _arrow_note(b1["coherence"], b2["coherence"], "more mapped", "more mapped"))
    table.add_row("Vulnerabilities", str(b1["vulnerabilities"]), str(b2["vulnerabilities"]),
                  _arrow_note(b1["vulnerabilities"], b2["vulnerabilities"], "more exposed", "more exposed"))

    console.print(table)

    # --- Content identity side-by-side ---
    cats1 = {c["label"]: c["weight"] for c in pd1.get("primary_categories", [])}
    cats2 = {c["label"]: c["weight"] for c in pd2.get("primary_categories", [])}
    all_cats = sorted(set(cats1.keys()) | set(cats2.keys()),
                      key=lambda x: max(cats1.get(x, 0), cats2.get(x, 0)), reverse=True)

    console.print(f"\n[bold]CONTENT IDENTITY[/bold]")
    ct = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    ct.add_column("", width=18)
    ct.add_column(user1, justify="right", width=8)
    ct.add_column("", width=20)
    ct.add_column(user2, justify="right", width=8)
    ct.add_column("", width=20)

    for cat in all_cats[:12]:
        w1 = cats1.get(cat, 0)
        w2 = cats2.get(cat, 0)
        bar1 = _bar(w1, 18)
        bar2 = _bar(w2, 18)
        style = ""
        if w1 > 0 and w2 == 0:
            style = f"[cyan]only {user1}[/cyan]"
        elif w2 > 0 and w1 == 0:
            style = f"[magenta]only {user2}[/magenta]"

        row_cat = f"[cyan]{cat}[/cyan]" if w1 > 0 and w2 == 0 else \
                  f"[magenta]{cat}[/magenta]" if w2 > 0 and w1 == 0 else cat

        ct.add_row(row_cat,
                   f"{w1:.0%}" if w1 > 0 else "-",
                   bar1 if w1 > 0 else "",
                   f"{w2:.0%}" if w2 > 0 else "-",
                   bar2 if w2 > 0 else "")

    console.print(ct)

    # --- Mood comparison ---
    mood1 = _dim_pcts(pd1, "mood")
    mood2 = _dim_pcts(pd2, "mood")
    all_moods = sorted(set(mood1.keys()) | set(mood2.keys()),
                       key=lambda x: max(mood1.get(x, 0), mood2.get(x, 0)), reverse=True)

    console.print(f"\n[bold]MOOD SIGNATURE[/bold]")
    mt = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    mt.add_column("", width=18)
    mt.add_column(user1, justify="right", width=8)
    mt.add_column(user2, justify="right", width=8)
    mt.add_column("", width=30)

    for mood in all_moods[:8]:
        v1 = mood1.get(mood, 0)
        v2 = mood2.get(mood, 0)
        delta = ""
        if abs(v1 - v2) > 10:
            who = user1 if v1 > v2 else user2
            delta = f"[dim]{who} +{abs(v1-v2):.0f}pp[/dim]"
        mt.add_row(mood, f"{v1:.0f}%", f"{v2:.0f}%", delta)

    console.print(mt)

    # --- What holds each person ---
    console.print(f"\n[bold]WHAT HOLDS YOU (10s+ linger)[/bold]")
    l1 = pd1.get("engagement_analysis", {}).get("what_you_linger_on", {}).get("content", {})
    l2 = pd2.get("engagement_analysis", {}).get("what_you_linger_on", {}).get("content", {})

    lt = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    lt.add_column(user1, width=30)
    lt.add_column(user2, width=30)

    items1 = list(l1.items())[:5]
    items2 = list(l2.items())[:5]
    max_rows = max(len(items1), len(items2))

    for i in range(max_rows):
        left = f"{items1[i][0]} ({items1[i][1]:.0f}%)" if i < len(items1) else ""
        right = f"{items2[i][0]} ({items2[i][1]:.0f}%)" if i < len(items2) else ""
        lt.add_row(left, right)

    console.print(lt)

    # --- Biggest divergences ---
    divs = comp.get("biggest_divergences", [])
    if divs:
        console.print(f"\n[bold]BIGGEST DIVERGENCES[/bold]")
        for d in divs[:6]:
            dom = d["dominant"]
            other = user2 if dom == user1 else user1
            w_dom = cats1.get(d["category"], 0) if dom == user1 else cats2.get(d["category"], 0)
            w_other = cats2.get(d["category"], 0) if dom == user1 else cats1.get(d["category"], 0)
            if w_other == 0:
                console.print(f"  [bold]{d['category']:18s}[/bold]  {dom} gets this, {other} doesn't")
            else:
                console.print(f"  [bold]{d['category']:18s}[/bold]  {dom} {w_dom:.0%} vs {other} {w_other:.0%}")

    # --- Algorithmic interpretation ---
    console.print(f"\n[bold]WHAT THE ALGORITHM SEES[/bold]")
    _print_interpretation(user1, user2, pd1, pd2, comp)

    # Save location
    out_path = Path(__file__).parent.parent.parent / "data" / "profiles" / f"compare_{user1}_vs_{user2}.json"
    console.print(f"\n[dim]Full comparison: {out_path}[/dim]")


def _print_interpretation(user1: str, user2: str, pd1: dict, pd2: dict, comp: dict):
    """Generate narrative insights about the two profiles."""
    b1 = comp["behavioral"][user1]
    b2 = comp["behavioral"][user2]
    items = []

    # Similarity read
    sim = comp["overall_similarity"]
    if sim > 70:
        items.append(
            f"The algorithm sees you as similar ({sim:.0f}% overlap). "
            "You're in the same engagement funnel. Similar ads, similar rabbit holes."
        )
    elif sim > 40:
        items.append(
            f"Partial overlap ({sim:.0f}%). The algorithm has placed you in "
            "some of the same buckets but is steering you down different paths."
        )
    else:
        items.append(
            f"Low similarity ({sim:.0f}%). The algorithm treats you as fundamentally "
            "different consumers. You would barely recognize each other's feeds."
        )

    # Behavioral contrast
    sr1 = b1["skip_rate"]
    sr2 = b2["skip_rate"]
    if abs(sr1 - sr2) > 0.2:
        watcher = user1 if sr1 < sr2 else user2
        skipper = user2 if sr1 < sr2 else user1
        items.append(
            f"{watcher} watches almost everything shown. {skipper} rejects aggressively. "
            f"The algorithm has an easier time mapping {watcher} — every view is signal. "
            f"With {skipper}, it's still probing."
        )

    # Doom-scroll contrast
    d1 = abs(b1["decay"])
    d2 = abs(b2["decay"])
    if d1 > 20 or d2 > 20:
        scroller = user1 if d1 > d2 else user2
        other = user2 if d1 > d2 else user1
        decay_val = max(d1, d2)
        items.append(
            f"{scroller} shows a {decay_val:.0f}% engagement decay over a session — "
            "classic doom-scrolling. Each reel holds them less but they don't stop. "
            f"{other} maintains steadier engagement."
        )

    # Shared categories, different moods
    shared = comp.get("overlapping_categories", [])
    mood1 = _dim_pcts(pd1, "mood")
    mood2 = _dim_pcts(pd2, "mood")
    top_mood1 = max(mood1, key=mood1.get) if mood1 else None
    top_mood2 = max(mood2, key=mood2.get) if mood2 else None
    if shared and top_mood1 and top_mood2 and top_mood1 != top_mood2:
        items.append(
            f"You share categories ({', '.join(shared[:3])}), but the emotional register "
            f"is different: {user1}'s feed is {top_mood1}, {user2}'s is {top_mood2}. "
            "Same topics, different emotional funnels."
        )

    # Vulnerability gap
    v1 = b1["vulnerabilities"]
    v2 = b2["vulnerabilities"]
    if abs(v1 - v2) >= 2:
        exposed = user1 if v1 > v2 else user2
        guarded = user2 if v1 > v2 else user1
        items.append(
            f"{exposed} has more algorithmic vulnerabilities ({max(v1,v2)} vs {min(v1,v2)}). "
            f"The platform has more levers to pull on {exposed}."
        )

    # Coherence contrast
    c1 = b1["coherence"]
    c2 = b2["coherence"]
    if c1 < 15 and c2 < 15:
        items.append(
            "Both profiles are low-coherence — the algorithm hasn't locked either of you in yet. "
            "This is the window to disrupt it before the model solidifies."
        )
    elif abs(c1 - c2) > 15:
        mapped = user1 if c1 > c2 else user2
        opaque = user2 if c1 > c2 else user1
        items.append(
            f"The algorithm knows {mapped} ({max(c1,c2):.0f}% coherence) much better than "
            f"{opaque} ({min(c1,c2):.0f}%). {mapped} is more predictable — "
            "the algorithm barely has to work to keep them engaged."
        )

    for item in items:
        console.print(f"\n  {item}")


def _dim_pcts(profile: dict, dimension: str) -> dict:
    """Extract {value: pct} dict for a content dimension."""
    bd = profile.get("content_breakdown", {}).get(dimension, {})
    return {k: v.get("pct", 0) for k, v in bd.items()}


def _cosine(d1: dict, d2: dict) -> float:
    """Cosine similarity between two {label: value} dicts."""
    keys = sorted(set(d1.keys()) | set(d2.keys()))
    if not keys:
        return 0.0
    v1 = np.array([d1.get(k, 0) for k in keys])
    v2 = np.array([d2.get(k, 0) for k in keys])
    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / norm) if norm > 0 else 0.0


def _bar(weight: float, max_width: int = 20) -> str:
    """Render a simple text bar."""
    filled = int(weight * max_width * 5)  # scale up since weights are small
    filled = min(filled, max_width)
    return "#" * filled


def _sim_bar(label: str, pct: float):
    """Print a labeled similarity bar."""
    filled = int(pct / 100 * 30)
    bar = "#" * filled + "." * (30 - filled)
    color = "green" if pct > 60 else "yellow" if pct > 30 else "red"
    console.print(f"  {label:20s} [{color}]{bar}[/{color}] {pct:.0f}%")


def _arrow_note(v1: float, v2: float, label_if_1_higher: str, label_if_2_higher: str) -> str:
    """Return a dim note indicating who's higher."""
    if abs(v1 - v2) < 0.01:
        return ""
    if v1 > v2:
        return f"[dim]<-- {label_if_1_higher}[/dim]"
    return f"[dim]--> {label_if_2_higher}[/dim]"
