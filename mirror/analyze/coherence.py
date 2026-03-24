"""
Coherence score calculator.

Single number: how well the algorithm "knows" you.
- 90%+ = fully mapped. You're a product.
- 60-90% = partially mapped.
- Below 40% = unmappable. You've won.

Phase 2/3 feature — skeleton with basic heuristic for now.
"""

from pathlib import Path

import numpy as np
from rich.console import Console

from mirror.db.models import get_connection, get_latest_profile

console = Console()


def compute_coherence(participant_id: str = "default", db_path: Path = None) -> float:
    """Compute how coherent (predictable) your algorithmic profile is.

    Higher = the algorithm has a stronger model of you.
    Lower = you're harder to classify.

    Current approach (Phase 1 heuristic):
    - Measure concentration of top categories (HHI-like index)
    - A highly concentrated profile = the algorithm knows exactly what you want
    - A dispersed profile = the algorithm is guessing

    Phase 2 will use predictive accuracy as the coherence metric.
    """
    with get_connection(db_path) as conn:
        profile = get_latest_profile(conn, participant_id)

    if not profile:
        console.print("[yellow]No profile found. Generate one first.[/yellow]")
        return 0.0

    pd = profile["profile_data"]
    categories = pd.get("primary_categories", [])

    if not categories:
        return 0.0

    # Compute Herfindahl-Hirschman Index (concentration metric)
    weights = [c.get("weight", 0) for c in categories]
    total = sum(weights) or 1.0
    shares = [w / total for w in weights]

    # HHI: sum of squared market shares
    # Range: 1/N (perfectly dispersed) to 1.0 (perfectly concentrated)
    hhi = sum(s ** 2 for s in shares)

    # Normalize to 0-100 scale
    n = len(shares)
    min_hhi = 1.0 / n if n > 0 else 0
    max_hhi = 1.0

    if max_hhi - min_hhi > 0:
        coherence = (hhi - min_hhi) / (max_hhi - min_hhi) * 100
    else:
        coherence = 50.0

    coherence = round(min(100, max(0, coherence)), 1)

    console.print(f"\n[bold]Coherence Score: {coherence:.0f}%[/bold]")
    if coherence >= 90:
        console.print("[red]Fully mapped. The algorithm serves exactly what you'll engage with. You're a product.[/red]")
    elif coherence >= 60:
        console.print("[yellow]Partially mapped. Some surprise content, but the algorithm has a model.[/yellow]")
    elif coherence >= 40:
        console.print("[green]Getting noisy. The algorithm is less certain about you.[/green]")
    else:
        console.print("[bold green]Unmappable. The algorithm is guessing. You've won.[/bold green]")

    return coherence
