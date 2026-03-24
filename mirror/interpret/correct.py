"""
mirror/interpret/correct.py

Review and correct interpretive annotations. The feedback loop.

After annotation, the participant reviews and corrects readings via CLI.
Corrections accumulate over time and enable:
  1. Prompt refinement (systematic error detection)
  2. Few-shot examples (best-corrected annotations become prompt examples)
  3. Vocabulary absorption (user's theoretical vocabulary enters the lexicon)
  4. Ground truth for contrastive model (corrected = human-validated signal)
  5. Pattern surfacing (20+ similar corrections trigger explicit notification)
"""

import json
import logging
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()
logger = logging.getLogger(__name__)

# Minimum correction count before surfacing a recurring pattern
_PATTERN_THRESHOLD = 20


def review_session(conn, session_id: int) -> None:
    """Interactive review of annotations for a session.

    Rich-formatted display: annotation fields + action prompt.
    User can:
      [a] Accept
      [e] Edit (opens $EDITOR with annotation JSON)
      [r] Reject (mark as bad reading, excluded from training signal)
      [n] Add note (freeform text attached to annotation)
      [s] Skip (move to next without action)
      [q] Quit review
    """
    from mirror.db.models import (
        get_session_annotations, get_session_reels,
        add_annotation_correction,
    )

    annotations = get_session_annotations(conn, session_id)
    reels = get_session_reels(conn, session_id)

    if not annotations:
        console.print(f"[yellow]No annotations found for session {session_id}.[/yellow]")
        console.print("  Run [bold]mirror interpret annotate --session "
                       f"{session_id}[/bold] first.")
        return

    # Build reel lookup
    reel_lookup = {r["id"]: r for r in reels}

    console.print(
        f"\n[bold green]Mirror[/bold green] Annotation Review — "
        f"session {session_id} ({len(annotations)} annotations)"
    )
    console.print("  Commands: [a]ccept  [e]dit  [r]eject  [n]ote  [s]kip  [q]uit\n")

    accepted = 0
    edited = 0
    rejected = 0
    noted = 0

    for i, ann in enumerate(annotations):
        reel_idx = ann.get("reel_index", "?")
        reel_id = ann.get("reel_id")
        reel = reel_lookup.get(reel_id, {})

        # Display annotation
        _display_annotation(ann, reel, i + 1, len(annotations))

        # Action loop
        while True:
            try:
                action = console.input(
                    "\n  [bold cyan]Action[/bold cyan] "
                    "([a]ccept/[e]dit/[r]eject/[n]ote/[s]kip/[q]uit): "
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Review ended.[/dim]")
                return

            if action in ("a", "accept"):
                accepted += 1
                console.print("  [green]✓ Accepted[/green]")
                break

            elif action in ("e", "edit"):
                changes = _edit_annotation(ann)
                if changes:
                    for field, (old_val, new_val) in changes.items():
                        add_annotation_correction(
                            conn, ann["id"], field,
                            str(old_val), str(new_val),
                        )
                        # Update the annotation in DB
                        _update_annotation_field(conn, ann["id"], field, new_val)
                    conn.commit()
                    edited += 1
                    console.print(f"  [yellow]✎ Edited {len(changes)} field(s)[/yellow]")
                else:
                    console.print("  [dim]No changes made.[/dim]")
                break

            elif action in ("r", "reject"):
                add_annotation_correction(
                    conn, ann["id"], "_rejected",
                    "false", "true",
                    correction_note="Rejected: bad reading",
                )
                conn.commit()
                rejected += 1
                console.print("  [red]✗ Rejected[/red]")
                break

            elif action in ("n", "note"):
                try:
                    note = console.input("  Note: ").strip()
                except (EOFError, KeyboardInterrupt):
                    continue
                if note:
                    add_annotation_correction(
                        conn, ann["id"], "_note",
                        "", note,
                        correction_note=note,
                    )
                    conn.commit()
                    noted += 1
                    console.print(f"  [blue]📝 Note saved[/blue]")
                break

            elif action in ("s", "skip"):
                break

            elif action in ("q", "quit"):
                console.print("\n[dim]Review ended.[/dim]")
                _print_review_summary(accepted, edited, rejected, noted, i + 1)
                return

            else:
                console.print("  [dim]Unknown command. Use a/e/r/n/s/q.[/dim]")

    _print_review_summary(accepted, edited, rejected, noted, len(annotations))

    # Check for recurring patterns
    _check_correction_patterns(conn)


def prompt_report(conn) -> None:
    """Generate a full summary of correction patterns, frequency,
    and suggested prompt adjustments.

    This is the document the user reviews before committing to a
    prompt version bump.
    """
    from mirror.db.models import get_annotation_corrections

    corrections = get_annotation_corrections(conn)
    if not corrections:
        console.print("[dim]No corrections found yet.[/dim]")
        return

    console.print(
        Panel(
            "[bold]Annotation Correction Report[/bold]\n"
            "Patterns in how you've corrected the interpretive engine.",
            border_style="green",
        )
    )

    # Group by field
    field_counts = Counter(c["field_corrected"] for c in corrections)

    table = Table(title="Corrections by Field", show_header=True)
    table.add_column("Field", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("", width=30)

    total = sum(field_counts.values())
    for field, count in field_counts.most_common():
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        table.add_row(field, str(count), bar)

    console.print(table)

    # Value-level patterns (e.g., "health content" → "body governance" 14 times)
    value_patterns = Counter()
    for c in corrections:
        if c["field_corrected"].startswith("_"):
            continue  # Skip meta-corrections (rejected, notes)
        key = f'{c["field_corrected"]}: "{c["original_value"]}" → "{c["corrected_value"]}"'
        value_patterns[key] += 1

    if value_patterns:
        console.print("\n[bold]Recurring Value Changes[/bold]")
        recurring = [(k, v) for k, v in value_patterns.most_common() if v >= 3]
        if recurring:
            for pattern, count in recurring:
                icon = "[red]!" if count >= _PATTERN_THRESHOLD else "[yellow]~"
                console.print(f"  {icon}[/] {pattern} ({count}x)")
        else:
            console.print("  [dim]No patterns with 3+ occurrences yet.[/dim]")

    # Rejection rate
    rejections = sum(1 for c in corrections if c["field_corrected"] == "_rejected")
    notes = sum(1 for c in corrections if c["field_corrected"] == "_note")
    edits = total - rejections - notes

    console.print(f"\n[bold]Summary[/bold]")
    console.print(f"  Total corrections: {total}")
    console.print(f"  Field edits: {edits}")
    console.print(f"  Rejections: {rejections}")
    console.print(f"  Notes: {notes}")

    if value_patterns:
        high_freq = [k for k, v in value_patterns.items() if v >= _PATTERN_THRESHOLD]
        if high_freq:
            console.print(
                f"\n[bold yellow]⚠ {len(high_freq)} pattern(s) exceed "
                f"threshold ({_PATTERN_THRESHOLD}+).[/bold yellow]"
            )
            console.print("  Consider incorporating these into the next prompt version.")
            console.print("  Current prompt version: v1.0")

    console.print(
        "\n  [dim]This report is advisory. Prompt changes are manual and versioned.[/dim]"
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _display_annotation(ann: dict, reel: dict, index: int, total: int) -> None:
    """Display a single annotation with Rich formatting."""
    reel_idx = ann.get("reel_index", "?")
    confidence = ann.get("confidence", 0)

    # Confidence color
    if confidence >= 0.9:
        conf_style = "bold green"
    elif confidence >= 0.7:
        conf_style = "yellow"
    elif confidence >= 0.5:
        conf_style = "red"
    else:
        conf_style = "bold red"

    # Header
    console.print(f"\n{'─' * 70}")
    console.print(
        f"  [bold]Reel {reel_idx + 1 if isinstance(reel_idx, int) else reel_idx}[/bold] "
        f"({index}/{total})  "
        f"[{conf_style}]confidence: {confidence:.2f}[/{conf_style}]  "
        f"model: {ann.get('model_used', '?')}"
    )

    # Thumbnail path hint
    thumb = reel.get("thumbnail_path")
    if thumb and Path(thumb).exists():
        console.print(f"  [dim]thumbnail: {thumb}[/dim]")

    console.print()

    # Surface → Structure
    console.print(f"  [bold cyan]Surface:[/bold cyan]     {ann.get('surface_description', '?')}")
    console.print(f"  [bold cyan]Structure:[/bold cyan]   {ann.get('structural_function', '?')}")

    # Interpretive reading
    console.print(f"\n  [bold]Reading:[/bold]")
    reading = ann.get("interpretive_reading", "")
    # Word-wrap at ~68 chars
    for line in _wrap_text(reading, 68):
        console.print(f"    {line}")

    # Layer + affect
    console.print(
        f"\n  [bold]Layer:[/bold] {ann.get('content_layer', '?')}  "
        f"[bold]Affect:[/bold] {ann.get('affective_register', '?')}  "
        f"[bold]Irony:[/bold] {ann.get('irony_sincerity', '?')}"
    )

    # Secondary layers
    secondary = ann.get("secondary_layers", [])
    if secondary:
        console.print(f"  [dim]Secondary layers: {', '.join(secondary)}[/dim]")

    # Identity sorting
    identity = ann.get("identity_sorting", {})
    if isinstance(identity, dict):
        console.print(f"  [bold]Audience:[/bold] {identity.get('implied_audience', '?')}")
        console.print(f"  [bold]Identity:[/bold] {identity.get('identity_performed', '?')}")

    # Capital logic
    capital = ann.get("capital_logic")
    if capital:
        console.print(f"  [bold]Capital:[/bold] {capital}")

    # Platform function
    console.print(f"  [bold]Platform:[/bold] {ann.get('platform_function', '?')}")

    # Engagement anomaly
    anomaly = ann.get("engagement_anomaly")
    if anomaly:
        console.print(f"  [bold yellow]Anomaly:[/bold yellow] {anomaly}")

    # Theoretical resonances
    resonances = ann.get("theoretical_resonances", [])
    if resonances:
        console.print(f"  [dim]Resonances:[/dim]")
        for res in resonances:
            if isinstance(res, dict):
                console.print(
                    f"    {res.get('thinker', '?')}: "
                    f"{res.get('concept', '?')} — {res.get('relevance', '')}"
                )

    # Ideological operations
    ops = ann.get("ideological_operations", [])
    if ops:
        console.print(f"  [dim]Operations:[/dim]")
        for op in ops:
            if isinstance(op, dict):
                console.print(f"    • {op.get('operation', '?')}: {op.get('description', '')}")


def _edit_annotation(ann: dict) -> dict | None:
    """Open annotation in $EDITOR, return dict of {field: (old, new)} changes.

    Returns None if no changes were made or editor was closed without saving.
    """
    # Build editable JSON (exclude metadata fields)
    editable_fields = [
        "surface_description", "structural_function", "interpretive_reading",
        "ideological_operations", "affective_register", "identity_sorting",
        "capital_logic", "irony_sincerity", "platform_function",
        "theoretical_resonances", "content_layer", "secondary_layers",
        "engagement_anomaly", "confidence",
    ]

    edit_data = {}
    for field in editable_fields:
        val = ann.get(field)
        edit_data[field] = val

    original_json = json.dumps(edit_data, indent=2, ensure_ascii=False)

    # Write to temp file
    editor = os.environ.get("EDITOR", os.environ.get("VISUAL", "nano"))

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="mirror_annotation_",
        delete=False, encoding="utf-8",
    ) as f:
        f.write(original_json)
        tmp_path = f.name

    try:
        result = subprocess.run([editor, tmp_path])
        if result.returncode != 0:
            console.print(f"  [yellow]Editor exited with code {result.returncode}[/yellow]")
            return None

        # Read back
        edited_json = Path(tmp_path).read_text(encoding="utf-8")

        try:
            edited_data = json.loads(edited_json)
        except json.JSONDecodeError as e:
            console.print(f"  [red]Invalid JSON after editing: {e}[/red]")
            return None

        # Diff
        changes = {}
        for field in editable_fields:
            old_val = edit_data.get(field)
            new_val = edited_data.get(field)
            if old_val != new_val:
                changes[field] = (old_val, new_val)

        return changes if changes else None

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _update_annotation_field(conn, annotation_id: int, field: str, value) -> None:
    """Update a single field in the reel_annotations table."""
    # JSON-encode complex types
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)

    # Only update known columns
    allowed_columns = {
        "surface_description", "structural_function", "interpretive_reading",
        "ideological_operations", "affective_register", "identity_sorting",
        "capital_logic", "irony_sincerity", "platform_function",
        "theoretical_resonances", "content_layer", "secondary_layers",
        "engagement_anomaly", "confidence",
    }

    if field not in allowed_columns:
        logger.warning(f"Cannot update unknown field: {field}")
        return

    conn.execute(
        f"UPDATE reel_annotations SET {field} = ? WHERE id = ?",
        (value, annotation_id),
    )


def _check_correction_patterns(conn) -> None:
    """Check for recurring correction patterns and surface them."""
    from mirror.db.models import get_annotation_corrections

    corrections = get_annotation_corrections(conn)
    if len(corrections) < _PATTERN_THRESHOLD:
        return

    # Count value-level patterns
    value_patterns = Counter()
    for c in corrections:
        if c["field_corrected"].startswith("_"):
            continue
        key = (c["field_corrected"], c["original_value"], c["corrected_value"])
        value_patterns[key] += 1

    # Surface high-frequency patterns
    for (field, orig, corrected), count in value_patterns.most_common():
        if count >= _PATTERN_THRESHOLD:
            console.print(
                f"\n  [bold yellow]⚠ Recurring correction detected:[/bold yellow]"
            )
            console.print(
                f'  You\'ve corrected "{orig}" → "{corrected}" '
                f'in field [cyan]{field}[/cyan] {count} times.'
            )
            console.print(
                "  Consider incorporating this into the next prompt version."
            )
            console.print(
                "  Run: [bold]mirror interpret prompt-report[/bold]"
            )


def _print_review_summary(accepted: int, edited: int, rejected: int,
                           noted: int, reviewed: int) -> None:
    """Print review session summary."""
    console.print(f"\n[bold]Review Summary[/bold]")
    console.print(f"  Reviewed: {reviewed}")
    console.print(f"  Accepted: {accepted}")
    console.print(f"  Edited: {edited}")
    console.print(f"  Rejected: {rejected}")
    console.print(f"  Notes: {noted}")


def _wrap_text(text: str, width: int) -> list[str]:
    """Simple word-wrap for console display."""
    if not text:
        return [""]
    words = text.split()
    lines = []
    current = []
    current_len = 0
    for word in words:
        if current_len + len(word) + 1 > width and current:
            lines.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += len(word) + 1
    if current:
        lines.append(" ".join(current))
    return lines
