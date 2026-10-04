"""
Visual waves: clusters of visually and textually similar reels that recur across sessions.

A wave is the unit of analysis for Mirror as the visual layer of the map. It is a
cluster in the fused CLIP space (image + caption/OCR/transcript text), computed over
every embedded reel a participant has, across all sessions and both sources
(browser and phone). Nothing is dropped: noise stays as the "unclustered" row.

Two numbers per wave carry the signal:
    dwell_share vs reel_share   linger: a wave that holds more of the dwell than of
                                the reels is one the thumb pauses on
    per_session_counts          momentum at any timescale, including waves that fade

Labels are provisional. The human renames them (`mirror waves rename`).
Wave IDs are not stable across runs; see docs/DECISIONS.md.

Scope: one algorithm's slice for one person. Not a sample of culture.
"""

import math
import re
from collections import Counter

import numpy as np
from rich.console import Console

from mirror.db.models import (
    get_connection, get_all_reels, get_all_sessions, get_participant_text_clips,
    add_wave_run, add_reel_waves, add_wave,
)

console = Console()

UNCLUSTERED_LABEL = "unclustered"
MAX_REPRESENTATIVES = 12
SMALL_N_WARNING = 30

_STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers herself him himself his how i if in
into is it its itself just me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your yours
yourself yourselves get got like one also really dont im its thats youre ive ill
new via amp http https www com
el la los las un una unos unas de del y o que en por para con sin se su sus es al lo le
mi tu yo como pero mas muy ya este esta esto eso
account original audio reel reels video follow link bio
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9_'À-ɏ]+")


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def tokenize(text: str) -> set[str]:
    """Lowercased content terms of a text, '#' dropped, stopwords removed (per-reel set)."""
    if not text:
        return set()
    text = text.lower().replace("#", " ").replace("[account]", " ")
    terms = set()
    for tok in _TOKEN_RE.findall(text):
        tok = tok.strip("'_")
        if len(tok) < 3 or tok.isdigit() or tok in _STOPWORDS:
            continue
        terms.add(tok)
    return terms


def contrast_terms(wave_docs: list[set[str]], all_docs: list[set[str]], k: int = 3,
                   min_lift: float = 1.5) -> list[str]:
    """Top-k terms by frequency contrast: share of the wave's reels that use a term,
    weighted by how much more often it appears in the wave than across all reels.
    A term must be at least min_lift times as common in the wave as overall, so
    words every reel shares never name a wave."""
    if not wave_docs or not all_docs:
        return []
    n_wave, n_all = len(wave_docs), len(all_docs)
    wave_df = Counter(t for d in wave_docs for t in d)
    all_df = Counter(t for d in all_docs for t in d)
    min_support = 2 if n_wave >= 4 else 1
    scored = []
    for term, c in wave_df.items():
        if c < min_support:
            continue
        p_wave = c / n_wave
        p_all = (all_df[term] + 1) / (n_all + 2)
        if p_wave < min_lift * p_all:
            continue
        scored.append((p_wave * math.log(p_wave / p_all), c, term))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [t for _, _, t in scored[:k]]


def fuse_embedding(image: np.ndarray, text_rows: dict[str, np.ndarray],
                   text_weight: float = 0.5) -> np.ndarray:
    """L2-normalize(image + text_weight * text).

    text = the caption embedding if present, else the normalized mean of the OCR and
    transcript embeddings that exist, else nothing (image only).
    """
    img = _normalize(np.asarray(image, dtype=np.float32))
    text = None
    if "caption" in text_rows:
        text = _normalize(np.asarray(text_rows["caption"], dtype=np.float32))
    else:
        parts = [_normalize(np.asarray(text_rows[s], dtype=np.float32))
                 for s in ("ocr", "transcript") if s in text_rows]
        if parts:
            text = _normalize(np.mean(parts, axis=0))
    if text is None or text_weight == 0:
        return img
    return _normalize(img + text_weight * text)


def auto_label(image_centroid: np.ndarray, wave_docs: list[set[str]],
               all_docs: list[set[str]]) -> str:
    """"dance, fitness · mewing / jawline / glowup": top-2 CLIP zero-shot matches of the
    centroid against the content prompts, then the top-3 contrast terms."""
    visual = []
    try:
        from mirror.utils import vision
        scores = vision.zero_shot_scores(image_centroid)
        visual = list(scores.keys())[:2]
    except Exception as e:  # labeling must never break a run
        console.print(f"[dim]Zero-shot labeling unavailable ({e})[/dim]")
    terms = contrast_terms(wave_docs, all_docs, k=3)
    label = ", ".join(visual) if visual else "wave"
    if terms:
        label += " · " + " / ".join(terms)
    return label


def demote_outliers(fused: np.ndarray, labels: np.ndarray, min_cluster_size: int,
                    mad_k: float = 5.0, mad_floor: float = 0.02) -> np.ndarray:
    """Return labels with strays moved to noise (-1).

    UMAP pulls unrelated points toward the nearest cluster before HDBSCAN sees
    them, so stray reels end up inside waves instead of in the unclustered row.
    In the original fused space those strays sit far from their wave's centroid.
    A member is demoted when its cosine similarity to the centroid falls below
    median - mad_k * MAD (scaled, floored) for that wave. The rule is relative,
    so it adapts to CLIP's high baseline similarity. A wave left with fewer than
    min_cluster_size reels dissolves into noise.
    """
    labels = labels.copy()
    for wave_id in sorted(set(labels.tolist()) - {-1}):
        idx = np.where(labels == wave_id)[0]
        centroid = _normalize(fused[idx].mean(axis=0))
        sims = fused[idx] @ centroid
        med = float(np.median(sims))
        mad = 1.4826 * float(np.median(np.abs(sims - med)))
        threshold = med - mad_k * max(mad, mad_floor)
        labels[idx[sims < threshold]] = -1
        if (labels == wave_id).sum() < max(2, min_cluster_size):
            labels[labels == wave_id] = -1
    return labels


def chronological_session_ids(reels: list[dict], sessions: dict[int, dict]) -> list[int]:
    """Session ids that appear among the reels, oldest first."""
    return sorted({r["session_id"] for r in reels},
                  key=lambda sid: (sessions.get(sid, {}).get("session_date") or "", sid))


def summarize_waves(reels: list[dict], labels: np.ndarray, vectors: np.ndarray,
                    dwell: np.ndarray, total_dwell: float, n_total: int,
                    sessions: dict[int, dict], session_order: list[int], label_for,
                    unclustered_label: str = UNCLUSTERED_LABEL) -> list[dict]:
    """One summary dict per wave id in labels (noise as the unclustered row).

    Shares are relative to total_dwell and n_total, which may cover more reels than
    are clustered here (the discourse layer counts its "no words" reels in both).
    label_for(wave_id, member_indices) names a real wave.
    """
    waves = []
    for wave_id in sorted(set(labels.tolist()), key=lambda w: (w == -1, w)):
        idx = np.where(labels == wave_id)[0]
        members = [reels[i] for i in idx]

        counts = Counter(m["session_id"] for m in members)
        per_session = {str(sid): int(counts.get(sid, 0)) for sid in session_order}
        present = [sid for sid in session_order if counts.get(sid)]
        first_seen = sessions.get(present[0], {}).get("session_date") if present else None
        last_seen = sessions.get(present[-1], {}).get("session_date") if present else None

        centroid = _normalize(vectors[idx].mean(axis=0))
        sims = vectors[idx] @ centroid
        reps = [members[j]["id"] for j in np.argsort(-sims)[:MAX_REPRESENTATIVES]]

        waves.append({
            "wave_id": int(wave_id),
            "auto_label": unclustered_label if wave_id == -1 else label_for(int(wave_id), idx),
            "reel_count": len(idx),
            "session_count": len(present),
            "first_seen": first_seen,
            "last_seen": last_seen,
            "per_session_counts": per_session,
            "dwell_share": float(dwell[idx].sum() / total_dwell) if total_dwell > 0 else 0.0,
            "reel_share": len(idx) / n_total if n_total else 0.0,
            "representative_reel_ids": reps,
            "centroid": centroid.tolist(),
        })
    return waves


def store_wave_run(participant_id: str, params: dict, n_reels: int, n_waves: int,
                   noise_count: int, assignments: list[tuple], waves: list[dict],
                   db_path=None) -> int:
    """Write a run, its reel assignments (reel_id, wave_id, x, y), and its waves."""
    with get_connection(db_path) as conn:
        run_id = add_wave_run(conn, participant_id, params, n_reels, n_waves, noise_count)
        add_reel_waves(conn, run_id, assignments)
        for w in waves:
            add_wave(conn, run_id, **w)
    return run_id


def compute_visual_waves(participant_id: str, min_cluster_size: int = 5,
                         text_weight: float = 0.5, db_path=None) -> dict:
    """Cluster every embedded reel of a participant into visual waves and store the run.

    Returns a summary dict with run_id, n_reels, n_waves, noise_count, and waves.
    """
    from mirror.utils.clustering import cluster_waves

    with get_connection(db_path) as conn:
        reels = [r for r in get_all_reels(conn, participant_id) if r.get("embedding")]
        sessions = {s["id"]: s for s in get_all_sessions(conn, participant_id)}
        text_rows: dict[int, dict] = {}
        texts: dict[int, list[str]] = {}
        for row in get_participant_text_clips(conn, participant_id):
            texts.setdefault(row["reel_id"], []).append(row["text"])
            if row.get("embedding"):
                text_rows.setdefault(row["reel_id"], {})[row["text_source"]] = row["embedding"]

    n = len(reels)
    params = {"layer": "visual", "min_cluster_size": min_cluster_size,
              "text_weight": text_weight, "cluster_dims": 10, "outlier_mad_k": 5.0}
    if n == 0:
        console.print(
            f"[yellow]No reels with image embeddings for '{participant_id}'. "
            f"Ingest sessions first (mirror ingest browser / mirror watch).[/yellow]"
        )
        return {"run_id": None, "n_reels": 0, "n_waves": 0, "noise_count": 0, "waves": []}
    if n < SMALL_N_WARNING:
        console.print(
            f"[yellow]Only {n} reels with image embeddings. Waves will be unstable "
            f"until there are more sessions; running anyway.[/yellow]"
        )

    image = np.stack([_normalize(np.asarray(r["embedding"], dtype=np.float32)) for r in reels])
    fused = np.stack([
        fuse_embedding(image[i], text_rows.get(r["id"], {}), text_weight)
        for i, r in enumerate(reels)
    ])

    result = cluster_waves(fused, min_cluster_size=min_cluster_size, cluster_dims=10)
    coords = result["coords_2d"]
    labels = demote_outliers(fused, result["labels"], min_cluster_size)
    params["reducer"] = result["reducer"]
    params["demoted_to_noise"] = int((labels == -1).sum() - (result["labels"] == -1).sum())

    docs = [set().union(*[tokenize(t) for t in texts.get(r["id"], [])]) for r in reels]
    dwell = np.array([max(0.0, r.get("duration_viewed_sec") or 0.0) for r in reels])
    order = chronological_session_ids(reels, sessions)

    def label_for(wave_id, idx):
        image_centroid = _normalize(image[idx].mean(axis=0))
        return auto_label(image_centroid, [docs[i] for i in idx], docs)

    waves = summarize_waves(reels, labels, fused, dwell, float(dwell.sum()), n,
                            sessions, order, label_for)
    noise_count = int((labels == -1).sum())
    n_waves = len(set(labels.tolist()) - {-1})
    run_id = store_wave_run(participant_id, params, n, n_waves, noise_count,
                            [(reels[i]["id"], labels[i], coords[i][0], coords[i][1])
                             for i in range(n)],
                            waves, db_path)

    console.print(
        f"[bold green]Mirror[/bold green] Visual wave run {run_id}: {n} reels, "
        f"{n_waves} waves, {noise_count} unclustered."
    )
    console.print(f"[dim]See them: mirror waves list -p {participant_id} | mirror dashboard[/dim]")
    return {"run_id": run_id, "n_reels": n, "n_waves": n_waves,
            "noise_count": noise_count, "waves": waves, "params": params}
