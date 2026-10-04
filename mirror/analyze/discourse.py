"""
Discourse waves: clusters of reels that say similar things, across sessions.

The visual layer asks what the feed looks like; this layer asks what it says. A
reel's discourse vector is the mean of its spoken, on-screen, and caption
embeddings (mirror/enrich/discourse.py: multilingual, full-length). Comments are
not part of it: they are what came back, shown beside each wave in the dashboard.

Reels with no words at all (music over a dance, a silent clip) are not dropped.
They form the "no words" row (wave_id -2), so the run still accounts for the
whole feed: how much of the scroll carried a message in words, and how much did
not. Shares in a discourse run are of every reel in the run, worded or not.

Same machinery as visual waves (UMAP -> HDBSCAN, outlier demotion, momentum,
linger); runs are stored in the same tables with params["layer"] = "discourse".
Labels are the wave's most distinctive words; rename with `mirror waves rename`.

Scope: one algorithm's slice for one person. Not a sample of culture.
"""

import numpy as np
from rich.console import Console

from mirror.analyze.waves import (
    SMALL_N_WARNING, _normalize, chronological_session_ids, contrast_terms,
    demote_outliers, store_wave_run, summarize_waves, tokenize,
)
from mirror.db.models import (
    get_connection, get_all_reels, get_all_sessions, get_participant_discourse,
    get_participant_comments,
)

console = Console()

NO_WORDS_ID = -2
NO_WORDS_LABEL = "no words"
MESSAGE_SOURCES = ("spoken", "onscreen", "caption")


def discourse_vector(rows: dict[str, list]) -> np.ndarray | None:
    """Equal-weight mean of the reel's message embeddings (spoken, on-screen,
    caption), normalized. None when the reel says nothing in words."""
    parts = [_normalize(np.asarray(rows[s], dtype=np.float32))
             for s in MESSAGE_SOURCES if rows.get(s) is not None]
    if not parts:
        return None
    return _normalize(np.mean(parts, axis=0))


def discourse_label(wave_docs: list[set[str]], all_docs: list[set[str]], wave_id: int) -> str:
    terms = contrast_terms(wave_docs, all_docs, k=4)
    return " / ".join(terms) if terms else f"discourse {wave_id}"


def compute_discourse_waves(participant_id: str, min_cluster_size: int = 5,
                            db_path=None) -> dict:
    """Cluster a participant's reels by what they say and store the run.

    Returns {run_id, n_reels, n_worded, n_waves, noise_count, no_words, waves, params}.
    """
    from mirror.utils.clustering import cluster_waves

    with get_connection(db_path) as conn:
        sheet_only = {c["reel_id"] for c in get_participant_comments(conn, participant_id)
                      if c.get("sheet_only")}
        reels = [r for r in get_all_reels(conn, participant_id) if r["id"] not in sheet_only]
        sessions = {s["id"]: s for s in get_all_sessions(conn, participant_id)}
        emb: dict[int, dict] = {}
        texts: dict[int, list[str]] = {}
        for row in get_participant_discourse(conn, participant_id):
            if row["text_source"] not in MESSAGE_SOURCES:
                continue
            texts.setdefault(row["reel_id"], []).append(row["text"])
            if row.get("embedding"):
                emb.setdefault(row["reel_id"], {})[row["text_source"]] = row["embedding"]

    params = {"layer": "discourse", "min_cluster_size": min_cluster_size,
              "cluster_dims": 10, "outlier_mad_k": 5.0, "sources": list(MESSAGE_SOURCES)}
    empty = {"run_id": None, "n_reels": len(reels), "n_worded": 0, "n_waves": 0,
             "noise_count": 0, "no_words": len(reels), "waves": [], "params": params}

    worded, wordless, vectors = [], [], []
    for r in reels:
        v = discourse_vector(emb.get(r["id"], {}))
        if v is None:
            wordless.append(r)
        else:
            worded.append(r)
            vectors.append(v)

    if not worded:
        console.print(
            f"[yellow]No discourse embeddings for '{participant_id}' yet. "
            f"Run: mirror enrich discourse -p {participant_id}[/yellow]")
        return empty
    if len(worded) < SMALL_N_WARNING:
        console.print(
            f"[yellow]Only {len(worded)} reels with words. Discourse waves will be "
            f"unstable until there are more sessions; running anyway.[/yellow]")

    vectors = np.stack(vectors)
    result = cluster_waves(vectors, min_cluster_size=min_cluster_size, cluster_dims=10)
    labels = demote_outliers(vectors, result["labels"], min_cluster_size)
    coords = result["coords_2d"]
    params["reducer"] = result["reducer"]
    params["demoted_to_noise"] = int((labels == -1).sum() - (result["labels"] == -1).sum())

    every = worded + wordless
    n_total = len(every)
    dwell_all = np.array([max(0.0, r.get("duration_viewed_sec") or 0.0) for r in every])
    total_dwell = float(dwell_all.sum())
    dwell = dwell_all[:len(worded)]
    order = chronological_session_ids(every, sessions)
    docs = [set().union(*[tokenize(t) for t in texts.get(r["id"], [])]) for r in worded]

    waves = summarize_waves(
        worded, labels, vectors, dwell, total_dwell, n_total, sessions, order,
        lambda wid, idx: discourse_label([docs[i] for i in idx], docs, wid))

    if wordless:
        counts = {}
        for r in wordless:
            counts[r["session_id"]] = counts.get(r["session_id"], 0) + 1
        present = [sid for sid in order if counts.get(sid)]
        waves.append({
            "wave_id": NO_WORDS_ID,
            "auto_label": NO_WORDS_LABEL,
            "reel_count": len(wordless),
            "session_count": len(present),
            "first_seen": sessions.get(present[0], {}).get("session_date"),
            "last_seen": sessions.get(present[-1], {}).get("session_date"),
            "per_session_counts": {str(sid): int(counts.get(sid, 0)) for sid in order},
            "dwell_share": float(dwell_all[len(worded):].sum() / total_dwell) if total_dwell else 0.0,
            "reel_share": len(wordless) / n_total,
            "representative_reel_ids": [r["id"] for r in wordless[:12]],
            "centroid": [],
        })

    noise_count = int((labels == -1).sum())
    n_waves = len(set(labels.tolist()) - {-1})
    params["no_words"] = len(wordless)
    assignments = [(worded[i]["id"], labels[i], coords[i][0], coords[i][1])
                   for i in range(len(worded))]
    assignments += [(r["id"], NO_WORDS_ID, None, None) for r in wordless]
    run_id = store_wave_run(participant_id, params, n_total, n_waves, noise_count,
                            assignments, waves, db_path)

    console.print(
        f"[bold green]Mirror[/bold green] Discourse wave run {run_id}: {len(worded)} reels "
        f"with words in {n_waves} waves, {noise_count} unclustered; "
        f"{len(wordless)} reels with no words.")
    return {"run_id": run_id, "n_reels": n_total, "n_worded": len(worded),
            "n_waves": n_waves, "noise_count": noise_count, "no_words": len(wordless),
            "waves": waves, "params": params}
