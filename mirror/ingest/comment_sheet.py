"""
Comment sheet detection for phone recordings.

Opening the comments on a reel slides a panel over the lower part of the screen.
Without care, that panel becomes the reel's thumbnail (a list of strangers'
handles and avatars, embedded by CLIP as if it were content) and its text lands
in on-screen OCR. This module finds those frames during ingest, with a pixel test
cheap enough to run four times a second over the whole recording:

    candidate = the panel band near the bottom is mostly one flat dark or light
                level (the sheet background, with some comment text on it)
            and the band near the top is not flat at that level (the video still
                shows above the sheet; a full-screen card or letterboxed video
                fails here)

Candidates are a superset. `mirror/enrich/comments.py` confirms them with OCR
(a sheet header or input box must be visible) before reading any comment.

Pure functions only; ingest (mirror/ingest/video.py) calls them.
"""

import numpy as np

SAMPLE_W, SAMPLE_H = 54, 96   # portrait downsample used for the test


def _band(gray: np.ndarray, rows_pct) -> np.ndarray:
    h = gray.shape[0]
    y0 = int(round(rows_pct[0] / 100.0 * h))
    y1 = max(y0 + 1, int(round(rows_pct[1] / 100.0 * h)))
    return gray[y0:y1]


def _dominant_level(band: np.ndarray) -> int:
    """Center of the most common 8-level bin."""
    counts = np.bincount((band.astype(np.int32) // 8).ravel(), minlength=32)
    return int(np.argmax(counts)) * 8 + 4


def sheet_features(gray: np.ndarray, cfg: dict) -> dict:
    """Measurements behind the candidate test, for one grayscale frame (any size).

    Returns {"level", "panel_uniform", "upper_uniform"}: the panel band's dominant
    gray level, the share of panel pixels within level_tolerance of it, and the
    share of upper-band pixels within the same tolerance of the same level.
    """
    import cv2

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (SAMPLE_W, SAMPLE_H), interpolation=cv2.INTER_AREA)
    panel = _band(small, cfg["panel_rows_pct"]).astype(np.int32)
    upper = _band(small, cfg["upper_rows_pct"]).astype(np.int32)
    level = _dominant_level(panel)
    tol = cfg["level_tolerance"]
    return {
        "level": level,
        "panel_uniform": float(np.mean(np.abs(panel - level) <= tol)),
        "upper_uniform": float(np.mean(np.abs(upper - level) <= tol)),
    }


def is_sheet_candidate(gray: np.ndarray, cfg: dict) -> bool:
    """True when a frame looks like an open comment sheet (see module docstring)."""
    f = sheet_features(gray, cfg)
    flat_level = f["level"] <= cfg["dark_max"] or f["level"] >= cfg["light_min"]
    return (flat_level
            and cfg["min_uniform"] <= f["panel_uniform"] <= cfg["max_uniform"]
            and f["upper_uniform"] < cfg["max_upper_uniform"])


def spans_from_samples(samples: list[tuple[float, bool]], cfg: dict) -> list[list[float]]:
    """Turn (time_sec, is_candidate) samples into [start, end] spans.

    Candidate runs closer than max_gap_sec merge; spans shorter than min_span_sec
    are dropped (a single dark frame is not an open sheet).
    """
    step = 1.0 / max(1e-6, float(cfg["sample_hz"]))
    spans: list[list[float]] = []
    for t, hit in sorted(samples):
        if not hit:
            continue
        if spans and t - spans[-1][1] <= cfg["max_gap_sec"] + 1e-9:
            spans[-1][1] = t + step
        else:
            spans.append([t, t + step])
    return [[round(a, 3), round(b, 3)] for a, b in spans
            if b - a >= cfg["min_span_sec"] - 1e-9]


def clip_spans(spans: list[list[float]], start: float, end: float) -> list[list[float]]:
    """Spans intersected with [start, end]; empty intersections dropped."""
    out = []
    for a, b in spans:
        a2, b2 = max(a, start), min(b, end)
        if b2 - a2 > 1e-6:
            out.append([round(a2, 3), round(b2, 3)])
    return out


def covered_seconds(spans: list[list[float]]) -> float:
    return round(sum(b - a for a, b in spans), 3)


def in_spans(t: float, spans: list[list[float]]) -> bool:
    return any(a <= t <= b for a, b in spans)


def clear_time(start: float, end: float, spans: list[list[float]],
               fraction: float = 0.5) -> tuple[float, bool]:
    """A time inside [start, end] that avoids the sheet spans.

    Prefers the time at `fraction` of the scene; otherwise the middle of the
    longest stretch without a sheet. Returns (time, clear). clear is False only
    when the whole scene is sheet, in which case the plain fraction time is
    returned and the caller must treat that frame as sheet.
    """
    target = start + (end - start) * fraction
    if not spans or not in_spans(target, spans):
        return target, True
    gaps, cursor = [], start
    for a, b in sorted(spans):
        if a > cursor:
            gaps.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < end:
        gaps.append((cursor, end))
    gaps = [(a, b) for a, b in gaps if b - a > 0.05]
    if not gaps:
        return target, False
    # the clear stretch nearest the target, longest first on ties
    a, b = min(gaps, key=lambda g: (min(abs(target - g[0]), abs(target - g[1])), -(g[1] - g[0])))
    if a <= target <= b:
        return target, True
    return (a + b) / 2.0, True


def spans_to_avoid(row: dict | None) -> list[list[float]]:
    """Sheet spans a frame reader must stay out of: the candidate spans, unless OCR
    already showed they were not a sheet (confirmed == 0)."""
    if not row or row.get("confirmed") == 0:
        return []
    return row.get("sheet_spans") or []


def sheet_free(t: float, start: float, end: float,
               spans: list[list[float]]) -> float | None:
    """t if it is off the sheet, else the nearest sheet-free time in the scene, else None."""
    if not in_spans(t, spans):
        return t
    span = max(end - start, 1e-6)
    t2, ok = clear_time(start, end, spans, (t - start) / span)
    return t2 if ok else None
