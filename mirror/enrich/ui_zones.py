"""
UI exclusion zones for OCR preprocessing.

Social media screen recordings contain platform UI text at consistent positions
(status bar, nav bar, action buttons). Masking these zones before OCR prevents
"Reels", "Share", heart-icon labels, battery percentages, etc. from polluting
the extracted content text.

Zones are defined as percentage-based rectangles in a YAML config, making them
resolution-independent and user-adjustable per device.
"""

from pathlib import Path

import cv2
import numpy as np

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config" / "ui_zones.yaml"


def load_zones(config_path: Path = None) -> list[dict]:
    """Load exclusion zones from YAML config.

    Returns list of zone dicts with keys: name, x_start, y_start, x_end, y_end, enabled.
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    try:
        import yaml
    except ImportError:
        # Fallback to built-in defaults if PyYAML not available
        return _default_zones()

    if not config_path.exists():
        return _default_zones()

    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    return data.get("zones", _default_zones())


def _default_zones() -> list[dict]:
    """Hardcoded fallback zones if YAML config is missing."""
    return [
        {"name": "status_bar", "x_start": 0, "y_start": 0, "x_end": 100, "y_end": 8, "enabled": True},
        {"name": "nav_bar", "x_start": 0, "y_start": 92, "x_end": 100, "y_end": 100, "enabled": True},
        {"name": "action_buttons", "x_start": 85, "y_start": 40, "x_end": 100, "y_end": 75, "enabled": True},
        {"name": "account_info", "x_start": 0, "y_start": 8, "x_end": 60, "y_end": 18, "enabled": True},
    ]


def mask_frame(frame: np.ndarray, zones: list[dict] = None) -> np.ndarray:
    """Apply exclusion zone masks to a frame.

    Fills enabled exclusion zones with black (0,0,0) so easyocr ignores them.

    Args:
        frame: BGR numpy array (OpenCV format).
        zones: List of zone dicts. If None, loads from default config.

    Returns:
        Copy of frame with exclusion zones blacked out.
    """
    if zones is None:
        zones = load_zones()

    h, w = frame.shape[:2]
    masked = frame.copy()

    for zone in zones:
        if not zone.get("enabled", True):
            continue

        x1 = int(zone["x_start"] / 100.0 * w)
        y1 = int(zone["y_start"] / 100.0 * h)
        x2 = int(zone["x_end"] / 100.0 * w)
        y2 = int(zone["y_end"] / 100.0 * h)

        masked[y1:y2, x1:x2] = 0

    return masked


def load_engagement_regions(config_path: Path = None) -> dict:
    """Load engagement metric regions from YAML config.

    Returns dict keyed by platform, then metric, with x_pct and y_pct ranges.
    Falls back to hardcoded Instagram defaults if YAML is missing.
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    try:
        import yaml
    except ImportError:
        return _default_engagement_regions()

    if not config_path.exists():
        return _default_engagement_regions()

    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    return data.get("engagement", _default_engagement_regions())


def _default_engagement_regions() -> dict:
    """Hardcoded fallback engagement regions if YAML config is missing."""
    return {
        "instagram": {
            "like_count": {"x_pct": [80, 98], "y_pct": [35, 45]},
        },
    }


def load_ad_detection_regions(config_path: Path = None) -> dict:
    """Load ad detection crop regions from YAML config.

    Returns dict keyed by platform, then region name (account_info, cta_region),
    with x_pct and y_pct ranges. Falls back to hardcoded Instagram defaults.
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    try:
        import yaml
    except ImportError:
        return _default_ad_detection_regions()

    if not config_path.exists():
        return _default_ad_detection_regions()

    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    return data.get("ad_detection", _default_ad_detection_regions())


def _default_ad_detection_regions() -> dict:
    """Hardcoded fallback ad detection regions if YAML config is missing."""
    return {
        "instagram": {
            "account_info": {"x_pct": [0, 70], "y_pct": [8, 20]},
            "cta_region": {"x_pct": [10, 90], "y_pct": [85, 100]},
        },
    }


DEFAULT_COMMENT_SHEET = {
    "sample_hz": 4,
    "panel_rows_pct": [58, 90],
    "upper_rows_pct": [6, 34],
    "min_uniform": 0.62,
    "max_uniform": 0.985,
    "level_tolerance": 14,
    "dark_max": 70,
    "light_min": 200,
    "max_upper_uniform": 0.6,
    "min_span_sec": 0.75,
    "max_gap_sec": 0.6,
    "ocr_interval_sec": 1.0,
    "ocr_frames_per_reel": 8,
    "ocr_probe_frames": 2,
    "sheet_only_share": 0.9,
    "markers": ["comments", "add a comment", "add comment"],
    "ui_lines": [r"^reply$", r"^see translation$"],
    "time_tokens": [r"\d+\s*[smhdwy]", r"ago|hace|author|creator"],
}


def load_comment_sheet_config(config_path: Path = None) -> dict:
    """Comment sheet detection settings (`comment_sheet:` in ui_zones.yaml).

    Keys missing from the YAML fall back to DEFAULT_COMMENT_SHEET, so a partial
    block only overrides what it names.
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    cfg = dict(DEFAULT_COMMENT_SHEET)
    try:
        import yaml
    except ImportError:
        return cfg
    if not config_path.exists():
        return cfg
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    cfg.update(data.get("comment_sheet") or {})
    return cfg


def draw_zones_debug(frame: np.ndarray, zones: list[dict] = None,
                     output_path: Path = None) -> np.ndarray:
    """Draw exclusion zones on a frame for visual debugging.

    Draws red rectangles for enabled zones, gray for disabled.

    Args:
        frame: BGR numpy array.
        zones: List of zone dicts. If None, loads from default config.
        output_path: If provided, saves the annotated frame to this path.

    Returns:
        Annotated copy of the frame.
    """
    if zones is None:
        zones = load_zones()

    h, w = frame.shape[:2]
    debug = frame.copy()

    for zone in zones:
        x1 = int(zone["x_start"] / 100.0 * w)
        y1 = int(zone["y_start"] / 100.0 * h)
        x2 = int(zone["x_end"] / 100.0 * w)
        y2 = int(zone["y_end"] / 100.0 * h)

        if zone.get("enabled", True):
            color = (0, 0, 255)  # Red in BGR
            thickness = 2
        else:
            color = (128, 128, 128)  # Gray
            thickness = 1

        cv2.rectangle(debug, (x1, y1), (x2, y2), color, thickness)

        # Label
        label = zone.get("name", "zone")
        if not zone.get("enabled", True):
            label += " (off)"
        cv2.putText(debug, label, (x1 + 4, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), debug)

    return debug
