"""Tests for visual aesthetic analysis: color utils, palette, metrics, diversity."""

import numpy as np

from mirror.enrich.color_utils import (
    hex_to_rgb,
    rgb_to_hex,
    rgb_to_lab,
    name_color,
    name_colors,
    lab_distance,
)
from mirror.enrich.aesthetics import (
    extract_palette,
    compute_color_metrics,
    compute_color_diversity,
    build_aesthetic_vector,
    _name_aesthetic_cluster,
)


# --- hex_to_rgb ---

def test_hex_to_rgb_basic():
    assert hex_to_rgb("#ff0000") == (255, 0, 0)
    assert hex_to_rgb("#00ff00") == (0, 255, 0)
    assert hex_to_rgb("#0000ff") == (0, 0, 255)


def test_hex_to_rgb_no_hash():
    assert hex_to_rgb("ff8800") == (255, 136, 0)


def test_hex_to_rgb_invalid():
    # Invalid hex returns gray fallback
    assert hex_to_rgb("abc") == (128, 128, 128)
    assert hex_to_rgb("") == (128, 128, 128)


# --- rgb_to_hex ---

def test_rgb_to_hex_basic():
    assert rgb_to_hex(255, 0, 0) == "#ff0000"
    assert rgb_to_hex(0, 255, 0) == "#00ff00"
    assert rgb_to_hex(0, 0, 0) == "#000000"
    assert rgb_to_hex(255, 255, 255) == "#ffffff"


# --- rgb_to_lab ---

def test_rgb_to_lab_returns_array():
    lab = rgb_to_lab(128, 128, 128)
    assert isinstance(lab, np.ndarray)
    assert lab.shape == (3,)


def test_rgb_to_lab_black_low_l():
    lab = rgb_to_lab(0, 0, 0)
    # L* for black should be very low
    assert lab[0] < 10


def test_rgb_to_lab_white_high_l():
    lab = rgb_to_lab(255, 255, 255)
    # L* for white should be very high
    assert lab[0] > 200


# --- name_color ---

def test_name_pure_red():
    assert name_color("#dc2626") == "red"


def test_name_pure_blue():
    assert name_color("#2864dc") == "blue"


def test_name_white():
    assert name_color("#f5f5f5") == "white"


def test_name_black():
    assert name_color("#0f0f0f") == "black"


def test_name_gray():
    assert name_color("#808080") == "gray"


# --- name_colors ---

def test_name_colors_list():
    result = name_colors(["#ff0000", "#000000"])
    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0] == "red"
    assert result[1] == "black"


# --- lab_distance ---

def test_lab_distance_same_color():
    lab = rgb_to_lab(128, 128, 128)
    assert lab_distance(lab, lab) == 0.0


def test_lab_distance_different_colors():
    black = rgb_to_lab(0, 0, 0)
    white = rgb_to_lab(255, 255, 255)
    dist = lab_distance(black, white)
    assert dist > 100  # Should be a large distance


# --- extract_palette ---

def test_extract_palette_solid_color():
    # Create a solid red frame (BGR format)
    frame = np.full((100, 100, 3), [0, 0, 255], dtype=np.uint8)  # BGR red
    result = extract_palette(frame, k=3)
    assert result is not None
    assert len(result["dominant_colors"]) == 3
    assert result["largest_ratio"] > 0.85  # Single color dominates


def test_extract_palette_none_frame():
    assert extract_palette(None) is None


def test_extract_palette_empty_frame():
    frame = np.array([], dtype=np.uint8).reshape(0, 0, 3)
    assert extract_palette(frame) is None


def test_extract_palette_returns_hex():
    frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    result = extract_palette(frame, k=5)
    assert result is not None
    for c in result["dominant_colors"]:
        assert c.startswith("#")
        assert len(c) == 7


# --- compute_color_metrics ---

def test_metrics_bright_frame():
    # White frame -> high brightness
    frame = np.full((100, 100, 3), 255, dtype=np.uint8)
    metrics = compute_color_metrics(frame)
    assert metrics["brightness"] > 0.9


def test_metrics_dark_frame():
    # Black frame -> low brightness
    frame = np.full((100, 100, 3), 10, dtype=np.uint8)
    metrics = compute_color_metrics(frame)
    assert metrics["brightness"] < 0.15


def test_metrics_returns_all_keys():
    frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    metrics = compute_color_metrics(frame)
    assert "color_temperature" in metrics
    assert "brightness" in metrics
    assert "saturation" in metrics
    assert "contrast" in metrics
    assert "warm_pixel_ratio" in metrics


def test_metrics_temperature_warm():
    # Pure red in BGR -> warm
    frame = np.full((100, 100, 3), [0, 0, 255], dtype=np.uint8)
    metrics = compute_color_metrics(frame)
    assert metrics["color_temperature"] == "warm"


def test_metrics_temperature_cool():
    # Pure blue in BGR -> cool
    frame = np.full((100, 100, 3), [255, 0, 0], dtype=np.uint8)
    metrics = compute_color_metrics(frame)
    assert metrics["color_temperature"] == "cool"


def test_metrics_none_frame():
    metrics = compute_color_metrics(None)
    assert metrics["color_temperature"] == "neutral"
    assert metrics["brightness"] == 0.5


# --- compute_color_diversity ---

def test_diversity_identical_colors():
    colors = ["#ff0000", "#ff0000", "#ff0000"]
    assert compute_color_diversity(colors) == 0.0


def test_diversity_different_colors():
    colors = ["#ff0000", "#00ff00", "#0000ff"]
    div = compute_color_diversity(colors)
    assert div > 0.2  # Should be meaningfully diverse


def test_diversity_single_color():
    assert compute_color_diversity(["#ff0000"]) == 0.0


def test_diversity_empty():
    assert compute_color_diversity([]) == 0.0


# --- build_aesthetic_vector ---

def test_vector_length():
    metrics = {
        "color_temperature": "warm",
        "saturation": 0.6,
        "brightness": 0.5,
        "contrast": 0.3,
        "warm_pixel_ratio": 0.7,
    }
    vec = build_aesthetic_vector(metrics, 0.4)
    assert len(vec) == 6


def test_vector_warm_temperature():
    metrics = {"color_temperature": "warm", "saturation": 0.5, "brightness": 0.5,
               "contrast": 0.3, "warm_pixel_ratio": 0.6}
    vec = build_aesthetic_vector(metrics, 0.4)
    assert vec[0] == 1.0  # warm = 1.0


def test_vector_cool_temperature():
    metrics = {"color_temperature": "cool", "saturation": 0.5, "brightness": 0.5,
               "contrast": 0.3, "warm_pixel_ratio": 0.2}
    vec = build_aesthetic_vector(metrics, 0.4)
    assert vec[0] == 0.0  # cool = 0.0


# --- _name_aesthetic_cluster ---

def test_cluster_name_warm_bright_vivid():
    centroid = np.array([0.8, 0.7, 0.8, 0.5, 0.5, 0.7])
    name = _name_aesthetic_cluster(centroid)
    assert name == "warm_bright_vivid"


def test_cluster_name_cool_dark_muted():
    centroid = np.array([0.1, 0.1, 0.2, 0.5, 0.5, 0.1])
    name = _name_aesthetic_cluster(centroid)
    assert name == "cool_dark_muted"


def test_cluster_name_neutral_dim():
    centroid = np.array([0.5, 0.4, 0.5, 0.5, 0.5, 0.4])
    name = _name_aesthetic_cluster(centroid)
    assert name == "neutral_dim_saturated"
