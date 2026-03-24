"""
Color naming utility.

Maps hex color values to human-readable names using nearest-neighbor
matching in CIELAB color space (perceptually uniform).

"Your feed's dominant colors: warm gray, cream, muted coral, forest green, charcoal"
"""

import numpy as np
import cv2


# Reference color table: name -> (R, G, B)
# ~20 basic colors covering the perceptual gamut.
REFERENCE_COLORS = {
    "red":          (220, 38, 38),
    "orange":       (234, 138, 30),
    "yellow":       (234, 200, 30),
    "gold":         (202, 168, 24),
    "green":        (34, 170, 60),
    "olive":        (110, 130, 40),
    "teal":         (20, 170, 160),
    "blue":         (40, 100, 220),
    "navy":         (20, 40, 100),
    "purple":       (140, 50, 180),
    "pink":         (230, 100, 150),
    "coral":        (240, 128, 100),
    "brown":        (130, 75, 40),
    "maroon":       (100, 20, 30),
    "black":        (15, 15, 15),
    "charcoal":     (50, 50, 55),
    "gray":         (128, 128, 128),
    "silver":       (185, 185, 190),
    "white":        (245, 245, 245),
    "cream":        (240, 230, 210),
    "beige":        (210, 190, 160),
}

# Pre-computed LAB values for reference colors (computed on first use)
_ref_lab_cache = None


def _get_reference_labs() -> tuple[list[str], np.ndarray]:
    """Get reference color names and their LAB values."""
    global _ref_lab_cache
    if _ref_lab_cache is not None:
        return _ref_lab_cache

    names = list(REFERENCE_COLORS.keys())
    rgb_array = np.array([REFERENCE_COLORS[n] for n in names], dtype=np.uint8)

    # Convert RGB -> LAB via OpenCV (needs BGR input)
    bgr = rgb_array.reshape(1, -1, 3)[:, :, ::-1].copy()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)

    _ref_lab_cache = (names, lab)
    return _ref_lab_cache


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color string to RGB tuple."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        return (128, 128, 128)
    return (
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16),
    )


def rgb_to_hex(r: int, g: int, b: int) -> str:
    """Convert RGB tuple to hex color string."""
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_lab(r: int, g: int, b: int) -> np.ndarray:
    """Convert a single RGB color to CIELAB."""
    pixel = np.array([[[b, g, r]]], dtype=np.uint8)  # OpenCV expects BGR
    lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)
    return lab[0, 0].astype(np.float32)


def name_color(hex_color: str) -> str:
    """Get the human-readable name for a hex color.

    Uses nearest-neighbor in CIELAB color space.
    """
    r, g, b = hex_to_rgb(hex_color)
    color_lab = rgb_to_lab(r, g, b)

    names, ref_labs = _get_reference_labs()

    # Euclidean distance in LAB space
    distances = np.sqrt(np.sum((ref_labs - color_lab) ** 2, axis=1))
    nearest_idx = int(np.argmin(distances))

    return names[nearest_idx]


def name_colors(hex_colors: list[str]) -> list[str]:
    """Get human-readable names for a list of hex colors."""
    return [name_color(h) for h in hex_colors]


def lab_distance(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Euclidean distance between two LAB colors."""
    return float(np.sqrt(np.sum((lab1 - lab2) ** 2)))
