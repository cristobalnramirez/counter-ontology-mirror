"""
Shared fixtures for the visual waves tests.

No test here loads CLIP, UMAP, or any model. Vision calls are replaced with
deterministic fakes, and exports are written as small synthetic files.
"""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

SECRET_HANDLE = "secret_handle_xyz"


def _vec_from_seed(seed: str, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated DB and data dir for one test."""
    db_path = tmp_path / "mirror.db"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("MIRROR_DB_PATH", str(db_path))
    return {"db_path": db_path, "data_dir": data_dir, "tmp": tmp_path}


@pytest.fixture
def mock_clip(monkeypatch):
    """Replace every CLIP entry point with deterministic fakes."""
    from mirror.utils import vision

    calls = {"image": 0, "text": 0, "tags": 0}

    def fake_embed_image(image):
        calls["image"] += 1
        arr = np.asarray(image, dtype=np.float32)
        return _vec_from_seed("img:" + ",".join(f"{x:.0f}" for x in arr.mean(axis=(0, 1))))

    def fake_generate_tags(frame):
        calls["tags"] += 1
        return {"content_type": "meme", "content_confidence": 0.5, "strong_topics": ["meme"]}

    def fake_embed_texts(texts):
        calls["text"] += len(texts)
        return np.stack([_vec_from_seed("txt:" + t) for t in texts])

    def fake_embed_text(text):
        return fake_embed_texts([text])[0]

    monkeypatch.setattr(vision, "embed_image", fake_embed_image)
    monkeypatch.setattr(vision, "generate_tags", fake_generate_tags)
    monkeypatch.setattr(vision, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(vision, "embed_text", fake_embed_text)

    # Discourse model (sentence-transformers) faked the same way: a group's vector
    # is the normalized mean of deterministic per-piece vectors.
    from mirror.utils import embeddings
    calls["discourse"] = 0

    def fake_embed_discourse_groups(groups):
        out = []
        for pieces in groups:
            calls["discourse"] += 1
            vecs = [_vec_from_seed("dsc:" + p.lower(), dim=embeddings.DISCOURSE_DIM)
                    for p in pieces] or [np.zeros(embeddings.DISCOURSE_DIM, dtype=np.float32)]
            v = np.mean(vecs, axis=0)
            out.append(v / (np.linalg.norm(v) or 1.0))
        return np.stack(out) if out else np.zeros((0, embeddings.DISCOURSE_DIM), np.float32)

    monkeypatch.setattr(embeddings, "embed_discourse_groups", fake_embed_discourse_groups)
    return calls


def write_jpg(path: Path, color: tuple[int, int, int]):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((16, 9, 3), dtype=np.uint8)
    img[:] = color
    cv2.imwrite(str(path), img)


def default_reels() -> list[dict]:
    """Three reels in the raw observer shape. Reel 2 has no screenshot."""
    return [
        {
            "reel_index": 1, "captured_at": "2026-09-27T20:00:05.000Z",
            "account": {"username": SECRET_HANDLE, "display_name": "Secret", "verified": False},
            "caption": f"new method @{SECRET_HANDLE} #fyp", "hashtags": ["#fyp"],
            "like_count": 1838, "comment_count": 12,
            "audio_label": f"{SECRET_HANDLE} · Original audio",
            "is_sponsored": False, "is_reel": True, "video_duration_sec": 14.0,
            "dwell_time_ms": 12000, "scroll_velocity_px_per_sec": 300,
            "pause_count": 1, "pause_duration_ms": 1500,
            "liked": True, "saved": False, "shared": False, "commented": False,
            "tapped_profile": False, "interaction_events": [{"type": "like", "at_ms": 400}],
        },
        {
            "reel_index": 2, "captured_at": "2026-09-27T20:00:17.000Z",
            "account": {"username": "brand_account", "verified": True},
            "caption": "Paid partnership with Acme. Buy now", "hashtags": [],
            "like_count": "1.2K", "comment_count": 3, "audio_label": "Song Title · Artist",
            "is_sponsored": False, "is_reel": True,
            "dwell_time_ms": 900, "interaction_events": [],
        },
        {
            "reel_index": 3, "captured_at": "2026-09-27T20:00:18.000Z",
            "account": {"username": "other_person", "verified": False},
            "caption": None, "hashtags": [], "like_count": None,
            "audio_label": None, "is_sponsored": True, "is_reel": True,
            "dwell_time_ms": 4000, "interaction_events": [],
        },
    ]


def build_export(root: Path, form: str = "zip", shape: str = "raw",
                 reels: list[dict] = None, session_start: str = "2026-09-27T20:00:00.000Z",
                 screenshots: dict[int, tuple] = None, nested: bool = True) -> Path:
    """Write a MirrorGlass export.

    form:  "zip" | "dir" | "json"
    shape: "raw" (observer data) | "built" (buildManifest output with screenshot_file)
    """
    root.mkdir(parents=True, exist_ok=True)
    reels = [dict(r) for r in (reels if reels is not None else default_reels())]
    if screenshots is None:
        screenshots = {1: (10, 200, 30), 3: (200, 40, 40)}

    manifest = {
        "reels": reels,
        "session_start": session_start,
        "session_end": "2026-09-27T20:05:00.000Z",
        "capture_mode": "dom",
        "platform": "instagram",
    }
    if shape == "built":
        manifest.update({"mirror_glass_version": "0.1.0", "browser": "test-agent",
                         "session_duration_ms": 300000})
        for r in reels:
            r["screenshot_file"] = (
                f"screenshots/reel_{r['reel_index']:03d}.jpg"
                if r["reel_index"] in screenshots else None)

    stem = "mirror_test123"
    if form == "json":
        path = root / f"{stem}_NO_SCREENSHOTS.json"
        path.write_text(json.dumps(manifest))
        return path

    folder = (root / "build" / stem) if nested else (root / "build")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    for idx, color in screenshots.items():
        write_jpg(folder / "screenshots" / f"reel_{idx:03d}.jpg", color)

    if form == "dir":
        return folder
    zip_path = root / f"{stem}.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        base = root / "build"
        for f in base.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(base))
    return zip_path
