"""
Text embedding utilities using sentence-transformers.

Used for embedding content tags and descriptions for clustering.
Runs local. No API calls.
"""

import numpy as np

_model = None


def _load_model():
    global _model
    if _model is not None:
        return
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(text: str) -> np.ndarray:
    """Embed a single text string. Returns 384-dim vector."""
    _load_model()
    return _model.encode(text, normalize_embeddings=True)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a batch of texts. Returns (N, 384) array."""
    _load_model()
    return _model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def embed_tags(tags: dict) -> np.ndarray:
    """Embed a tag dictionary by joining its values into a description string."""
    parts = []
    for key, value in tags.items():
        if isinstance(value, list):
            parts.append(f"{key}: {', '.join(str(v) for v in value)}")
        elif isinstance(value, bool):
            if value:
                parts.append(key)
        elif isinstance(value, (int, float)):
            continue  # Skip numeric scores
        else:
            parts.append(f"{key}: {value}")

    description = ". ".join(parts) if parts else "unknown content"
    return embed_text(description)
