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


# ---------------------------------------------------------------------------
# Discourse layer: multilingual, full-length text embeddings
# ---------------------------------------------------------------------------
#
# CLIP's text encoder reads 77 tokens and learned from image captions, so it
# cannot carry what a reel argues. The discourse layer uses a multilingual
# sentence model instead: English and Spanish (and ~50 other languages) land in
# one space, so the same argument made in either language sits in the same place.
# Long text is split into chunks the model can read in full, and the chunk
# embeddings are averaged.

DISCOURSE_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DISCOURSE_DIM = 384
CHUNK_WORDS = 60  # the model reads 128 word pieces; 60 words stays under it

_discourse_model = None


def _load_discourse_model():
    global _discourse_model
    if _discourse_model is None:
        from sentence_transformers import SentenceTransformer
        _discourse_model = SentenceTransformer(DISCOURSE_MODEL)
    return _discourse_model


def chunk_words(text: str, n: int = CHUNK_WORDS) -> list[str]:
    """Split text into chunks of at most n words (no overlap). Empty text -> []."""
    words = (text or "").split()
    return [" ".join(words[i:i + n]) for i in range(0, len(words), n)]


def embed_discourse_groups(groups: list[list[str]]) -> np.ndarray:
    """Embed groups of text pieces; each group becomes one normalized vector, the
    mean of its pieces' embeddings. Pieces longer than CHUNK_WORDS are chunked.

    A group is one reel's spoken text (chunks of one transcript) or one reel's
    comments (one piece per comment). Returns (len(groups), DISCOURSE_DIM).
    """
    flat, owner = [], []
    for gi, pieces in enumerate(groups):
        for piece in pieces:
            for chunk in chunk_words(piece):
                flat.append(chunk)
                owner.append(gi)
    out = np.zeros((len(groups), DISCOURSE_DIM), dtype=np.float32)
    if not flat:
        return out
    model = _load_discourse_model()
    vecs = np.asarray(model.encode(flat, normalize_embeddings=True, show_progress_bar=False,
                                   batch_size=32), dtype=np.float32)
    owner = np.asarray(owner)
    for gi in range(len(groups)):
        rows = vecs[owner == gi]
        if len(rows):
            v = rows.mean(axis=0)
            norm = np.linalg.norm(v)
            out[gi] = v / norm if norm > 0 else v
    return out
