"""
UMAP + HDBSCAN clustering utilities.

Shared patterns from zeitgeist scanner. Used to cluster content
into algorithmic categories and identify engagement patterns.
"""

import numpy as np


def reduce_dimensions(embeddings: np.ndarray, n_components: int = 2,
                      n_neighbors: int = 15, min_dist: float = 0.1,
                      metric: str = "cosine") -> np.ndarray:
    """Reduce high-dimensional embeddings to 2D/3D using UMAP."""
    import umap

    if len(embeddings) < n_neighbors:
        n_neighbors = max(2, len(embeddings) - 1)

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=42,
    )
    return reducer.fit_transform(embeddings)


def cluster_embeddings(embeddings: np.ndarray, min_cluster_size: int = 5,
                       min_samples: int = 3) -> np.ndarray:
    """Cluster embeddings using HDBSCAN. Returns cluster labels (-1 = noise)."""
    from sklearn.cluster import HDBSCAN

    if len(embeddings) < min_cluster_size:
        min_cluster_size = max(2, len(embeddings) // 2)
    if len(embeddings) < min_samples:
        min_samples = max(1, len(embeddings) // 3)

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    return clusterer.fit_predict(embeddings)


def cluster_and_reduce(embeddings: np.ndarray, min_cluster_size: int = 5) -> dict:
    """Full pipeline: reduce dimensions + cluster. Returns labels and 2D coords."""
    if len(embeddings) < 3:
        return {
            "labels": np.zeros(len(embeddings), dtype=int),
            "coords_2d": embeddings[:, :2] if embeddings.shape[1] >= 2 else embeddings,
            "n_clusters": 1,
        }

    coords_2d = reduce_dimensions(embeddings, n_components=2)
    labels = cluster_embeddings(coords_2d, min_cluster_size=min_cluster_size)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    return {
        "labels": labels,
        "coords_2d": coords_2d,
        "n_clusters": n_clusters,
    }
