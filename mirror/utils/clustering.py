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


def _umap_reduce(embeddings: np.ndarray, n_components: int,
                 n_neighbors: int = 15) -> np.ndarray:
    """UMAP with cosine distance. Separate function so tests can swap it out."""
    import umap

    n = len(embeddings)
    n_neighbors = max(2, min(n_neighbors, n - 1))
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=0.0 if n_components > 2 else 0.1,
        metric="cosine",
        random_state=42,
    )
    return reducer.fit_transform(embeddings)


def _pca_reduce(embeddings: np.ndarray, n_components: int) -> np.ndarray:
    """Linear fallback for tiny inputs where UMAP's spectral layout breaks down."""
    from sklearn.decomposition import PCA

    n, d = embeddings.shape
    k = max(1, min(n_components, n - 1, d))
    reduced = PCA(n_components=k, random_state=42).fit_transform(embeddings)
    if k < n_components:  # pad so callers always get the width they asked for
        reduced = np.hstack([reduced, np.zeros((n, n_components - k))])
    return reduced


def cluster_waves(embeddings: np.ndarray, min_cluster_size: int = 5,
                  cluster_dims: int = 10, min_samples: int | None = None) -> dict:
    """Wave clustering: UMAP to `cluster_dims` (cosine) -> HDBSCAN, plus a separate
    2-D UMAP used only for plotting.

    Unlike cluster_and_reduce(), clustering happens in a 10-dim projection rather
    than the 2-D plotting layout, which preserves more of the structure HDBSCAN
    needs. Noise is labeled -1 and always returned.

    Small inputs are handled rather than refused: below ~16 points UMAP is replaced
    by PCA, and with fewer points than min_cluster_size everything is noise.

    Returns {"labels", "coords_2d", "n_clusters", "reducer"}.
    """
    from sklearn.cluster import HDBSCAN

    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = len(embeddings)
    if n == 0:
        return {"labels": np.array([], dtype=int), "coords_2d": np.zeros((0, 2)),
                "n_clusters": 0, "reducer": "none"}

    if n < 16:
        reducer = "pca"
        high = _pca_reduce(embeddings, cluster_dims)
        coords_2d = _pca_reduce(embeddings, 2)
    else:
        reducer = "umap"
        high = _umap_reduce(embeddings, cluster_dims)
        coords_2d = _umap_reduce(embeddings, 2)

    mcs = max(2, int(min_cluster_size))
    if n < mcs:
        labels = np.full(n, -1, dtype=int)
    else:
        ms = min_samples if min_samples is not None else min(3, mcs)
        labels = HDBSCAN(min_cluster_size=mcs, min_samples=max(1, ms),
                         copy=True).fit_predict(high)

    n_clusters = len(set(labels.tolist()) - {-1})
    return {"labels": np.asarray(labels, dtype=int), "coords_2d": np.asarray(coords_2d),
            "n_clusters": n_clusters, "reducer": reducer}
