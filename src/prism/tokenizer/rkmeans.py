"""Residual k-means: a stack of k-means codebooks, each fit to what the previous ones left over.

Level 1 clusters the embeddings. Level 2 clusters the residuals (embedding minus its level-1
centroid), and so on. An item's semantic ID is its centroid index at each level. OneRec uses
this construction, and GRID found it matches or beats RQ-VAE on the Amazon benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class KMeansResult:
    centroids: FloatArray
    labels: IntArray
    iterations: int
    inertia: float


def _squared_distances(x: FloatArray, centroids: FloatArray) -> FloatArray:
    x_norm = np.einsum("ij,ij->i", x, x)[:, None]
    c_norm = np.einsum("ij,ij->i", centroids, centroids)[None, :]
    distances: FloatArray = np.maximum(x_norm + c_norm - 2.0 * (x @ centroids.T), 0.0)
    return distances


def assign(x: FloatArray, centroids: FloatArray, batch_size: int = 8192) -> IntArray:
    """Index of the nearest centroid for each row of ``x``."""
    labels = np.empty(len(x), dtype=np.int64)
    for start in range(0, len(x), batch_size):
        chunk = x[start : start + batch_size]
        labels[start : start + batch_size] = _squared_distances(chunk, centroids).argmin(axis=1)
    return labels


def _kmeans_plus_plus(x: FloatArray, k: int, rng: np.random.Generator) -> FloatArray:
    centroids = np.empty((k, x.shape[1]), dtype=np.float32)
    centroids[0] = x[rng.integers(len(x))]
    closest = _squared_distances(x, centroids[:1])[:, 0]
    for i in range(1, k):
        total = float(closest.sum())
        if total == 0.0:
            index = int(rng.integers(len(x)))
        else:
            index = int(rng.choice(len(x), p=closest / total))
        centroids[i] = x[index]
        closest = np.minimum(closest, _squared_distances(x, centroids[i : i + 1])[:, 0])
    return centroids


def kmeans(
    x: FloatArray, k: int, max_iter: int = 100, tol: float = 1e-6, seed: int = 0
) -> KMeansResult:
    """Lloyd's k-means with k-means++ seeding.

    An empty cluster is moved to the point farthest from its current centroid, so every code
    stays in use while there are at least ``k`` distinct points.
    """
    if len(x) < k:
        raise ValueError(f"need at least k={k} points, got {len(x)}")
    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(x, dtype=np.float32)
    centroids = _kmeans_plus_plus(x, k, rng)
    previous = np.inf
    iterations = 0
    while iterations < max_iter:
        iterations += 1
        distances = _squared_distances(x, centroids)
        labels = distances.argmin(axis=1)
        point_cost = distances[np.arange(len(x)), labels]
        inertia = float(point_cost.sum())

        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, x)
        nonempty = counts > 0
        centroids[nonempty] = sums[nonempty] / counts[nonempty, None]
        for empty in np.flatnonzero(~nonempty):
            far = int(np.argmax(point_cost))
            centroids[empty] = x[far]
            point_cost[far] = 0.0

        if previous - inertia <= tol * max(previous, 1e-12):
            break
        previous = inertia

    labels = assign(x, centroids)
    inertia = float(((x - centroids[labels]) ** 2).sum())
    return KMeansResult(centroids=centroids, labels=labels, iterations=iterations, inertia=inertia)


@dataclass(frozen=True)
class ResidualKMeans:
    """Fitted codebooks, shape (levels, codebook_size, dim)."""

    codebooks: FloatArray

    @property
    def levels(self) -> int:
        return int(self.codebooks.shape[0])

    @property
    def codebook_size(self) -> int:
        return int(self.codebooks.shape[1])

    def encode(self, x: FloatArray) -> IntArray:
        """Codes of shape (n, levels)."""
        residual = np.array(x, dtype=np.float32)
        codes = np.empty((len(x), self.levels), dtype=np.int64)
        for level, codebook in enumerate(self.codebooks):
            codes[:, level] = assign(residual, codebook)
            residual -= codebook[codes[:, level]]
        return codes

    def decode(self, codes: IntArray) -> FloatArray:
        out = np.zeros((len(codes), self.codebooks.shape[2]), dtype=np.float32)
        for level, codebook in enumerate(self.codebooks):
            out += codebook[codes[:, level]]
        return out

    def residual_mse(self, x: FloatArray) -> list[float]:
        """Mean squared residual after each level."""
        residual = np.array(x, dtype=np.float32)
        out = []
        for codebook in self.codebooks:
            residual -= codebook[assign(residual, codebook)]
            out.append(float((residual**2).sum(axis=1).mean()))
        return out


def fit_residual_kmeans(
    x: FloatArray, levels: int = 3, codebook_size: int = 256, max_iter: int = 100, seed: int = 0
) -> ResidualKMeans:
    residual = np.array(x, dtype=np.float32)
    codebooks = []
    for level in range(levels):
        result = kmeans(residual, codebook_size, max_iter=max_iter, seed=seed + level)
        codebooks.append(result.centroids)
        residual -= result.centroids[result.labels]
    return ResidualKMeans(codebooks=np.stack(codebooks))
