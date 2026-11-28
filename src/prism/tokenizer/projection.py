"""Centre and reduce the content embeddings before quantizing them.

Residual k-means on the raw 768-dim BGE embeddings leaves most of the residual in place after
each level, and about half the Amazon items end up sharing a full semantic ID. Projecting onto
the top principal components first spreads items over far more codes; see
``tools/sweep_tokenizer_projection.py`` and ``results/tokenizer/projection_sweep.json``.

The covariance is accumulated in chunks, so fitting needs memory for one chunk plus a
dim x dim matrix, not for all the embeddings at once.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class Projection:
    mean: FloatArray  # (dim,)
    components: FloatArray  # (dim, out_dim)
    scale: FloatArray  # (out_dim,), all ones unless whitened
    explained_variance_ratio: float

    @property
    def out_dim(self) -> int:
        return int(self.components.shape[1])

    def __call__(self, x: FloatArray) -> FloatArray:
        projected: FloatArray = ((x - self.mean) @ self.components / self.scale).astype(np.float32)
        return projected


def fit_pca(
    chunks: Callable[[], Iterable[FloatArray]], out_dim: int, whiten: bool = False
) -> Projection:
    """PCA from the covariance matrix.

    ``chunks`` returns a fresh iterable of embedding blocks each time it is called. It is called
    twice (mean, then covariance), so blocks can be read from disk one at a time.
    """
    n = 0
    total: NDArray[np.float64] | None = None
    for chunk in chunks():
        n += len(chunk)
        part = chunk.sum(axis=0, dtype=np.float64)
        total = part if total is None else total + part
    if total is None or n == 0:
        raise ValueError("no embeddings to fit")
    mean = total / n

    cov = np.zeros((len(mean), len(mean)), dtype=np.float64)
    for chunk in chunks():
        centred = chunk.astype(np.float64) - mean
        cov += centred.T @ centred
    cov /= n

    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1][:out_dim]
    kept = eigenvalues[order]
    components = eigenvectors[:, order]
    # Fix each component's sign so the same data always gives the same projection.
    components *= np.sign(components[np.abs(components).argmax(axis=0), np.arange(out_dim)])
    scale = np.sqrt(np.maximum(kept, 1e-12)) if whiten else np.ones(out_dim)
    return Projection(
        mean=mean.astype(np.float32),
        components=components.astype(np.float32),
        scale=scale.astype(np.float32),
        explained_variance_ratio=float(kept.sum() / eigenvalues.sum()),
    )


def identity(dim: int) -> Projection:
    return Projection(
        mean=np.zeros(dim, dtype=np.float32),
        components=np.eye(dim, dtype=np.float32),
        scale=np.ones(dim, dtype=np.float32),
        explained_variance_ratio=1.0,
    )
