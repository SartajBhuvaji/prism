"""The universal tokenizer: item metadata -> text -> embedding -> projection -> semantic ID.

Saved as a directory with ``config.json`` (encoder, revision, projection and codebook shape,
what it was trained on), ``projection.npz`` (mean, components, scale) and ``codebooks.npy``
(levels x codebook_size x projected dim).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from prism.tokenizer import encoder as encoder_module
from prism.tokenizer.projection import Projection, fit_pca, identity
from prism.tokenizer.rkmeans import FloatArray, IntArray, ResidualKMeans, fit_residual_kmeans
from prism.tokenizer.semantic_ids import add_disambiguation
from prism.tokenizer.text import item_text

FORMAT_VERSION = 2
# tokenizer.safetensors holds the projection and the codebooks. projection.npz and codebooks.npy
# hold the same arrays and are kept so tokenizers saved before v0.1 still load.
FILES = ("config.json", "tokenizer.safetensors", "projection.npz", "codebooks.npy")


@dataclass(frozen=True)
class TokenizerConfig:
    method: str = "residual-kmeans"
    # Four levels: with three, over half of a large catalog shares its codes with another item.
    # See results/tokenizer/a23-8-L3.json and a23-8-L4.json.
    levels: int = 4
    codebook_size: int = 256
    # Centre and project onto this many principal components first; None keeps the raw
    # embeddings. 64 is a starting point picked from the collision sweep; Phase 2 recall decides.
    projection_dim: int | None = 64
    whiten: bool = False
    seed: int = 0
    encoder_model: str = encoder_module.MODEL
    encoder_revision: str = encoder_module.REVISION
    encoder_max_length: int = encoder_module.MAX_LENGTH
    text_template: str = "title-brand-category-description"
    trained_on: list[str] = field(default_factory=list)
    format_version: int = FORMAT_VERSION


class SemanticIDTokenizer:
    def __init__(
        self, config: TokenizerConfig, projection: Projection, quantizer: ResidualKMeans
    ) -> None:
        self.config = config
        self.projection = projection
        self.quantizer = quantizer
        self._encoder: encoder_module.Encoder | None = None

    @classmethod
    def fit(cls, embeddings: FloatArray, config: TokenizerConfig) -> SemanticIDTokenizer:
        return cls.fit_chunks(lambda: [embeddings], config)

    @classmethod
    def fit_chunks(
        cls,
        chunks: Callable[[], Iterable[FloatArray]],
        config: TokenizerConfig,
        fit_sample: int | None = None,
    ) -> SemanticIDTokenizer:
        """Fit from embedding blocks read one at a time (see ``EmbeddingStore.chunks``).

        PCA sees every item. The codebooks are fit on the projected items, or on a seeded random
        subset of about ``fit_sample`` of them when the catalog is larger than that, so memory
        holds only the projected subset.
        """
        if config.projection_dim is None:
            first = next(iter(chunks()))
            projection = identity(first.shape[1])
        else:
            projection = fit_pca(chunks, config.projection_dim, whiten=config.whiten)

        total = sum(len(c) for c in chunks()) if fit_sample is not None else 0
        keep = 1.0 if fit_sample is None or total <= fit_sample else fit_sample / total
        rng = np.random.default_rng(config.seed)
        parts = []
        for chunk in chunks():
            projected = projection(chunk)
            if keep < 1.0:
                projected = projected[rng.random(len(projected)) < keep]
            parts.append(projected)
        quantizer = fit_residual_kmeans(
            np.concatenate(parts),
            levels=config.levels,
            codebook_size=config.codebook_size,
            seed=config.seed,
        )
        return cls(config, projection, quantizer)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(asdict(self.config), indent=2) + "\n")
        np.savez(
            directory / "projection.npz",
            mean=self.projection.mean,
            components=self.projection.components,
            scale=self.projection.scale,
            explained_variance_ratio=np.float64(self.projection.explained_variance_ratio),
        )
        np.save(directory / "codebooks.npy", self.quantizer.codebooks)
        from safetensors.numpy import save_file

        arrays = {
            "mean": self.projection.mean,
            "components": self.projection.components,
            "scale": self.projection.scale,
            "codebooks": self.quantizer.codebooks,
            "explained_variance_ratio": np.array(
                [self.projection.explained_variance_ratio], dtype=np.float64
            ),
        }
        # safetensors writes the raw buffer, so every array must be C-contiguous (the PCA
        # components are a column slice and are not).
        save_file(
            {k: np.ascontiguousarray(v) for k, v in arrays.items()},
            str(directory / "tokenizer.safetensors"),
        )

    @classmethod
    def load(cls, directory: Path) -> SemanticIDTokenizer:
        config = TokenizerConfig(**json.loads((directory / "config.json").read_text()))
        if config.format_version != FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer format {config.format_version}")
        if (directory / "tokenizer.safetensors").exists():
            from safetensors.numpy import load_file

            arrays = load_file(str(directory / "tokenizer.safetensors"))
            ratio = float(arrays["explained_variance_ratio"][0])
        else:
            with np.load(directory / "projection.npz") as p:
                arrays = {k: p[k] for k in ("mean", "components", "scale")}
                ratio = float(p["explained_variance_ratio"])
            arrays["codebooks"] = np.load(directory / "codebooks.npy")
        projection = Projection(
            mean=arrays["mean"].astype(np.float32),
            components=arrays["components"].astype(np.float32),
            scale=arrays["scale"].astype(np.float32),
            explained_variance_ratio=ratio,
        )
        codebooks = arrays["codebooks"].astype(np.float32)
        return cls(config, projection, ResidualKMeans(codebooks=codebooks))

    @classmethod
    def from_pretrained(cls, name: str, revision: str | None = None) -> SemanticIDTokenizer:
        """Load from a local directory, or from a Hugging Face repo ID such as
        ``sartajbhuvaji/prism-ads-semantic-id-tokenizer`` (needs the ``hub`` extra)."""
        path = Path(name)
        if path.is_dir():
            return cls.load(path)
        from huggingface_hub import snapshot_download

        local = snapshot_download(repo_id=name, revision=revision, allow_patterns=list(FILES))
        return cls.load(Path(local))

    @property
    def encoder(self) -> encoder_module.Encoder:
        if self._encoder is None:
            self._encoder = encoder_module.Encoder(
                model=self.config.encoder_model,
                revision=self.config.encoder_revision,
                max_length=self.config.encoder_max_length,
            )
        return self._encoder

    def embed(self, items: Sequence[Mapping[str, Any]]) -> NDArray[np.float32]:
        return self.encoder.encode([item_text(item) for item in items])

    def codes(self, embeddings: FloatArray) -> IntArray:
        """Codes without the disambiguation token, shape (n, levels)."""
        return self.quantizer.encode(self.projection(embeddings))

    def residual_mse(self, embeddings: FloatArray) -> list[float]:
        return self.quantizer.residual_mse(self.projection(embeddings))

    def semantic_ids(self, embeddings: FloatArray) -> IntArray:
        """Unique IDs for a catalog, shape (n, levels + 1)."""
        return add_disambiguation(self.codes(embeddings))

    def tokenize(self, items: Sequence[Mapping[str, Any]]) -> IntArray:
        return self.semantic_ids(self.embed(items))
