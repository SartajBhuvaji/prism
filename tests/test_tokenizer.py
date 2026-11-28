import csv
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from prism.cli import app
from prism.tokenizer import encoder as encoder_module
from prism.tokenizer.projection import fit_pca, identity
from prism.tokenizer.rkmeans import fit_residual_kmeans, kmeans
from prism.tokenizer.semantic_ids import add_disambiguation, codebook_stats, collision_stats
from prism.tokenizer.text import item_text
from prism.tokenizer.tokenizer import SemanticIDTokenizer, TokenizerConfig


def blobs(centers: int, per_center: int, dim: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    means = rng.normal(scale=10.0, size=(centers, dim))
    points = means[:, None, :] + rng.normal(scale=0.1, size=(centers, per_center, dim))
    return points.reshape(-1, dim).astype(np.float32)


def test_kmeans_recovers_separated_clusters() -> None:
    x = blobs(centers=4, per_center=50)
    result = kmeans(x, k=4, seed=1)
    labels = result.labels.reshape(4, 50)
    assert all(len(set(row)) == 1 for row in labels.tolist())
    assert len({row[0] for row in labels.tolist()}) == 4


def test_kmeans_is_deterministic_for_a_seed() -> None:
    x = blobs(centers=6, per_center=20)
    a, b = kmeans(x, k=5, seed=3), kmeans(x, k=5, seed=3)
    np.testing.assert_array_equal(a.centroids, b.centroids)


def test_kmeans_keeps_every_cluster_in_use() -> None:
    x = blobs(centers=2, per_center=30)
    assert len(np.unique(kmeans(x, k=8, seed=0).labels)) == 8


def test_kmeans_needs_enough_points() -> None:
    with pytest.raises(ValueError):
        kmeans(np.zeros((3, 2), dtype=np.float32), k=4)


def test_each_level_shrinks_the_residual() -> None:
    x = blobs(centers=16, per_center=20, dim=16)
    quantizer = fit_residual_kmeans(x, levels=3, codebook_size=8, seed=0)
    mse = quantizer.residual_mse(x)
    assert mse[0] > mse[1] > mse[2]
    codes = quantizer.encode(x)
    assert codes.shape == (len(x), 3)
    reconstructed = ((x - quantizer.decode(codes)) ** 2).sum(axis=1).mean()
    assert reconstructed == pytest.approx(mse[-1], rel=1e-4)


def test_disambiguation_makes_ids_unique() -> None:
    codes = np.array([[1, 2], [1, 2], [3, 4], [1, 2]])
    ids = add_disambiguation(codes)
    assert ids.tolist() == [[1, 2, 0], [1, 2, 1], [3, 4, 0], [1, 2, 2]]
    assert collision_stats(codes) == {
        "items": 4,
        "unique_ids": 2,
        "colliding_items": 3,
        "collision_rate": 0.75,
        "largest_group": 3,
    }
    assert collision_stats(ids)["collision_rate"] == 0.0


def test_codebook_stats() -> None:
    stats = codebook_stats(np.array([[0, 1], [0, 1], [1, 1], [2, 1]]), codebook_size=4)
    assert stats[0]["used_codes"] == 3
    assert stats[0]["dead_codes"] == 1
    assert stats[0]["largest_code_share"] == 0.5
    assert stats[1]["used_codes"] == 1
    assert stats[1]["perplexity"] == 1.0


def test_item_text() -> None:
    item = {
        "title": "Rose &amp; Oud <b>Soap</b>",
        "brand": "Acme",
        "categories": [["Beauty", "Bath & Body", "Soaps"], ["Gifts"]],
        "price": 9.99,
        "description": "  Hand   made. ",
    }
    assert item_text(item) == (
        "Title: Rose & Oud Soap; Brand: Acme; Category: Beauty > Bath & Body > Soaps; "
        "Description: Hand made."
    )
    assert item_text({"title": "Only a title"}) == "Title: Only a title"
    assert item_text({"categories": "Toys"}) == "Category: Toys"


class FakeEncoder:
    """Maps each text to a fixed vector by hashing, so tests need no model."""

    def __init__(self, **_: object) -> None:
        pass

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = [np.random.default_rng(abs(hash(t)) % 2**32).normal(size=8) for t in texts]
        return np.asarray(rows, dtype=np.float32)


def test_save_load_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(encoder_module, "Encoder", FakeEncoder)
    config = TokenizerConfig(levels=2, codebook_size=4, projection_dim=4, trained_on=["test"])
    tokenizer = SemanticIDTokenizer.fit(blobs(centers=4, per_center=10), config)
    tokenizer.save(tmp_path / "tok")

    loaded = SemanticIDTokenizer.load(tmp_path / "tok")
    assert loaded.config == config
    np.testing.assert_array_equal(loaded.quantizer.codebooks, tokenizer.quantizer.codebooks)
    np.testing.assert_array_equal(loaded.projection.components, tokenizer.projection.components)
    x = blobs(centers=4, per_center=10)
    np.testing.assert_array_equal(loaded.codes(x), tokenizer.codes(x))

    catalog = tmp_path / "catalog.csv"
    catalog.write_text(
        "id,title,category\nad-1,Red shoes,Shoes\nad-2,Blue hat,Hats\nad-3,Red shoes,Shoes\n"
    )
    out = tmp_path / "ids.csv"
    result = CliRunner().invoke(
        app, ["tokenize", str(catalog), "--tokenizer", str(tmp_path / "tok"), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(out.open()))
    assert [r["id"] for r in rows] == ["ad-1", "ad-2", "ad-3"]
    ids = [r["semantic_id"].split("-") for r in rows]
    assert all(len(i) == 3 for i in ids)
    assert len({tuple(i) for i in ids}) == 3
    # Same text, same embedding: the two red shoes share codes and differ only in the last one.
    assert ids[0][:2] == ids[2][:2]
    assert int(ids[2][2]) > int(ids[0][2])


def test_cli_rejects_a_catalog_without_ids(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.csv"
    catalog.write_text("title\nRed shoes\n")
    result = CliRunner().invoke(app, ["tokenize", str(catalog), "--tokenizer", str(tmp_path)])
    assert result.exit_code == 1


def test_pca_matches_svd_and_chunking() -> None:
    x = np.random.default_rng(0).normal(size=(200, 6)).astype(np.float32) * np.arange(1, 7)
    projection = fit_pca(lambda: [x[:70], x[70:]], out_dim=3)
    centred = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    np.testing.assert_allclose(np.abs(projection(x)), np.abs(centred @ vt[:3].T), atol=1e-3)
    assert projection.explained_variance_ratio == pytest.approx(
        float(np.sum(s[:3] ** 2)) / float(np.sum(s**2)), rel=1e-4
    )
    np.testing.assert_allclose(
        fit_pca(lambda: [x], out_dim=3).components, projection.components, atol=1e-6
    )


def test_whitening_gives_unit_variance() -> None:
    x = np.random.default_rng(1).normal(size=(500, 5)).astype(np.float32) * np.arange(1, 6)
    np.testing.assert_allclose(
        fit_pca(lambda: [x], out_dim=4, whiten=True)(x).var(axis=0), 1.0, rtol=1e-3
    )


def test_identity_projection() -> None:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    np.testing.assert_array_equal(identity(3)(x), x)


def test_fit_chunks_matches_fit_and_subsamples() -> None:
    x = blobs(centers=8, per_center=25, dim=6)
    config = TokenizerConfig(levels=2, codebook_size=4, projection_dim=3)
    whole = SemanticIDTokenizer.fit(x, config)
    chunked = SemanticIDTokenizer.fit_chunks(lambda: [x[:90], x[90:]], config)
    np.testing.assert_allclose(
        chunked.projection.components, whole.projection.components, atol=1e-5
    )
    np.testing.assert_array_equal(chunked.codes(x), whole.codes(x))

    sampled = SemanticIDTokenizer.fit_chunks(lambda: [x[:90], x[90:]], config, fit_sample=60)
    assert sampled.quantizer.codebooks.shape == (2, 4, 3)


def test_safetensors_and_legacy_files_load_the_same(tmp_path: Path) -> None:
    x = blobs(centers=4, per_center=10)
    tokenizer = SemanticIDTokenizer.fit(
        x, TokenizerConfig(levels=2, codebook_size=4, projection_dim=4)
    )
    tokenizer.save(tmp_path / "tok")
    assert (tmp_path / "tok" / "tokenizer.safetensors").exists()
    new = SemanticIDTokenizer.load(tmp_path / "tok")
    (tmp_path / "tok" / "tokenizer.safetensors").unlink()  # a tokenizer saved before v0.1
    old = SemanticIDTokenizer.load(tmp_path / "tok")
    np.testing.assert_array_equal(new.codes(x), old.codes(x))
    np.testing.assert_array_equal(new.codes(x), tokenizer.codes(x))
    assert new.projection.explained_variance_ratio == old.projection.explained_variance_ratio
