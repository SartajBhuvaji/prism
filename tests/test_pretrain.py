import gzip
from pathlib import Path

import numpy as np
import pytest

from prism.data import amazon2023_5core as fivecore
from prism.models.vocab import SIDVocab
from prism.train.examples import encode, evaluation_examples, training_examples
from prism.train.stream import SequenceExamples

VOCAB = SIDVocab(levels=3, codebook_size=4, user_buckets=5)
SIDS = np.array([[0, 1, 0], [0, 1, 1], [2, 3, 0], [3, 0, 0], [1, 2, 0], [2, 2, 0]], np.int16)
SEQUENCES = {
    "alice": [0, 1, 2, 3, 4, 5, 0],
    "bob": [2, 3, 4],
    "carol": [5, 4, 3, 2, 1],
}


def data() -> fivecore.Sequences:
    users = list(SEQUENCES)
    items = np.concatenate([SEQUENCES[u] for u in users]).astype(np.int32)
    lengths = [len(SEQUENCES[u]) for u in users]
    return fivecore.Sequences(
        sids=SIDS,
        items=items,
        offsets=np.r_[0, np.cumsum(lengths)].astype(np.int64),
        user_bucket=np.array([fivecore.user_bucket(u, VOCAB.user_buckets) for u in users]),
        category=np.zeros(len(users), np.uint8),
        stats={},
    )


def test_user_bucket_matches_the_vocabulary() -> None:
    for user in ("alice", "AEVPPTMG43C6GWSR7I2UGRQN7WFQ"):
        bucket = fivecore.user_bucket(user, VOCAB.user_buckets)
        assert VOCAB.user_offset + bucket == VOCAB.user_token(user)


@pytest.mark.parametrize("max_history", [2, 20])
def test_streamed_batches_match_encode(max_history: int) -> None:
    stream = SequenceExamples(data(), VOCAB, max_history)
    expected = training_examples(SEQUENCES, max_history)
    assert len(stream) == len(expected)
    ids, mask, labels = stream.batch(np.arange(len(stream)))
    for row, example in enumerate(expected):
        source, target = encode(example, SIDS.astype(np.int64), VOCAB)
        n = len(source) + len(target)
        assert ids[row, :n].tolist() == source + target
        assert mask[row].tolist() == [1] * n + [0] * (ids.shape[1] - n)
        assert labels[row, len(source) : n].tolist() == target
        assert (labels[row, : len(source)] == -100).all()
        assert (labels[row, n:] == -100).all()


@pytest.mark.parametrize("split", ["valid", "test"])
def test_streamed_evaluation_prompts_match_encode(split: str) -> None:
    stream = SequenceExamples(data(), VOCAB, max_history=3)
    prompts, targets = stream.evaluation(split, np.arange(len(SEQUENCES)))
    expected = evaluation_examples(SEQUENCES, split, max_history=3)
    assert targets == [e.target for e in expected]
    assert prompts == [encode(e, SIDS.astype(np.int64), VOCAB)[0] for e in expected]


def test_epochs_cover_every_example_once_per_epoch() -> None:
    stream = SequenceExamples(data(), VOCAB)
    batches = stream.epochs(np.random.default_rng(0), batch_size=len(stream))
    first, second = next(batches), next(batches)
    batches.close()
    assert sorted(map(tuple, first[0].tolist())) == sorted(map(tuple, second[0].tolist()))


def test_uniqueness_codes_count_within_each_group() -> None:
    codes = np.array([[1, 2], [3, 4], [1, 2], [1, 2], [3, 4], [0, 0]])
    assert fivecore.uniqueness_codes(codes).tolist() == [0, 0, 1, 2, 1, 0]


def write_category(
    raw: Path,
    codes_dir: Path,
    name: str,
    splits: dict[str, list[tuple[str, str, int]]],
    codes: dict[str, list[int]],
) -> None:
    folder = raw / "benchmark/5core/last_out"
    folder.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        lines = ["user_id,parent_asin,rating,timestamp"]
        lines += [f"{u},{a},5.0,{t}" for u, a, t in rows]
        (folder / f"{name}.{split}.csv").write_text("\n".join(lines) + "\n")
    codes_dir.mkdir(parents=True, exist_ok=True)
    np.save(codes_dir / f"{name}.npy", np.array(list(codes.values()), np.uint8))
    with gzip.open(codes_dir / f"{name}.asins.txt.gz", "wt") as f:
        f.write("\n".join(codes) + "\n")


def test_build(tmp_path: Path) -> None:
    raw, codes_dir, out = tmp_path / "raw", tmp_path / "codes", tmp_path / "out"
    # Category A: u1's training rows are out of time order; u2's test item has no codes, so u2 is
    # dropped; X has no codes and leaves u3's training part.
    write_category(
        raw,
        codes_dir,
        "A",
        {
            "train": [
                ("u1", "P", 30),
                ("u1", "Q", 10),
                ("u1", "R", 20),
                ("u2", "P", 1),
                ("u2", "Q", 2),
                ("u3", "X", 1),
                ("u3", "P", 2),
                ("u3", "Q", 3),
            ],
            "valid": [("u1", "P", 40), ("u2", "R", 3), ("u3", "R", 4)],
            "test": [("u1", "Q", 50), ("u2", "X", 4), ("u3", "P", 5)],
        },
        {"P": [1, 2, 3, 4], "Q": [1, 2, 3, 4], "R": [5, 6, 7, 8]},
    )
    # Category B shares item Q with A, with the same codes, and one more item S colliding with
    # P and Q.
    write_category(
        raw,
        codes_dir,
        "B",
        {
            "train": [("u1", "S", 1), ("u1", "Q", 2)],
            "valid": [("u1", "S", 3)],
            "test": [("u1", "Q", 4)],
        },
        {"S": [1, 2, 3, 4], "Q": [1, 2, 3, 4]},
    )
    stats = fivecore.build(["A", "B"], raw, codes_dir, out, user_buckets=7, log=lambda _: None)
    built = fivecore.load(out)
    with gzip.open(out / "catalog_asins.txt.gz", "rt") as f:
        asins = f.read().split()
    assert asins == ["P", "Q", "R", "S"]
    assert built.sids.tolist() == [
        [1, 2, 3, 4, 0],
        [1, 2, 3, 4, 1],
        [5, 6, 7, 8, 0],
        [1, 2, 3, 4, 2],
    ]
    named = [[asins[i] for i in built.sequence(s)] for s in range(len(built))]
    assert named == [list("QRPPQ"), list("PQRP"), list("SQSQ")]
    assert built.category.tolist() == [0, 0, 1]
    assert built.user_bucket.tolist() == [fivecore.user_bucket(u, 7) for u in ("u1", "u3", "u1")]
    assert stats["per_category"]["A"]["sequences_dropped"] == 1
    assert stats["per_category"]["A"]["items_without_codes"] == 1
    assert stats["largest_collision_group"] == 3
    assert stats["training_examples"] == 2 + 1 + 1


def test_streamed_training_runs() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.decode.beam import Catalog
    from prism.models.decoder import DecoderConfig, build_decoder
    from prism.train.tiger import TrainConfig, train_batches

    torch.manual_seed(0)
    model = build_decoder(
        VOCAB,
        DecoderConfig(
            hidden_size=16,
            intermediate_size=32,
            num_layers=2,
            num_heads=2,
            num_kv_heads=1,
            head_dim=8,
            attention_dropout=0.0,
        ),
    )
    stream = SequenceExamples(data(), VOCAB)
    prompts, targets = stream.evaluation("valid", np.arange(len(SEQUENCES)))
    cfg = TrainConfig(
        batch_size=2,
        max_steps=4,
        warmup_steps=1,
        log_every=2,
        eval_every=4,
        eval_beams=2,
        amp=False,
    )
    _, history, curve = train_batches(
        model,
        stream.epochs(np.random.default_rng(0), 2),
        prompts,
        targets,
        Catalog(SIDS.astype(np.int64), VOCAB),
        cfg,
        log=lambda _: None,
    )
    assert [c["step"] for c in curve] == [2, 4]
    assert history[-1]["step"] == 4 and history[-1]["users"] == len(SEQUENCES)


def test_length_buckets_keep_every_example() -> None:
    stream = SequenceExamples(data(), VOCAB, max_history=2)
    batches = stream.epochs(np.random.default_rng(0), batch_size=2, length_buckets=3)
    rows = [row for _ in range(len(stream) // 2) for row in next(batches)[0].tolist()]
    batches.close()
    expected = stream.batch(np.arange(len(stream) // 2 * 2))[0]
    width = expected.shape[1]
    padded = sorted(tuple(r + [0] * (width - len(r))) for r in rows)
    assert len(padded) == len(stream) // 2 * 2
    assert set(padded) <= {tuple(r) for r in expected.tolist()}


@pytest.mark.parametrize("decoder_only", [True, False])
def test_loss_matches_the_model_loss(decoder_only: bool) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.models.decoder import DecoderConfig, build_decoder
    from prism.models.tiger import TigerConfig, build_model
    from prism.train.tiger import _batch, loss

    torch.manual_seed(0)
    if decoder_only:
        model = build_decoder(
            VOCAB,
            DecoderConfig(
                hidden_size=16,
                intermediate_size=32,
                num_layers=2,
                num_heads=2,
                num_kv_heads=1,
                head_dim=8,
                attention_dropout=0.0,
            ),
        ).eval()
    else:
        model = build_model(
            VOCAB,
            TigerConfig(
                d_model=16, d_kv=8, num_heads=2, d_ff=32, num_layers=1, num_decoder_layers=1
            ),
        ).eval()
    pairs = [encode(e, SIDS.astype(np.int64), VOCAB) for e in training_examples(SEQUENCES)]
    ids, mask, labels = _batch(pairs, torch.device("cpu"), decoder_only)
    expected = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    assert torch.allclose(loss(model, ids, mask, labels), expected, atol=1e-6)


def test_accumulated_micro_batches_match_one_batch() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.decode.beam import Catalog
    from prism.models.decoder import DecoderConfig, build_decoder
    from prism.train.tiger import TrainConfig, train_batches

    stream = SequenceExamples(data(), VOCAB)
    rows = np.arange(8) % len(stream)
    prompts, targets = stream.evaluation("valid", np.arange(1))
    catalog = Catalog(SIDS.astype(np.int64), VOCAB)
    params, losses = [], []
    for accumulate, groups in ((1, [rows]), (2, [rows[:4], rows[4:]])):
        torch.manual_seed(0)
        model = build_decoder(
            VOCAB,
            DecoderConfig(
                hidden_size=16,
                intermediate_size=32,
                num_layers=2,
                num_heads=2,
                num_kv_heads=1,
                head_dim=8,
                attention_dropout=0.0,
            ),
        )
        cfg = TrainConfig(
            batch_size=8,
            accumulate=accumulate,
            max_steps=1,
            warmup_steps=1,
            eval_beams=2,
            amp=False,
        )
        model, history, _ = train_batches(
            model,
            iter([stream.batch(g) for g in groups]),
            prompts,
            targets,
            catalog,
            cfg,
            log=lambda _: None,
        )
        params.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
        losses.append(history[0]["loss"])
    assert losses[0] == pytest.approx(losses[1], abs=1e-4)
    assert torch.allclose(params[0], params[1], atol=1e-6)


def test_micro_batch_size_must_divide() -> None:
    from prism.train.tiger import TrainConfig

    assert TrainConfig(batch_size=1024, accumulate=2).micro_batch_size() == 512
    with pytest.raises(ValueError):
        TrainConfig(batch_size=1000, accumulate=3).micro_batch_size()


def test_pad_width_pads_on_the_right_to_a_multiple() -> None:
    torch = pytest.importorskip("torch")
    from prism.train.tiger import pad_width

    ids = torch.ones(2, 5, dtype=torch.long)
    mask, labels = torch.ones_like(ids), torch.full_like(ids, 7)
    p_ids, p_mask, p_labels = pad_width(ids, mask, labels, 16)
    assert p_ids.shape == (2, 16)
    assert (p_ids[:, 5:] == 0).all() and (p_mask[:, 5:] == 0).all()
    assert (p_labels[:, 5:] == -100).all() and (p_labels[:, :5] == 7).all()
    assert pad_width(p_ids, p_mask, p_labels, 16)[0] is p_ids
