import math

import numpy as np
import pytest

from prism.bench.metrics import ndcg_at_k, recall_at_k
from prism.decode.beam import Catalog
from prism.models.vocab import EOS, SIDVocab
from prism.train.examples import Example, encode, evaluation_examples, training_examples

VOCAB = SIDVocab(levels=3, codebook_size=4, user_buckets=5)
SIDS = np.array([[0, 1, 0], [0, 1, 1], [2, 3, 0], [3, 0, 0]])


def test_vocab_layout() -> None:
    assert VOCAB.size == 2 + 5 + 3 * 4
    assert VOCAB.item_tokens([0, 1, 0]) == [7, 12, 15]
    assert VOCAB.decode([7, 12, 15]) == (0, 1, 0)
    assert VOCAB.decode([12, 12, 15]) is None  # level-2 token in the level-1 slot
    assert VOCAB.decode([7, 12]) is None
    assert list(VOCAB.level_tokens(1)) == [11, 12, 13, 14]
    with pytest.raises(ValueError):
        VOCAB.item_tokens([0, 4, 0])


def test_user_tokens_are_stable_and_in_range() -> None:
    tokens = {VOCAB.user_token(f"u{i}") for i in range(100)}
    assert tokens <= set(range(2, 7))
    assert VOCAB.user_token("A1B2") == VOCAB.user_token("A1B2")


def test_training_examples_use_every_step_of_the_training_part() -> None:
    sequences = {"u": [0, 1, 2, 3, 0, 1]}  # training part is [0, 1, 2, 3]
    assert training_examples(sequences, max_history=2) == [
        Example("u", (0,), 1),
        Example("u", (0, 1), 2),
        Example("u", (1, 2), 3),
    ]


def test_evaluation_examples_are_leave_one_out() -> None:
    sequences = {"u": [0, 1, 2, 3, 0]}
    assert evaluation_examples(sequences, "valid", max_history=2) == [Example("u", (1, 2), 3)]
    assert evaluation_examples(sequences, "test", max_history=2) == [Example("u", (2, 3), 0)]
    with pytest.raises(ValueError):
        evaluation_examples(sequences, "train")


def test_encode_layout() -> None:
    source, target = encode(Example("u", (0, 2), 3), SIDS, VOCAB)
    assert source == [
        VOCAB.user_token("u"),
        *VOCAB.item_tokens([0, 1, 0]),
        *VOCAB.item_tokens([2, 3, 0]),
        EOS,
    ]
    assert target == [*VOCAB.item_tokens([3, 0, 0]), EOS]


def test_metrics() -> None:
    ranked = [[5, 7, 9], [1, 2], [3]]
    targets = [7, 4, 3]
    assert recall_at_k(ranked, targets, 1) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, targets, 2) == pytest.approx(2 / 3)
    assert ndcg_at_k(ranked, targets, 10) == pytest.approx((1 / math.log2(3) + 1) / 3)
    with pytest.raises(ValueError):
        recall_at_k(ranked, targets[:2], 1)


def test_catalog_lookup_and_trie() -> None:
    catalog = Catalog(SIDS, VOCAB)
    assert catalog.lookup(VOCAB.item_tokens([2, 3, 0])) == 2
    assert catalog.lookup(VOCAB.item_tokens([2, 3, 1])) is None
    assert catalog.children[()] == sorted({VOCAB.item_tokens(s)[0] for s in SIDS.tolist()})
    first = VOCAB.item_tokens([0, 1, 0])
    assert catalog.children[tuple(first[:2])] == [first[2], VOCAB.item_tokens([0, 1, 1])[2]]


def test_generation_end_to_end() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.decode.beam import generate
    from prism.models.tiger import TigerConfig, build_model

    torch.manual_seed(0)
    config = TigerConfig(
        d_model=16, d_kv=8, num_heads=2, d_ff=32, num_layers=1, num_decoder_layers=1
    )
    model = build_model(VOCAB, config).eval()
    catalog = Catalog(SIDS, VOCAB)
    source, _ = encode(Example("u", (0, 2), 3), SIDS, VOCAB)
    ids = torch.tensor([source, source])
    ranked, valid, total = generate(
        model, ids, torch.ones_like(ids), catalog, beams=4, top_k=3, constrained=True
    )
    assert total == 8
    assert valid == 8  # constrained decoding only produces real items
    assert all(1 <= len(r) <= 3 and set(r) <= {0, 1, 2, 3} for r in ranked)

    # A training step works: T5 shifts the labels right using the decoder start token.
    _, target = encode(Example("u", (0, 2), 3), SIDS, VOCAB)
    loss = model(input_ids=ids[:1], labels=torch.tensor([target])).loss
    loss.backward()
    assert torch.isfinite(loss)


def test_training_records_curve_and_history() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.models.tiger import TigerConfig, build_model
    from prism.train.tiger import TrainConfig, train

    torch.manual_seed(0)
    config = TigerConfig(
        d_model=16, d_kv=8, num_heads=2, d_ff=32, num_layers=1, num_decoder_layers=1
    )
    model = build_model(VOCAB, config)
    sequences = {f"u{i}": [0, 1, 2, 3, 0, 1] for i in range(4)}
    cfg = TrainConfig(
        batch_size=2,
        max_steps=4,
        warmup_steps=1,
        log_every=2,
        eval_every=4,
        eval_users=2,
        eval_beams=2,
        amp=False,
    )
    _, history, curve = train(
        model,
        training_examples(sequences),
        evaluation_examples(sequences, "valid"),
        SIDS,
        VOCAB,
        Catalog(SIDS, VOCAB),
        cfg,
        log=lambda _: None,
    )
    assert [c["step"] for c in curve] == [2, 4]
    assert all(c["loss"] > 0 and c["lr"] > 0 for c in curve)
    assert [h["step"] for h in history] == [4]
