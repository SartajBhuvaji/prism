"""The decoder-only generator: model shape, training batches, beam search and exact scores."""

from typing import Any

import numpy as np
import pytest

from prism.models.vocab import EOS, PAD, SIDVocab

VOCAB = SIDVocab(levels=3, codebook_size=4, user_buckets=5)
SIDS = np.array([[0, 1, 0], [0, 1, 1], [2, 3, 0], [3, 0, 0], [1, 2, 0], [2, 2, 0]])


def tiny_decoder() -> Any:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.models.decoder import DecoderConfig, build_decoder

    torch.manual_seed(0)
    config = DecoderConfig(
        hidden_size=16,
        intermediate_size=32,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        attention_dropout=0.0,
    )
    return build_decoder(VOCAB, config).eval()


def test_default_size_matches_the_tiger_baseline() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.models.decoder import DecoderConfig, build, build_decoder, is_decoder_only
    from prism.models.tiger import count_parameters

    vocab = SIDVocab(levels=4, codebook_size=256, user_buckets=2000)
    model = build_decoder(vocab, DecoderConfig())
    assert is_decoder_only(model)
    # The TIGER baseline has 4.85M parameters.
    assert 4.5e6 < count_parameters(model) < 5.2e6
    assert not is_decoder_only(build(vocab, {"user_buckets": 2000}))


def test_decoder_batches_label_only_the_target() -> None:
    torch = pytest.importorskip("torch")
    from prism.train.tiger import _batch

    pairs = [([7, 8, EOS], [20, 21, EOS]), ([7, EOS], [22, 23, EOS])]
    ids, mask, labels = _batch(pairs, torch.device("cpu"), decoder_only=True)
    assert ids.tolist() == [[7, 8, EOS, 20, 21, EOS], [7, EOS, 22, 23, EOS, PAD]]
    assert mask.tolist() == [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]]
    assert labels.tolist() == [[-100, -100, -100, 20, 21, EOS], [-100, -100, 22, 23, EOS, -100]]


def test_left_align_keeps_token_order() -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.beam import left_align

    ids = torch.tensor([[5, 6, 7], [8, 9, PAD], [4, PAD, PAD]])
    out, mask = left_align(ids, (ids != PAD).long())
    assert out.tolist() == [[5, 6, 7], [PAD, 8, 9], [PAD, PAD, 4]]
    assert mask.tolist() == [[1, 1, 1], [0, 1, 1], [0, 0, 1]]


def test_padding_does_not_change_the_result() -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.beam import Catalog, generate
    from prism.train.examples import Example, encode

    model = tiny_decoder()
    catalog = Catalog(SIDS, VOCAB)
    short, _ = encode(Example("a", (1,), 0), SIDS, VOCAB)
    long, _ = encode(Example("b", (0, 2, 3, 4), 1), SIDS, VOCAB)
    alone = torch.tensor([short])
    alone_ranked, _, _ = generate(model, alone, torch.ones_like(alone), catalog, 6, 6, half=False)
    batch = torch.tensor([short + [PAD] * (len(long) - len(short)), long])
    ranked, _, _ = generate(model, batch, (batch != PAD).long(), catalog, 6, 6, half=False)
    assert ranked[0] == alone_ranked[0]


def test_exact_scores_match_the_model_loss() -> None:
    torch = pytest.importorskip("torch")
    from prism.bench.exact import item_scores
    from prism.train.examples import Example, encode
    from prism.train.tiger import _batch

    model = tiny_decoder()
    source, _ = encode(Example("u", (0, 2), 3), SIDS, VOCAB)
    scores = item_scores(model, torch.tensor([source]), SIDS, VOCAB, chunk=4)
    for item in range(len(SIDS)):
        pair = encode(Example("u", (0, 2), item), SIDS, VOCAB)
        ids, mask, labels = _batch([pair], torch.device("cpu"), decoder_only=True)
        with torch.no_grad():
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        assert scores[item].item() == pytest.approx(-loss.item() * len(pair[1]), rel=1e-4)


def test_beam_search_ranks_items_by_the_exact_score() -> None:
    torch = pytest.importorskip("torch")
    from prism.bench.exact import item_scores
    from prism.decode.beam import Catalog, generate
    from prism.train.examples import Example, encode

    model = tiny_decoder()
    catalog = Catalog(SIDS, VOCAB)
    source, _ = encode(Example("u", (1, 3), 0), SIDS, VOCAB)
    ids = torch.tensor([source])
    ranked, valid, total = generate(
        model, ids, torch.ones_like(ids), catalog, beams=6, top_k=6, constrained=True, half=False
    )
    assert valid == total == 6
    scores = item_scores(model, ids, SIDS, VOCAB)
    found = [scores[i].item() for i in ranked[0]]
    assert sorted(ranked[0]) == list(range(len(SIDS)))
    assert found == sorted(found, reverse=True)


def test_training_lowers_the_loss() -> None:
    pytest.importorskip("torch")
    from prism.decode.beam import Catalog
    from prism.train.examples import evaluation_examples, training_examples
    from prism.train.tiger import TrainConfig, train

    model = tiny_decoder()
    sequences = {f"u{i}": [0, 1, 2, 3, 0, 1] for i in range(8)}
    cfg = TrainConfig(
        batch_size=4,
        lr=1e-2,
        max_steps=60,
        warmup_steps=1,
        log_every=20,
        eval_every=60,
        eval_users=2,
        eval_beams=4,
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
    assert curve[-1]["loss"] < curve[0]["loss"]
    assert history and 0.0 <= history[-1]["validity"] <= 1.0


def test_saved_checkpoints_carry_rope_theta_at_the_top_level(tmp_path: Any) -> None:
    torch = pytest.importorskip("torch")
    import json

    from transformers import AutoModelForCausalLM

    from prism.models.decoder import save

    model = tiny_decoder()
    save(model, tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    # Read by loaders that predate transformers 5's rope_parameters, such as sid-gr-inference.
    assert config["rope_theta"] == config["rope_parameters"]["rope_theta"] == 10_000.0
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    ids = torch.tensor([[2, 7, 12, 1]])
    with torch.no_grad():
        assert torch.equal(model(ids).logits, loaded(ids).logits)


def test_dropout_is_active_in_training_only() -> None:
    torch = pytest.importorskip("torch")
    from prism.models.decoder import DecoderConfig, build_decoder

    config = DecoderConfig(
        hidden_size=16,
        intermediate_size=32,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        attention_dropout=0.0,
        dropout=0.5,
    )
    torch.manual_seed(0)
    model = build_decoder(VOCAB, config)
    plain = tiny_decoder()
    plain.load_state_dict(model.state_dict())
    ids = torch.tensor([[2, 7, 12, 1]])
    model.train()
    assert not torch.equal(model(ids).logits, model(ids).logits)
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(ids).logits, plain(ids).logits)
