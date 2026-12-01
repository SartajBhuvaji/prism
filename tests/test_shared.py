"""Beam search with the history's KV cache shared across beams (prism.decode.shared)."""

from typing import Any

import numpy as np
import pytest

from prism.models.vocab import EOS, PAD, SIDVocab

VOCAB = SIDVocab(levels=3, codebook_size=4, user_buckets=5)
SIDS = np.array([[0, 1, 0], [0, 1, 1], [2, 3, 0], [3, 0, 0], [1, 2, 0], [2, 2, 0]])


def tiny_decoder(seed: int = 0) -> Any:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.models.decoder import DecoderConfig, build_decoder

    torch.manual_seed(seed)
    config = DecoderConfig(
        hidden_size=32,
        intermediate_size=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        attention_dropout=0.0,
    )
    return build_decoder(VOCAB, config).eval()


def reference_search(model: Any, prompt: list[int], levels: int, beams: int) -> Any:
    """The same search without a cache: every step reruns the whole sequence of every beam."""
    import torch

    seqs: list[list[int]] = [[]]
    scores = torch.zeros(1)
    with torch.no_grad():
        for step in range(levels + 1):
            rows = torch.tensor([prompt + s for s in seqs])
            logp = torch.log_softmax(model(rows).logits[:, -1].float(), -1)
            if step == levels:
                scores = scores + logp[:, EOS]
                break
            top = (scores[:, None] + logp).view(-1).topk(min(beams, logp.numel()))
            size = logp.shape[-1]
            seqs = [seqs[int(i) // size] + [int(i) % size] for i in top.indices]
            scores = top.values
    order = scores.argsort(descending=True)
    return [seqs[int(i)] for i in order], scores[order]


def test_matches_a_search_without_cache() -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.shared import shared_beam_search

    model = tiny_decoder()
    prompt = [3, 7, 12, 15, 9, 13, 16, EOS]
    ids = torch.tensor([prompt])
    codes, scores = shared_beam_search(model, ids, torch.ones_like(ids), 3, 8, half=False)
    want, want_scores = reference_search(model, prompt, 3, 8)
    assert codes[0].tolist() == want
    torch.testing.assert_close(scores[0], want_scores, rtol=1e-5, atol=1e-5)


def test_padding_does_not_change_the_beams() -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.shared import shared_beam_search

    model = tiny_decoder(1)
    short = [4, 9, 14, 17, EOS]
    long = [2, 7, 12, 15, 8, 13, 16, 9, 14, 17, EOS]
    alone, alone_scores = shared_beam_search(
        model, torch.tensor([short]), torch.ones(1, len(short), dtype=torch.long), 3, 6, False
    )
    batch = torch.tensor([short + [PAD] * (len(long) - len(short)), long])
    codes, scores = shared_beam_search(model, batch, (batch != PAD).long(), 3, 6, False)
    assert codes[0].tolist() == alone[0].tolist()
    torch.testing.assert_close(scores[0], alone_scores[0], rtol=1e-5, atol=1e-5)


def test_scores_are_the_exact_item_scores() -> None:
    torch = pytest.importorskip("torch")
    from prism.bench.exact import item_scores
    from prism.decode.beam import Catalog
    from prism.decode.shared import shared_beam_search
    from prism.train.examples import Example, encode

    model = tiny_decoder(2)
    catalog = Catalog(SIDS, VOCAB)
    source, _ = encode(Example("u", (1, 3), 0), SIDS, VOCAB)
    ids = torch.tensor([source])
    # Enough beams to keep every code sequence: every item is found, ranked by its exact score.
    beams = VOCAB.size**VOCAB.levels
    codes, scores = shared_beam_search(model, ids, torch.ones_like(ids), VOCAB.levels, beams, False)
    found = {}
    for tokens, score in zip(codes[0].tolist(), scores[0].tolist(), strict=True):
        item = catalog.lookup(tokens)
        if item is not None:
            found[item] = score
    exact = item_scores(model, ids, SIDS, VOCAB)
    assert sorted(found) == list(range(len(SIDS)))
    for item, score in found.items():
        assert score == pytest.approx(exact[item].item(), abs=1e-4)


def test_engine_returns_items_and_needs_a_decoder() -> None:
    torch = pytest.importorskip("torch")
    from prism.bench.engines import build_engine
    from prism.decode.beam import Catalog
    from prism.train.examples import Example, encode

    model = tiny_decoder(3)
    catalog = Catalog(SIDS, VOCAB)
    sources = [encode(Example("u", h, 0), SIDS, VOCAB)[0] for h in [(1, 3), (0, 2, 5), (4,)]]
    width = max(len(s) for s in sources)
    ids = torch.tensor([s + [PAD] * (width - len(s)) for s in sources])
    shared = build_engine("prism-shared-fp32", model, catalog).retrieve(ids, beams=8, top_k=8)
    assert shared.total == 3 * 8
    assert 0 <= shared.valid <= shared.total
    assert all(len(set(r)) == len(r) for r in shared.ranked)
    with pytest.raises(ValueError):
        from prism.models.tiger import TigerConfig, build_model

        t5 = build_model(VOCAB, TigerConfig(d_model=16, d_kv=8, num_heads=2, d_ff=32, num_layers=1))
        build_engine("prism-shared-fp16", t5, catalog)


def test_tensor_lookup_matches_the_dictionary() -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.beam import Catalog

    catalog = Catalog(SIDS, VOCAB)
    rng = np.random.default_rng(0)
    # Real items, random code tuples (mostly not items) and tokens outside the code blocks.
    rows = [VOCAB.item_tokens(sid) for sid in SIDS.tolist()]
    rows += [
        [VOCAB.code_offset + lvl * 4 + int(rng.integers(4)) for lvl in range(3)] for _ in range(40)
    ]
    rows += [[EOS, 1, 2], [PAD, PAD, PAD], [VOCAB.size - 1] * 3, [VOCAB.code_offset] * 3]
    got = catalog.lookup_tensor(torch.tensor(rows).view(2, -1, 3)).view(-1).tolist()
    assert got == [-1 if catalog.lookup(r) is None else catalog.lookup(r) for r in rows]


def test_own_prefill_matches_the_hugging_face_prefill() -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.shared import _search

    model = tiny_decoder(4)
    short = [4, 9, 14, 17, EOS]
    long = [2, 7, 12, 15, 8, 13, 16, 9, 14, 17, EOS]
    batch = torch.tensor([short + [PAD] * (len(long) - len(short)), long])
    mask = (batch != PAD).long()
    with torch.inference_mode():
        want = _search(model, batch, mask, 3, 6)
        got = _search(model, batch, mask, 3, 6, own_prefill=True)
    assert got[0].tolist() == want[0].tolist()
    torch.testing.assert_close(got[1], want[1], rtol=1e-5, atol=1e-5)


def test_graphed_search_pads_prompts_without_changing_beams() -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.shared import GraphedSearch, shared_beam_search

    model = tiny_decoder(5)
    ids = torch.tensor([[3, 7, 12, 15, 9, 13, 16, EOS], [PAD, PAD, 4, 9, 14, 17, 2, EOS]])
    mask = (ids != PAD).long()
    want = shared_beam_search(model, ids, mask, 3, 8, half=False)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        search = GraphedSearch(model.to(device), 3, half=False, prompt=16)
        for _ in range(2):  # the second call on CUDA replays the captured graph
            codes, scores = search(ids.to(device), mask.to(device), 8)
            assert codes.tolist() == want[0].tolist()
            torch.testing.assert_close(scores.cpu(), want[1], rtol=1e-4, atol=1e-4)
        # A batch of another width pads to the same length and replays the same graph.
        wide = torch.nn.functional.pad(ids, (0, 3), value=PAD)
        got = search(wide.to(device), (wide != PAD).long().to(device), 8)
        assert got[0].tolist() == want[0].tolist()
        if device == "cuda":
            assert len(search.graphs) == 1
    model.cpu()
