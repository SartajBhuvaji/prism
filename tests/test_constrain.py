"""Constrained decoding on the GPU (prism.decode.constrain) and the constrained engines."""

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


def tiny_t5() -> Any:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.models.tiger import TigerConfig, build_model

    torch.manual_seed(0)
    config = TigerConfig(
        d_model=16, d_kv=8, num_heads=2, d_ff=32, num_layers=1, num_decoder_layers=1
    )
    return build_model(VOCAB, config).eval()


def test_prefix_mask_matches_the_dictionary_trie() -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.beam import Catalog

    catalog = Catalog(SIDS, VOCAB)
    mask = catalog.prefix_mask("cpu")
    prefixes = [()] + [tuple(VOCAB.item_tokens(s))[:d] for s in SIDS.tolist() for d in (1, 2, 3)]
    for prefix in prefixes:
        logp = torch.zeros(VOCAB.size)
        got = mask.apply(logp, torch.tensor(prefix, dtype=torch.long))
        allowed = torch.isfinite(got).nonzero().view(-1).tolist()
        want = [EOS] if len(prefix) == VOCAB.levels else catalog.children[prefix]
        assert allowed == sorted(want), prefix
    # A prefix that is no item's: nothing may follow it.
    stray = torch.tensor([VOCAB.code_offset + 3, VOCAB.code_offset + 4 + 3])
    assert torch.isneginf(mask.apply(torch.zeros(VOCAB.size), stray)).all()


@pytest.mark.parametrize("make", [tiny_t5, tiny_decoder])
def test_processor_matches_prefix_allowed_tokens(make: Any) -> None:
    torch = pytest.importorskip("torch")
    from prism.decode.beam import Catalog, generate, left_align
    from prism.models.decoder import is_decoder_only
    from prism.train.examples import Example, encode

    model = make()
    catalog = Catalog(SIDS, VOCAB)
    sources = [encode(Example("u", h, 0), SIDS, VOCAB)[0] for h in [(1, 3), (0, 2, 5), (4,)]]
    width = max(len(s) for s in sources)
    ids = torch.tensor([s + [PAD] * (width - len(s)) for s in sources])
    mask = (ids != PAD).long()
    got, valid, total = generate(model, ids, mask, catalog, 6, 6, constrained=True, half=False)
    assert valid == total
    # The previous constraint: one Python callback per beam and step.
    kwargs: dict[str, Any] = {}
    if is_decoder_only(model):
        ids, mask = left_align(ids, mask)
        skip = ids.shape[1]
    else:
        kwargs["decoder_start_token_id"] = PAD
        skip = 1
    with torch.no_grad():
        out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            num_beams=6,
            num_return_sequences=6,
            max_new_tokens=VOCAB.levels + 1,
            early_stopping=True,
            pad_token_id=PAD,
            eos_token_id=EOS,
            prefix_allowed_tokens_fn=catalog.prefix_allowed_tokens(skip),
            **kwargs,
        )
    rows = out.view(len(sources), 6, -1).tolist()
    want = [
        list(dict.fromkeys(catalog.lookup(seq[skip : skip + VOCAB.levels]) for seq in row))
        for row in rows
    ]
    assert got == want


def test_constrained_search_finds_every_item_at_its_exact_score() -> None:
    torch = pytest.importorskip("torch")
    from prism.bench.exact import item_scores
    from prism.decode.beam import Catalog
    from prism.decode.shared import shared_beam_search
    from prism.train.examples import Example, encode

    model = tiny_decoder(2)
    catalog = Catalog(SIDS, VOCAB)
    source, _ = encode(Example("u", (1, 3), 0), SIDS, VOCAB)
    ids = torch.tensor([source])
    # As many beams as items: a constrained search keeps every item.
    codes, scores = shared_beam_search(
        model, ids, torch.ones_like(ids), VOCAB.levels, len(SIDS), False, catalog.prefix_mask("cpu")
    )
    items = catalog.lookup_tensor(codes)[0].tolist()
    assert sorted(items) == list(range(len(SIDS)))
    exact = item_scores(model, ids, SIDS, VOCAB)
    for item, score in zip(items, scores[0].tolist(), strict=True):
        assert score == pytest.approx(exact[item].item(), abs=1e-4)


def test_constrained_engines_agree() -> None:
    torch = pytest.importorskip("torch")
    from prism.bench.engines import build_engine
    from prism.decode.beam import Catalog
    from prism.train.examples import Example, encode

    catalog = Catalog(SIDS, VOCAB)
    sources = [encode(Example("u", h, 0), SIDS, VOCAB)[0] for h in [(1, 3), (0, 2, 5), (4,)]]
    width = max(len(s) for s in sources)
    ids = torch.tensor([s + [PAD] * (width - len(s)) for s in sources])
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        model = tiny_decoder(3).to(device)
        catalog = Catalog(SIDS, VOCAB)
        hf = build_engine("hf-generate-constrained-fp32", model, catalog).retrieve(ids, 4, 4)
        assert hf.valid == hf.total
        names = ["prism-shared-constrained-fp16"]
        if device == "cuda":
            names.append("prism-graph-constrained-fp16")
        for name in names:
            engine = build_engine(name, model, catalog)
            # Half precision runs only on a GPU; on a CPU the engine runs in float32.
            for _ in range(2):  # on a GPU the second call replays the captured graph
                got = engine.retrieve(ids, 4, 4)
                assert got.valid == got.total
                if device == "cpu":
                    assert got.ranked == hf.ranked
