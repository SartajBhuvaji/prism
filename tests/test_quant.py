"""Simulated lower-precision formats (prism.quant) and their use in the shared-history search."""

from typing import Any

import pytest

from prism.models.vocab import SIDVocab

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from prism.decode.beam import Catalog  # noqa: E402
from prism.quant import formats  # noqa: E402

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
VOCAB = SIDVocab(levels=3, codebook_size=4, user_buckets=5)


def tiny_decoder(seed: int = 0) -> Any:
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


def sample(*shape: int, seed: int = 0) -> Any:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g) * torch.linspace(0.1, 10, shape[-1])


def test_fp8_rows_lands_on_float8_values_with_one_scale_per_row() -> None:
    x = sample(4, 256)
    y = formats.fp8_rows(x)
    scale = x.abs().amax(-1, keepdim=True) / formats.FP8_MAX
    stored = y / scale
    # float8 values, up to float32 rounding of the division
    assert torch.allclose(stored.to(torch.float8_e4m3fn).float(), stored, rtol=1e-6, atol=0)
    assert torch.allclose(y.abs().amax(-1), x.abs().amax(-1))  # the row maximum is kept
    assert ((y - x).abs() <= x.abs() * 2**-4 + 1e-6).all()  # 3 mantissa bits: half-ulp error
    assert torch.equal(formats.fp8_rows(y), y)  # rounding twice changes nothing


def test_int4_groups_use_16_levels_from_min_to_max() -> None:
    x = sample(3, 256)
    y = formats.int4_groups(x)
    for group in y.reshape(3, 2, 128).reshape(-1, 128):
        assert len(group.unique()) <= 16
    groups, out = x.reshape(-1, 128), y.reshape(-1, 128)
    assert torch.allclose(out.amin(-1), groups.amin(-1))
    assert torch.allclose(out.amax(-1), groups.amax(-1), atol=1e-5)
    step = (groups.amax(-1) - groups.amin(-1)) / 15
    assert ((out - groups).abs() <= step[:, None] / 2 + 1e-5).all()
    with pytest.raises(ValueError, match="multiple of 128"):
        formats.int4_groups(torch.zeros(2, 100))


def test_nvfp4_blocks_are_e2m1_values_times_a_float8_block_scale() -> None:
    x = sample(2, 64)
    y = formats.nvfp4_blocks(x)
    blocks, out = x.reshape(-1, 16), y.reshape(-1, 16)
    tensor_scale = x.abs().amax() / (6 * 448)
    stored = (blocks.abs().amax(-1) / 6 / tensor_scale).to(torch.float8_e4m3fn).float()
    scale = (stored * tensor_scale)[:, None]
    grid = torch.tensor(E2M1)
    codes = (out / scale).abs()
    assert ((codes[..., None] - grid).abs().amin(-1) < 1e-4).all()  # every value on the grid
    # Each value is the grid point nearest the input (half a grid step at most).
    assert ((out - blocks).abs() <= scale * 1.0 + 1e-6).all()
    with pytest.raises(ValueError, match="multiple of 16"):
        formats.nvfp4_blocks(torch.zeros(2, 20))


def test_e2m1_rounding_ties_to_even() -> None:
    got = formats._round_e2m1(torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -2.5]))
    assert got.tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -2.0]


def test_kv_formats_round_each_vector_alone() -> None:
    x = sample(2, 3, 5, 64)
    for name, fn in formats.KV_FORMATS.items():
        y = fn(x)
        assert y.shape == x.shape and y.dtype == x.dtype, name
        # Scaling one vector does not change how the others are rounded.
        x2 = x.clone()
        x2[0, 0, 0] *= 1000
        assert torch.equal(fn(x2)[1], y[1]), name


def test_formats_keep_the_input_dtype() -> None:
    x = sample(4, 128).half()
    for fn in (formats.fp8_rows, formats.int4_groups, formats.nvfp4_blocks):
        assert fn(x).dtype == torch.float16


def test_simulate_rounds_a_copy_and_leaves_the_original() -> None:
    from prism.quant.simulate import quantized_linears, simulate

    model = tiny_decoder()
    before = {n: p.clone() for n, p in model.named_parameters()}
    q = simulate(model, "fp8")
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    names = {n for n, _ in quantized_linears(q)}
    assert len(names) == 2 * 7  # q, k, v, o, gate, up, down in each of the two layers
    for name, p in q.named_parameters():
        layer = name.removesuffix(".weight")
        if layer in names:
            assert torch.equal(p, formats.fp8_rows(before[name])), name
        else:
            assert torch.equal(p, before[name]), name  # embeddings and norms untouched
    with pytest.raises(ValueError, match="unknown weight format"):
        simulate(model, "int2")


def test_activations_are_rounded_only_by_formats_that_say_so() -> None:
    from prism.quant.simulate import simulate

    model = tiny_decoder()
    x = sample(3, 64, seed=1)
    for name, (_, round_input) in formats.WEIGHT_FORMATS.items():
        if round_input is None:
            continue  # int4 is weight-only
        linear = simulate(model, name).model.layers[0].mlp.down_proj  # 64 inputs
        with torch.no_grad():
            got = linear(x)
            expected = torch.nn.functional.linear(round_input(x), linear.weight)
        assert torch.allclose(got, expected), name
    assert formats.WEIGHT_FORMATS["int4"][1] is None  # weight-only


def test_identity_kv_hook_changes_nothing_and_fp8_cache_changes_little() -> None:
    from prism.decode.shared import shared_beam_search

    model = tiny_decoder()
    ids = torch.tensor([[3, 7, 12, 15, 9, 13, 16, 1], [0, 0, 3, 8, 11, 14, 16, 1]])
    mask = (ids != 0).long()
    codes, scores = shared_beam_search(model, ids, mask, 3, 8, half=False)
    same_codes, same_scores = shared_beam_search(model, ids, mask, 3, 8, half=False, kv=lambda t: t)
    assert torch.equal(codes, same_codes) and torch.equal(scores, same_scores)
    seen: list[tuple[int, ...]] = []

    def record(t: Any) -> Any:
        seen.append(tuple(t.shape))
        return formats.fp8_rows(t)

    _, fp8_scores = shared_beam_search(model, ids, mask, 3, 8, half=False, kv=record)
    assert torch.allclose(fp8_scores, scores, atol=0.05)
    # History keys and values once per layer, [B, kv heads, P, d]; then each step's new ones.
    assert seen[0] == (2, 2, 8, 8) and seen[4] == (2, 8, 2, 8)


def test_graphed_search_on_cpu_passes_the_kv_hook() -> None:
    from prism.decode.shared import GraphedSearch

    model = tiny_decoder()
    ids = torch.tensor([[3, 7, 12, 15, 9, 13, 16, 1]])
    calls: list[int] = []

    def kv(t: Any) -> Any:
        calls.append(1)
        return t

    search = GraphedSearch(model, 3, half=False, kv=kv)
    search(ids, torch.ones_like(ids), 4)
    assert calls


def test_engine_names_take_precision_suffixes() -> None:
    import numpy as np

    from prism.bench.engines import SharedHistory, build_engine

    model = tiny_decoder()
    catalog = Catalog(np.array([[0, 1, 0], [0, 1, 1], [2, 3, 0]]), VOCAB)
    plain = build_engine("prism-shared-fp32", model, catalog)
    assert isinstance(plain, SharedHistory) and plain.kv is None and plain.model is model
    both = build_engine("prism-shared-fp32-wint4-kvfp8", model, catalog)
    assert isinstance(both, SharedHistory)
    assert both.name == "prism-shared-fp32-wint4-kvfp8"
    assert both.kv is formats.fp8_rows and both.model is not model and not both.half
    kv_only = build_engine("prism-graph-constrained-fp16-kvint4", model, catalog)
    assert isinstance(kv_only, SharedHistory)
    assert kv_only.model is model and kv_only.graphed is not None
    assert kv_only.constraint is not None and kv_only.kv is formats.int4_vectors
    for bad in ("hf-generate-fp16-wfp8", "prism-shared-fp32-wint2", "prism-shared-fp32-kvfp8-wfp8"):
        with pytest.raises(ValueError, match=r"unknown engine|cannot take"):
            build_engine(bad, model, catalog)
    ranked = both.retrieve(torch.tensor([[3, 7, 12, 15, 1]]), 4, 2).ranked
    assert len(ranked) == 1


def test_layers_that_do_not_split_into_groups_keep_full_precision() -> None:
    from prism.quant.simulate import simulate

    model = tiny_decoder()  # layers 32 and 64 wide: no int4 group of 128 fits
    q = simulate(model, "int4")
    for (name, p), (_, before) in zip(q.named_parameters(), model.named_parameters(), strict=True):
        assert torch.equal(p, before), name


def test_bf16_engine_runs_the_model_in_bfloat16_and_agrees_with_float32() -> None:
    import numpy as np

    from prism.bench.engines import SharedHistory, build_engine

    model = tiny_decoder()
    catalog = Catalog(np.array([[0, 1, 0], [0, 1, 1], [2, 3, 0], [3, 0, 0]]), VOCAB)
    ids = torch.tensor([[3, 7, 12, 15, 1], [0, 3, 8, 11, 1]])
    full = build_engine("prism-shared-fp32", model, catalog).retrieve(ids, 8, 4)
    bf16 = build_engine("prism-shared-bf16", model, catalog)
    assert isinstance(bf16, SharedHistory)
    assert bf16.model.model.embed_tokens.weight.dtype == torch.bfloat16
    assert model.model.embed_tokens.weight.dtype == torch.float32  # the original is untouched
    got = bf16.retrieve(ids, 8, 4)
    assert got.total == full.total and got.ranked[0][:1] == full.ranked[0][:1]
    with_kv = build_engine("prism-shared-bf16-kvfp8", model, catalog)
    assert isinstance(with_kv, SharedHistory) and with_kv.kv is formats.fp8_rows
    assert with_kv.retrieve(ids, 8, 4).total == full.total


def test_real_kernels_need_a_gpu_and_a_known_format() -> None:
    import numpy as np

    from prism.bench.engines import build_engine
    from prism.quant import kernels

    model = tiny_decoder()
    with pytest.raises(ValueError, match="unknown weight format"):
        kernels.quantize(model, "int2")
    with pytest.raises((RuntimeError, ImportError)):
        kernels.quantize(model, "fp8")  # a CPU model, or no torchao installed
    catalog = Catalog(np.array([[0, 1, 0]]), VOCAB)
    with pytest.raises((RuntimeError, ImportError)):
        build_engine("prism-graph-bf16-wint4", model, catalog)
