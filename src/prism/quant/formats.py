"""Number formats for weights, activations and the KV cache, simulated exactly in PyTorch.

Each function rounds a tensor to a lower-precision format and returns it in the input's dtype
(quantize, then dequantize). The rounding is the same as the GPU kernels': only the matrix
products differ, which the kernels run on the stored low-precision values and accumulate at
higher precision. So recall measured with these functions on any device, a CPU included, is the
recall the format gives; latency and memory need the real kernels (``prism.quant.kernels``).

The definitions follow torchao 0.18, which the GPU path uses:

- ``fp8``: float8 e4m3 with one scale per row (per output channel for a weight, per token for
  an activation), ``amax / 448``. ``Float8DynamicActivationFloat8WeightConfig(PerRow())``.
- ``int4``: weight-only, asymmetric min-max in groups of 128 along each row: 16 levels from the
  group's minimum to its maximum. ``Int4WeightOnlyConfig(group_size=128)``.
- ``nvfp4``: float4 e2m1 (values 0, 0.5, 1, 1.5, 2, 3, 4, 6) in blocks of 16 along each row,
  each block with a float8 e4m3 scale, under one float32 scale per tensor.
  ``NVFP4DynamicActivationNVFP4WeightConfig``.

For the KV cache, every key and value vector (one token, one head) gets its own scale: ``fp8``
as above and ``int4`` asymmetric over the head dimension.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

FP8_MAX = 448.0  # largest float8 e4m3fn value
FP4_MAX = 6.0  # largest float4 e2m1 value
INT4_GROUP = 128
NVFP4_BLOCK = 16
_TINY = 1e-12


def fp8_rows(x: torch.Tensor) -> torch.Tensor:
    """float8 e4m3 with one scale per row (the last dimension)."""
    import torch

    v = x.float()
    scale = v.abs().amax(-1, keepdim=True).clamp(min=_TINY) / FP8_MAX
    q = (v / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return (q.float() * scale).to(x.dtype)


def int4_groups(x: torch.Tensor, group: int = INT4_GROUP) -> torch.Tensor:
    """Asymmetric 4-bit integers in groups of ``group`` along the last dimension."""
    if x.shape[-1] % group:
        raise ValueError(f"last dimension {x.shape[-1]} is not a multiple of {group}")
    v = x.float().reshape(*x.shape[:-1], -1, group)
    low = v.amin(-1, keepdim=True)
    scale = (v.amax(-1, keepdim=True) - low).clamp(min=_TINY) / 15
    q = ((v - low) / scale).round().clamp(0, 15)
    return (q * scale + low).reshape(x.shape).to(x.dtype)


def _round_e2m1(v: torch.Tensor) -> torch.Tensor:
    """Round to the nearest float4 e2m1 value, ties to the even code, saturating at 6."""
    import torch

    a = v.abs().clamp(max=FP4_MAX)
    # Steps of 0.5 below 2, of 1 from 2 to 4, of 2 from 4 to 6. round() is half-to-even, which on
    # these grids is the same as ties to the even code.
    out = torch.where(
        a < 2, (a * 2).round() / 2, torch.where(a < 4, a.round(), (a / 2).round() * 2)
    )
    return out.copysign(v)


def nvfp4_blocks(x: torch.Tensor, block: int = NVFP4_BLOCK) -> torch.Tensor:
    """float4 e2m1 in blocks of ``block`` along the last dimension, each block with a float8 e4m3
    scale, under one float32 scale for the whole tensor."""
    import torch

    if x.shape[-1] % block:
        raise ValueError(f"last dimension {x.shape[-1]} is not a multiple of {block}")
    v = x.float().reshape(*x.shape[:-1], -1, block)
    # The tensor scale maps the largest block scale onto float8's largest value.
    tensor_scale = v.abs().amax().clamp(min=_TINY) / (FP4_MAX * FP8_MAX)
    block_scale = v.abs().amax(-1, keepdim=True) / FP4_MAX / tensor_scale
    block_scale = block_scale.clamp(max=FP8_MAX).to(torch.float8_e4m3fn).float()
    scale = (block_scale * tensor_scale).clamp(min=_TINY)
    q = _round_e2m1(v / scale)
    return (q * scale).reshape(x.shape).to(x.dtype)


def int4_vectors(x: torch.Tensor) -> torch.Tensor:
    """Asymmetric 4-bit integers with one scale and minimum per vector (the last dimension)."""
    return int4_groups(x, x.shape[-1])


# What each name does to a linear layer: (weight rounding, activation rounding or None).
WEIGHT_FORMATS = {
    "fp8": (fp8_rows, fp8_rows),
    "int4": (int4_groups, None),
    "nvfp4": (nvfp4_blocks, nvfp4_blocks),
}
KV_FORMATS = {"fp8": fp8_rows, "int4": int4_vectors}
