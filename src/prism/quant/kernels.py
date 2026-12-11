"""A copy of a model whose linear layers run torchao's low-precision kernels, for timing.

The same layers as ``prism.quant.simulate`` (the transformer blocks' linear layers), in the same
formats, but stored in the format and multiplied by its kernel: ``fp8`` with torchao's float8
row-wise kernels (Hopper or newer), ``int4`` with its tinygemm weight-only kernel (Ampere or
newer, bfloat16 activations), ``nvfp4`` with its NVFP4 kernels (Blackwell). The model runs in
bfloat16. Needs torchao 0.18 and a CUDA GPU; see docs/design/quantization.md.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from prism.quant.simulate import GROUPS, quantized_linears

if TYPE_CHECKING:
    from transformers import PreTrainedModel

# Lowest compute capability each format's kernel runs on.
MIN_CAPABILITY = {"fp8": (8, 9), "int4": (8, 0), "nvfp4": (10, 0)}


def bf16_copy(model: PreTrainedModel) -> PreTrainedModel:
    """A copy of ``model`` in bfloat16, the dtype the quantized kernels take."""
    import torch

    copied: PreTrainedModel = copy.deepcopy(model).to(torch.bfloat16)
    return copied


def _config(weights: str) -> Any:  # noqa: ANN401 (a torchao config)
    if weights == "fp8":
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow

        return Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
    if weights == "int4":
        from torchao.quantization import Int4WeightOnlyConfig

        return Int4WeightOnlyConfig(group_size=128, int4_packing_format="tile_packed_to_4d")
    if weights == "nvfp4":
        from torchao.prototype.mx_formats.inference_workflow import (
            NVFP4DynamicActivationNVFP4WeightConfig,
        )

        return NVFP4DynamicActivationNVFP4WeightConfig()
    raise ValueError(f"unknown weight format {weights}; known: {', '.join(MIN_CAPABILITY)}")


def quantize(model: PreTrainedModel, weights: str) -> PreTrainedModel:
    """A bfloat16 copy of ``model`` with its blocks' linear layers quantized by torchao."""
    import torch

    config = _config(weights)  # checks the name before anything heavy
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError(f"{weights} kernels need a CUDA GPU; the model is on {device}")
    capability = torch.cuda.get_device_capability(device)
    if capability < MIN_CAPABILITY[weights]:
        raise RuntimeError(
            f"{weights} kernels need compute capability {MIN_CAPABILITY[weights]} or newer; "
            f"this GPU has {capability}"
        )
    from torchao.quantization import quantize_

    copied = bf16_copy(model)
    chosen = {
        id(linear)
        for _, linear in quantized_linears(copied)
        if linear.in_features % GROUPS[weights] == 0
    }
    quantize_(copied, config, filter_fn=lambda module, _name: id(module) in chosen)
    return copied
