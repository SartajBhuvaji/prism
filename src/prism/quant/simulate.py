"""A copy of a model whose linear layers compute in a lower-precision format, simulated.

The copy's weights are rounded to the format once; for formats that also quantize activations
(``fp8``, ``nvfp4``) each layer's input is rounded on the way in. Only the transformer blocks'
linear layers change. The embeddings and the output layer, tied in Prism's decoders, keep full
precision, as vLLM and torchao do by default. A layer whose input width does not split into the
format's groups (128 for ``int4``, 16 for ``nvfp4``) also keeps full precision, as torchao skips
it; every layer of Prism's decoders splits.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from prism.quant.formats import INT4_GROUP, NVFP4_BLOCK, WEIGHT_FORMATS

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


def quantized_linears(model: PreTrainedModel) -> list[tuple[str, torch.nn.Linear]]:
    """The linear layers inside the transformer blocks, by name."""
    import torch

    layers = model.model.layers
    return [
        (f"model.layers.{name}", module)
        for name, module in layers.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]


GROUPS = {"fp8": 1, "int4": INT4_GROUP, "nvfp4": NVFP4_BLOCK}


def simulate(model: PreTrainedModel, weights: str) -> PreTrainedModel:
    """A copy of ``model`` with its blocks' linear layers in ``weights`` (``fp8``, ``int4`` or
    ``nvfp4``). The original is not changed."""
    import torch

    if weights not in WEIGHT_FORMATS:
        raise ValueError(f"unknown weight format {weights}; known: {', '.join(WEIGHT_FORMATS)}")
    round_weight, round_input = WEIGHT_FORMATS[weights]
    copied: PreTrainedModel = copy.deepcopy(model)
    with torch.no_grad():
        for _, linear in quantized_linears(copied):
            if linear.in_features % GROUPS[weights]:
                continue
            linear.weight.copy_(round_weight(linear.weight))
            if round_input is not None:
                linear.register_forward_pre_hook(_round_inputs(round_input))
    return copied


def _round_inputs(round_input: Any) -> Any:  # noqa: ANN401 (a forward pre-hook)
    def hook(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return (round_input(args[0]), *args[1:])

    return hook
