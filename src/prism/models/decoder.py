"""Decoder-only generator: Qwen3 blocks over semantic-ID tokens.

The sequence is the same tokens the TIGER encoder reads (the user token, the codes of up to 20
past items, then EOS), followed by the next item's codes and EOS. The loss covers only the
target tokens. Qwen3 is chosen so the checkpoint loads in the serving engines Phase 3 compares
(Hugging Face, SGLang, vLLM and NVIDIA's sid-gr-inference); see docs/design/phase3-serving.md.

The defaults give about 4.9M parameters, the size of the TIGER baseline, so the first
comparison is architecture against architecture, not size against size. Needs the ``embed``
extra (torch, transformers).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prism.models.vocab import EOS, PAD, SIDVocab

if TYPE_CHECKING:
    from transformers import PreTrainedModel


@dataclass(frozen=True)
class DecoderConfig:
    hidden_size: int = 192
    intermediate_size: int = 768
    num_layers: int = 8
    num_heads: int = 6
    num_kv_heads: int = 2
    head_dim: int = 32
    attention_dropout: float = 0.1
    # Dropout on the embeddings and on each attention and MLP block's output, in training only, as
    # T5's dropout_rate. Qwen3 itself has attention dropout only. Added with forward hooks, so the
    # saved checkpoint is a plain Qwen3.
    dropout: float = 0.0
    # 1 user token + 20 items x up to 5 codes + EOS, then 5 codes + EOS, with room to spare.
    max_positions: int = 256
    rope_theta: float = 10_000.0


def build_decoder(vocab: SIDVocab, config: DecoderConfig) -> PreTrainedModel:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    qwen = Qwen3Config(
        vocab_size=vocab.size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_layers,
        num_attention_heads=config.num_heads,
        num_key_value_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        attention_dropout=config.attention_dropout,
        max_position_embeddings=config.max_positions,
        rope_theta=config.rope_theta,
        tie_word_embeddings=True,
        pad_token_id=PAD,
        eos_token_id=EOS,
        bos_token_id=EOS,
    )
    model = Qwen3ForCausalLM(qwen)
    if config.dropout:
        _add_dropout(model, config.dropout)
    return model


def _add_dropout(model: PreTrainedModel, p: float) -> None:
    import torch

    def hook(
        module: torch.nn.Module, args: tuple[object, ...], output: torch.Tensor
    ) -> torch.Tensor:
        return torch.nn.functional.dropout(output, p, module.training)

    model.model.embed_tokens.register_forward_hook(hook)
    for layer in model.model.layers:
        layer.self_attn.o_proj.register_forward_hook(hook)
        layer.mlp.down_proj.register_forward_hook(hook)


def build(vocab: SIDVocab, model_cfg: dict[str, Any]) -> PreTrainedModel:
    """A generator from a config's ``model`` section: ``arch: qwen3`` for this decoder, T5
    (TIGER) otherwise. ``user_buckets`` belongs to the vocabulary and is ignored here."""
    from prism.models.tiger import TigerConfig, build_model

    cfg = {k: v for k, v in model_cfg.items() if k not in ("arch", "user_buckets")}
    if model_cfg.get("arch", "t5") == "qwen3":
        return build_decoder(vocab, DecoderConfig(**cfg))
    return build_model(vocab, TigerConfig(**cfg))


def is_decoder_only(model: PreTrainedModel) -> bool:
    return not getattr(model.config, "is_encoder_decoder", False)


def save(model: PreTrainedModel, path: Path) -> None:
    """``save_pretrained``, then :func:`add_rope_theta` for a decoder-only checkpoint."""
    model.save_pretrained(path)
    if is_decoder_only(model):
        add_rope_theta(path)


def add_rope_theta(path: Path) -> None:
    """Copy ``rope_theta`` to the top level of a checkpoint's config.json.

    transformers 5 writes it only under ``rope_parameters``. Loaders that read the older layout,
    such as NVIDIA's sid-gr-inference, then fall back to Qwen's 1e6 without a warning, and every
    position is encoded differently from training.
    """
    file = Path(path) / "config.json"
    config = json.loads(file.read_text())
    theta = config.get("rope_parameters", {}).get("rope_theta")
    if theta is not None and "rope_theta" not in config:
        config["rope_theta"] = theta
        file.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
