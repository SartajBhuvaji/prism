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

from dataclasses import dataclass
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
    return Qwen3ForCausalLM(qwen)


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
