"""TIGER-style generator: a small T5 encoder-decoder over semantic-ID tokens.

Defaults follow TIGER (Rajput et al., 2023, Section 4): 4 encoder and 4 decoder layers, 6 heads of
dimension 64, model dimension 128, MLP dimension 1024, ReLU, dropout 0.1. Needs the ``embed``
extra (torch, transformers).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from prism.models.vocab import EOS, PAD, SIDVocab

if TYPE_CHECKING:
    from transformers import PreTrainedModel


@dataclass(frozen=True)
class TigerConfig:
    d_model: int = 128
    d_kv: int = 64
    num_heads: int = 6
    d_ff: int = 1024
    num_layers: int = 4
    num_decoder_layers: int = 4
    dropout: float = 0.1


def build_model(vocab: SIDVocab, config: TigerConfig) -> PreTrainedModel:
    from transformers import T5Config, T5ForConditionalGeneration

    t5 = T5Config(
        vocab_size=vocab.size,
        d_model=config.d_model,
        d_kv=config.d_kv,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
        num_layers=config.num_layers,
        num_decoder_layers=config.num_decoder_layers,
        dropout_rate=config.dropout,
        feed_forward_proj="relu",
        pad_token_id=PAD,
        eos_token_id=EOS,
    )
    # Not a constructor argument in transformers 5, but T5 reads it to shift the labels right.
    t5.decoder_start_token_id = PAD
    return T5ForConditionalGeneration(t5)


def count_parameters(model: PreTrainedModel) -> int:
    return int(sum(p.numel() for p in model.parameters()))
