# Qwen3 Technical Report

- Link: https://arxiv.org/abs/2505.09388
- BibTeX key: `yang2025qwen3`
- Read on: 2026-12-02 (abstract, Sections 1-3 and Table 1)
- Code or weights released: yes, Apache 2.0 (https://github.com/QwenLM/Qwen3)

## Summary

The Qwen3 family of language models: dense models from 0.6B to 32B parameters and
mixture-of-experts models up to 235B, with a "thinking" and a "non-thinking" mode in one model.
The dense architecture (Section 2) is a pre-norm transformer with grouped query attention,
QK-Norm, rotary position embeddings, SwiGLU and RMSNorm, without the QKV bias Qwen2 used.

## Key numbers

- Dense models, Table 1: Qwen3-0.6B has 28 layers, 16 query and 8 key-value heads, tied
  embeddings; the larger dense models keep 8 key-value heads.
- QK-Norm is added "to ensure stable training" (Section 2).
- RoPE base frequency raised from 10,000 to 1,000,000 in the long-context stage (Section 3.2).
- Dropout is not mentioned in the sections read.

## What it means for Prism

The Phase 3 decoder-only generator is built from Qwen3 blocks (`prism.models.decoder`), at a
much smaller size: 8 layers of width 192, 6 query and 2 key-value heads of width 32. The Hugging
Face Qwen3 implementation applies dropout only to attention weights; Prism adds dropout on
embeddings and block outputs in training only, so checkpoints stay standard Qwen3 models that
vLLM, SGLang and sid-gr-inference load.

## Open questions

None for Prism's use; the training recipe (Sections 3-4) does not apply to a 5M-parameter model
trained on semantic IDs.
