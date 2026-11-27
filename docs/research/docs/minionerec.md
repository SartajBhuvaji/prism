# MiniOneRec (AkaliKong/MiniOneRec)

- Link: https://github.com/AkaliKong/MiniOneRec
- Checked on: 2026-11-27
- Last push: 2026-11-06. About 2,000 stars.
- Licence: Apache-2.0.

## What it provides

- SID construction from item title and description embeddings: RQ-VAE, RQ-Kmeans, constrained
  RQ-Kmeans and RQ-Kmeans+ (described as the first open reproduction of GPR's method).
- A decoder-only LLM recommender (Qwen-based) trained with SFT, then GRPO-based RL.
- `LogitProcessor.py`: constrained decoding as a logits processor.
- GPR-inspired value-aware fine-tuning (`sft_gpr.py`) and HEPO RL (`rl_gpr.py`).
- Preprocessing for Amazon 2018 and Amazon 2023 data. Released checkpoints.

## What it means for Prism

- Phase 1: a permissive implementation of residual k-means and RQ-Kmeans+ to port or compare
  against.
- Phase 3: a reference for the decoder-only generator and the constrained beam search logits
  processor.
- After Prism: its value-aware SFT and HEPO code is the closest open starting point for
  OpenAdsOneRec.

## Open questions

- It evaluates on Amazon 2018/2023 categories, not the 2014 Beauty, Sports and Toys splits.
