# Generative Recommendation with Semantic IDs: A Practitioner's Handbook (GRID)

- Link: https://arxiv.org/abs/2507.22224
- BibTeX key: `ju2025grid`
- Read on: 2026-11-27 (abstract, framework description, tokenizer results in Tables 1 and 3)
- Code or weights released: yes, snap-research/GRID, under a non-commercial research licence (see
  `../docs/grid.md`)

## Summary

An open framework for generative recommendation with semantic IDs, used to ablate each component
on the Amazon Beauty, Sports and Toys benchmarks. Tokenizers: residual mini-batch k-means
(RK-Means), residual vector quantization (R-VQ) and RQ-VAE.

## Key numbers

- Table 1 (Recall@5 / Recall@10 / NDCG@5 / NDCG@10): RK-Means 0.0422 / 0.0639 / 0.0277 / 0.0347 on
  Beauty, 0.0376 / 0.0577 / 0.0243 / 0.0308 on Toys, 0.0236 / 0.0353 / 0.0153 / 0.0191 on Sports;
  RQ-VAE 0.0404 / 0.0593 / 0.0268 / 0.0329, 0.0342 / 0.0514 / 0.0224 / 0.0280, 0.0205 / 0.0312 /
  0.0132 / 0.0166.
- Table 3: among the (levels, codes per level) settings tried for RK-Means, (3, 256) gives the
  best recommendation performance; more levels perform worse.

## What it means for Prism

Supports residual k-means with 3 levels of 256 as the default tokenizer. GRID's numbers are a
reproduction target for the Phase 2 baseline next to TIGER's.

## Open questions

- Its splits come from the P5 preprocessed data; check they match ours before comparing numbers.
