# RQ-VAE Recommender (EdoardoBotta/RQ-VAE-Recommender)

- Link: https://github.com/EdoardoBotta/RQ-VAE-Recommender
- Checked on: 2026-11-27
- Last push: 2026-08-31. About 860 stars. Has CI, tests that run on CPU, a changelog, a Zenodo
  DOI and a software paper (`paper.md`).
- Licence: MIT (Copyright 2025 Edoardo Botta).

## What it provides

- RQ-VAE with k-means codebook initialisation, Euclidean or cosine assignment, and Gumbel-softmax,
  straight-through or rotation-trick gradients.
- Collision disambiguation and corpus-prefix-constrained generation.
- A T5 encoder-decoder retrieval model (TIGER) with hit rate and NDCG.
- Automatic download and preprocessing for Amazon Beauty, Sports and Toys (tokenizer and
  retrieval) and MovieLens 1M/32M (tokenizer only).
- gin-config training scripts and an Amazon Beauty RQ-VAE checkpoint on Hugging Face
  (`edobotta/rqvae-amazon-beauty`).

## What it means for Prism

The closest permissive replacement for GRID's RQ-VAE and TIGER path. MIT lets us port code into
Prism with its copyright notice kept.

## Open questions

- How close its TIGER numbers come to the paper. The README points to `docs/reproducibility.md`
  rather than a results table.
