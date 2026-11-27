# Recommender Systems with Generative Retrieval (TIGER)

- Link: https://arxiv.org/abs/2305.05065 (v3)
- BibTeX key: `rajput2023tiger`
- Read on: 2026-11-27 (data, setup and results sections; method skimmed)
- Code or weights released: no

## Summary

Items get a Semantic ID: a content embedding is quantized by an RQ-VAE into a tuple of codewords.
A Transformer encoder-decoder reads a user's history as Semantic ID tokens and generates the
Semantic ID of the next item. Beam search returns the top candidates.

## Key numbers

Dataset statistics (Appendix C, Table 6):

| Dataset | Users | Items | Mean sequence length | Median |
| --- | --- | --- | --- | --- |
| Beauty | 22,363 | 12,101 | 8.87 | 6 |
| Sports and Outdoors | 35,598 | 18,357 | 8.32 | 6 |
| Toys and Games | 19,412 | 11,924 | 8.63 | 6 |

TIGER results (Table 1):

| Dataset | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| --- | --- | --- | --- | --- |
| Sports and Outdoors | 0.0264 | 0.0181 | 0.0400 | 0.0225 |
| Beauty | 0.0454 | 0.0321 | 0.0648 | 0.0384 |
| Toys and Games | 0.0521 | 0.0371 | 0.0712 | 0.0432 |

Invalid IDs in top-10 predictions: about 0.1% to 1.6% across the three datasets (Section 4.3,
Figure 6).

## Setup to copy

- Data (Appendix C): Amazon Product Reviews, May 1996 to July 2014. Item sequences from review
  history sorted by timestamp; users with fewer than 5 reviews removed. Leave-one-out: last item
  for test, second to last for validation, rest for training. History capped at 20 items in
  training.
- Content embedding: Sentence-T5, 768-dim, from a sentence built from title, price, brand and
  category.
- RQ-VAE: encoder layers 512, 256, 128 with ReLU, latent dimension 32; 3 levels of residual
  quantization, codebook size 256, codeword dimension 32; beta 0.25; trained 20k epochs for at
  least 80% codebook usage; Adagrad, learning rate 0.4, batch size 1024.
- Collisions: a 4th code makes each Semantic ID unique, added for every item (0 when there is no
  collision).
- Transformer: user ID token first, then the history's Semantic ID tokens. 4 encoder and 4
  decoder layers, 6 heads of dimension 64, ReLU, MLP 1024, input dimension 128, dropout 0.1,
  about 13M parameters. 200k steps for Beauty and Sports, 100k for Toys; batch size 256; learning
  rate 0.01 for 10k steps, then inverse square root decay.
- Metrics: Recall@K and NDCG@K at K = 5 and 10.

## What it means for Prism

- The Phase 2 baseline and its reproduction target. The dataset statistics check the Phase 1
  loaders.
- Invalid IDs are filtered after beam search here; Prism's constrained beam search removes them
  during decoding.

## Open questions

- The tie-break for reviews with the same timestamp is not stated. The 2014 files have day-level
  timestamps, so the order of same-day items affects the splits.
