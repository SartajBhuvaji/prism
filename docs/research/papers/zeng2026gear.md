# Generative End-to-end Ad Retrieval at Douyin (GEAR)

- Link: https://arxiv.org/abs/2609.39327
- BibTeX key: `zeng2026gear`
- Read on: 2026-11-27 (abstract and tokenizer results (Table 2))
- Code or weights released: no

## Summary

ByteDance's end-to-end generative ad retrieval at Douyin. Names two coupled tokenizer problems: representation collapse under distribution shift and item collisions in a large candidate pool. Proposes BasisVQ/BasisRQ codebooks and trains tokenizer, generator and reranker jointly. Item embeddings come from a two-tower model's item tower.

## Key numbers

- Table 2: collision rate 84.2% for vanilla RQ (2048, 512, 128) and 52.3% for prefix-aware BasisRQ (2048, 512, 128); codebook utilisation 4.22% and 8.83%.

## What it means for Prism

Background evidence that collisions are a production problem at ad scale, the same problem Prism's tokenizer hits.

## Open questions

Collision rate definition may differ from ours; check before comparing numbers.
