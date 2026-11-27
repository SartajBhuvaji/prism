# GRACE: Generative Recommender Acceleration Engine for Real-Time Ads Retrieval

- Link: https://arxiv.org/abs/2608.00938
- BibTeX key: `fang2026grace`
- Read on: 2026-11-27 (abstract, introduction and kernel results (Section 6))
- Code or weights released: no

## Summary

Meta's serving system for generative ads retrieval. It handles eligibility (each generated ad must satisfy the advertiser's targeting rules for the request) with trie-based matching during decoding, and compute with attention kernels, KV cache and beam search designed for wide-beam, short-sequence decoding.

## Key numbers

- Must generate thousands of ads per request with wide-beam decoding (abstract).
- P99 under 100 ms end to end; about 30 ms goes to batching 16 users, leaving about 70 ms for inference stages (Section 6.3).
- Index of 30M semantic IDs (Table in Section 6).
- On GH200, against the faster of FlashAttention-2 and FlashAttention-3, cross-attention latency improves 68.0x and self-attention 23.4-25.8x across decode steps; decoder latency improves 11.1x (abstract).
- Lists quantization, pruning and sparsity as future work (conclusion).

## What it means for Prism

Background for eligibility and for why LLM attention kernels fit this workload poorly. Its eligibility matching relates to Prism's constrained beam search.

## Open questions

How targeting rules are encoded in the trie; read Section 3 before Phase 3.
