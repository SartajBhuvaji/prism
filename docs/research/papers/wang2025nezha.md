# NEZHA: A Zero-sacrifice and Hyperspeed Decoding Architecture for Generative Recommendations

- Link: https://arxiv.org/abs/2511.18793
- BibTeX key: `wang2025nezha`
- Read on: 2026-11-27 (abstract, introduction and deployment description)
- Code or weights released: yes: https://github.com/Applied-Machine-Learning-Lab/WWW2026_NEZHA

## Summary

Speculative decoding for generative recommendation without a separate draft model. Drafts are checked by a model-free verifier, a hash set of valid semantic IDs, which also removes invalid IDs.

## Key numbers

- Taobao search advertising requires responses under 30 ms; their earlier generative system took over 1,000 ms (introduction).
- 2.6x algorithm-level speedup; with system savings, total latency goes below 30 ms (deployment section).
- Deployed on Taobao since October 2025 with a 1.2% business improvement (abstract).

## What it means for Prism

Background for latency budgets. Its hash-set verification is one of the Phase 4 speculative methods, and its code is a reference.

## Open questions

Which public datasets and speedups are reported offline; read before Phase 4.
