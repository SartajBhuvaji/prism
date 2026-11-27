# Generative Recommendation for Large-Scale Advertising (GR4AD)

- Link: https://arxiv.org/abs/2602.22732 (v3)
- BibTeX key: `xue2026gr4ad`
- Read on: 2026-11-27 (abstract, introduction, deployment (Section 4) and scaling laws (Section 5.2))
- Code or weights released: no

## Summary

Kuaishou's generative recommender for ads. Ads get UA-SID semantic IDs that encode business information. LazyAR relaxes layer-wise autoregressive dependencies for short, multi-candidate generation. Training adds value-aware supervised learning and a list-wise RL method (RSPO). Serving uses dynamic beam width and traffic-aware beam search.

## Key numbers

- Up to 4.2% ad revenue over the existing DLRM-based stack in online A/B tests (abstract).
- Deployed model has 0.16B parameters, serves over 400 million users, under 100 ms latency and 500+ QPS per L20 (Section 4).
- At 0.16B, revenue lift rises from +2.33% at beam width 128 to +4.21% at beam width 1024 (Section 5.2, Figure 5). The same figure shows inference QPS at 200%, 100%, 55% and 30% for beam widths 128, 256, 512 and 1024, relative to 256.
- Model scaling: +2.13%, +2.68%, +4.01%, +4.43% revenue at 0.03B, 0.08B, 0.16B, 0.32B (Figure 5).

## What it means for Prism

Background evidence that beam width buys revenue and costs throughput, which is the trade-off Prism measures. LazyAR and dynamic beam width are techniques for the Phase 3 benchmark.

## Open questions

Exact LazyAR layer split and how QPS was measured (hardware batch settings) need the method section.
