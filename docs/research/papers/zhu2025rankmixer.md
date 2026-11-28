# RankMixer: Scaling Up Ranking Models in Industrial Recommenders

- Link: https://arxiv.org/abs/2507.15551
- BibTeX key: `zhu2025rankmixer`
- Read on: 2026-11-27 (abstract and introduction)
- Code or weights released: no

## Summary

ByteDance's ranking model. Replaces hand-designed feature-crossing modules with a transformer-like token-mixing architecture designed for GPU efficiency.

## Key numbers

- Model FLOPs utilisation raised from 4.5% to 45%; online ranking model parameters scaled by two orders of magnitude at roughly the same inference latency (abstract).
- A 1B dense-parameter RankMixer serves full traffic at Douyin (abstract).

## What it means for Prism

Background for the ranking stage and for serving cost as the limit in ranking too. Not something Prism measures.

## Open questions

None for now.
