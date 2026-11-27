# GPR: Towards a Generative Pre-trained One-Model Paradigm for Large-Scale Advertising Recommendation

- Link: https://arxiv.org/abs/2511.10138
- BibTeX key: `zhang2025gpr`
- Read on: 2026-11-27 (abstract and introduction)
- Code or weights released: no

## Summary

Tencent's one-model generative recommender for ads. Ads and organic content share one semantic-ID space (RQ-Kmeans+ tokenization), and the model replaces the retrieval, pre-ranking and ranking cascade.

## Key numbers

- Fully deployed in the Tencent Weixin Channels advertising system, with gains in GMV and CTCVR over a mature cascading system (abstract).
- Describes traditional ad recommenders as a multi-stage cascade of retrieval, pre-ranking and ranking, whose stages optimise inconsistent objectives (introduction).

## What it means for Prism

Background for the cascade and for one-model generative ads systems. Its value-aware fine-tuning is relevant to OpenAdsOneRec.

## Open questions

No absolute numbers in the abstract; check the experiments section before citing any.
