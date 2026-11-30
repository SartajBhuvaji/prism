# GenRec (phonism/genrec)

- Link: https://github.com/phonism/genrec
- Checked on: 2026-11-27
- Last push: 2026-11-26. About 145 stars, one contributor.
- Licence: MIT. Bundles one third-party file under MIT (`licenses/RankElastor-MIT.txt`).

## What it provides

A model zoo for generative recommendation: SASRec, HSTU, TIGER, LC-Rec, COBRA, RPG, NoteLLM and
OneRec (SFT and GRPO). It benchmarks them on Amazon 2014 Beauty, Sports, Toys and Home, with three
seeds per cell, leave-one-out and global-temporal protocols, and a per-seed CSV with source
artifact paths and checksums (`BENCHMARKS.md`, `results/`). Metrics are item-level, with
training-only SID resolution and item deduplication.

## What it means for Prism

- A second reproduction target for the Phase 2 TIGER baseline, with seeds and provenance, under
  a permissive licence.
- Its TIGER rows sit below the TIGER paper's own numbers, and `BENCHMARKS.md` keeps a separate
  paper-alignment audit. Read that before choosing which numbers to match.

## Numbers used in the paper

Read 2026-11-29 from `BENCHMARKS.md` at commit `616ea3e` (BibTeX key `genrec2026`).

- TIGER, "matrix recipe", leave-one-out, 3 seeds (R@5 / R@10 / N@10): Beauty 0.0361 / 0.0568 /
  0.0301, Sports 0.0207 / 0.0342 / 0.0174, Toys 0.0288 / 0.0477 / 0.0242. No NDCG@5 reported.
- TIGER, "paper-aligned" recipe, Beauty only, 3 seeds: 0.0413 / 0.0655 / 0.0354. Kept apart from
  the main matrix. Per `config/tiger/amazon/tiger_paper_aligned.gin`, it differs from the matrix
  recipe in adding a uniqueness code (4 positions; both recipes use RQ-VAE IDs), TIGER's item text format,
  2,000 hashed user tokens, Adafactor at learning rate 0.01 with inverse square root decay after
  10,000 warm-up steps, 200,000 steps, and history length 20. Both recipes embed items with
  Sentence-T5-XL.

## Open questions

- Single maintainer, so treat it as a reference rather than a dependency.
