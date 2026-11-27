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

## Open questions

- Single maintainer, so treat it as a reference rather than a dependency.
