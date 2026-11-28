# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.1] - 2026-11-28

### Added

- Paper background: how an ad is chosen (eligibility, retrieval, ranking, auction), retrieval and
  ranking models, generative retrieval with semantic IDs in production ad systems, serving cost,
  and where this work fits, with a pipeline figure.
- Reading notes for the 14 sources the background cites.

## [0.5.0] - 2026-11-28

### Added

- Amazon Reviews 2023 item metadata as tokenizer content (`prism.data.amazon2023`,
  `tools/build_amazon2023_content.py`): eight product categories, up to 250k items each, 1.66M
  items in total, embedded into float16 shards on disk.
- Tokenizers fit from embedding shards (`SemanticIDTokenizer.fit_chunks`), with an optional
  seeded subsample for the codebooks, so training content need not fit in memory.

## [0.4.0] - 2026-11-28

### Added

- Universal tokenizer, first version: item text (title, brand, category path, description)
  encoded with `BAAI/bge-base-en-v1.5` at a pinned revision, centred and projected onto 64
  principal components, then residual k-means codebooks and a last code that makes every
  semantic ID unique.
- `prism tokenize catalog.csv --tokenizer DIR`, which writes a semantic ID for every row.
- `tools/train_tokenizer.py`, which trains a tokenizer on chosen Amazon categories and reports
  codebook usage, dead codes, collisions and residual error for every category.
- `tools/sweep_tokenizer_projection.py`: collisions with raw, PCA and whitened embeddings. On the
  raw embeddings about half the Amazon items share a full semantic ID; PCA to 64 dimensions
  brings that to 14-22%.
- `embed` extra (torch, transformers) for the content encoder; numpy is now a dependency.

## [0.3.0] - 2026-11-27

### Added

- `prism.data.amazon`: loader for the Amazon 2014 Beauty, Sports and Toys data (SNAP 5-core
  reviews and metadata, pinned by SHA-256), time-ordered sequences and leave-one-out splits.
- `tools/prepare_amazon.py`, which builds the processed files and checks them against TIGER's
  dataset statistics. Users, items and median sequence length match exactly for all three.

## [0.2.1] - 2026-11-27

## [0.2.0] - 2026-11-27

### Added

- Package layout: `data`, `tokenizer`, `models`, `train`, `decode`, `quant`, `serve` and
  `bench` subpackages, plus `configs/`, `results/` and `model_cards/`.
- `prism` command-line entry point with placeholder `tokenize`, `finetune`, `serve` and
  `bench` commands.
- Paper split into one file per section under `docs/latex/sections/`, with its own Makefile
  and a `tables/` folder; `references.bib` seeded with the project's starting sources.
- Research reading list in `docs/research/README.md`, with notes templates for papers, blogs
  and datasets.

## [0.1.0] - 2026-11-27

### Added

- Project scaffold: package skeleton, tox, pre-commit, CI, release workflow,
  notebooks folder, paper template.
