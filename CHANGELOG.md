# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.16.2] - 2026-11-30

### Added

- README: what is done so far, and the baseline benchmark as a table and a figure of recall over
  every returned candidate against throughput (`tools/make_figures.py`, light and dark PNGs in
  `results/bench/`, and `docs/latex/figures/recall_throughput.pdf` for the paper).

## [0.16.1] - 2026-11-30

### Added

- Paper: the benchmark design (engines, recall at 5, 10 and 100 and over the whole candidate
  set, top-K overlap with exact retrieval and with float32 beam search), the synthetic bids and
  revenue-weighted recall, how speed is measured, and the benchmark machine. Settings come from
  `configs/bench/baseline.yaml` and the machine from `results/bench/baseline.json` through
  `tools/make_tables.py`, and the bid figures (the top tenth of items carry 38% of the bid) from
  the bid generator. Limitations now cover public review data and synthetic bids.
- The compute table adds the baseline benchmark's H100 time (`results/compute/gpu_hours.json`).

## [0.16.0] - 2026-11-30

### Added

- `prism bench` saves the results file after each model, marked `"complete": false` until the
  last one, and `--resume` keeps the models already in it, so an interrupted run loses one model
  at most.
- Run environments record the CPU model, CPU count and GPU driver: small-batch latency depends
  on the host as much as on the GPU.
- `prism bench` scores recall, revenue-weighted recall and overlap over every candidate the
  beam returns (`all` in `ks`, K = beam width), and the baseline config adds K = 100. At top 10
  the first H100 run gave identical recall from 128 to 1024 beams.
- `docs/experiments/baseline-benchmark.md`: how to run the baseline benchmark on another machine,
  from inputs kept in the private artifacts repo, and the checks its results must pass.
- Baseline benchmark results on an H100 (`results/bench/baseline.json`): Hugging Face `generate`
  for the three per-dataset TIGER checkpoints at 128-1024 beams. Recall@10 is the same at every
  width; recall over all returned candidates rises from 0.16-0.22 at 128 beams to 0.43-0.48 at
  1024, while throughput at the largest batch falls from about 700 to 70 requests per second.

## [0.15.0] - 2026-11-30

### Added

- `prism bench --config configs/bench/baseline.yaml`: the benchmark harness. For each model,
  engine and beam width it reports Recall and NDCG, validity, revenue-weighted recall with
  synthetic log-normal bids, top-10 overlap with full-precision beam search and with exact
  retrieval (every item scored), P50/P99 latency, requests per second and peak GPU memory.
  Engines share one interface (`prism.bench.engines`); the first is Hugging Face `generate` in
  float16 and float32. `configs/bench/smoke.yaml` runs the whole path in a few minutes.
- Training saves the semantic IDs it used in the checkpoint (`semantic_ids.npy`), and the
  harness prefers them, since IDs rebuilt on another GPU can move a few items.

### Changed

- The run environment helper moved to `prism.env`; `generate` takes `half` to choose float16
  autocast or float32.

## [0.14.0] - 2026-11-30

### Added

- Paper, Phase 2 so far: the generator's configuration and training, the validation-test gap from
  same-day ties, the reproduction table against TIGER, GRID and GenRec, the tokenizer-source
  table (per-dataset IDs, tokenizer v0.1, broad, v0.2), validation curves with v0.2, the compute
  table, and limitations.
- `tools/code_purity.py`: how far tokenizer v0.2's leading codes follow product groups over all
  27.4M items (79% at the first code against 29% by chance), written to
  `results/tokenizer/a23-products-L4-codes.json`, and a sunburst figure of the first two levels.
- `results/compute/gpu_hours.json`: machine time by GPU model, behind the paper's compute table.

## [0.13.0] - 2026-11-29

### Added

- Tokenizer v0.2 on Hugging Face: `a23-products-L4`, fit on all 26 Amazon 2023 product
  categories. The card adds a column for the previous version (`--compare A:B:PREVIOUS`,
  `--previous-version`), the overlap with the benchmarks (`--overlap`), and says when the
  benchmarks' categories were in the training data.

## [0.12.0] - 2026-11-29

### Added

- Full Amazon 2023 content: `tools/build_amazon2023_content.py --products --cap 0` covers all 26
  product categories (about 27M items) in separate read and encode stages, holding one shard in
  memory, and writes to `data/processed/amazon2023-full/` so the capped sample is kept. New
  tokenizer sources `amazon2023-full/products` and `amazon2023-full/broad` (every product
  category except those covering the benchmarks), and a `domain_in_training` field in tokenizer
  reports.
- `tools/check_asin_overlap.py` counts benchmark items that appear in the 2023 content;
  `tools/compare_runs.py` prints tokenizer and retrieval results side by side.
- Configs and an experiment note (`docs/experiments/all-amazon-tokenizer.md`) for fitting the
  tokenizer on all of Amazon.
- Results of fitting the tokenizer on all of Amazon (27.4M items, 26 product categories): test
  Recall@10 rises 20-24% over tokenizer v0.1 on Beauty, Sports and Toys, leaving a gap of 5-17%
  to per-dataset IDs. Fitting on every category except the benchmarks' own helps Sports only.

### Changed

- `collision_stats` counts with `np.unique`, so it handles tens of millions of items.
- `git_dirty` in run reports ignores untracked files.

## [0.11.0] - 2026-11-29

### Added

- A 2x2 test of the universal tokenizer's retrieval gap on Beauty and Toys (tokenizer source x
  depth): universal 3-level (`tiger-*-universal-L3`) and per-dataset 4-level (`tiger-*-L4`) runs.
  The source accounts for most of the gap (universal IDs 16-25% lower test Recall@10 at either
  depth); a fourth level costs 0-8%.

## [0.10.0] - 2026-11-28

### Added

- Tokenizers also save `tokenizer.safetensors` (projection and codebooks); loading prefers it and
  falls back to the older `projection.npz` and `codebooks.npy`. `safetensors` is now a dependency.
- Tokenizer model card v0.1: a quick start that needs only standard libraries, retrieval results
  against per-catalog IDs (`tools/hf_upload.py --compare`), Hub metadata, links to the methods it
  builds on, a citation, and a version list (`model_cards/tokenizer_versions.md`). `--tag` creates
  a version tag and refuses to move an existing one.

## [0.9.0] - 2026-11-28

### Added

- Training records a `train_curve` in each results file: mean loss, learning rate and speed over
  every 200-step window.
- `tools/make_figures.py`, which draws the paper's figures from `results/` (first: validation
  Recall@10 over training, per-dataset IDs against the universal tokenizer).
- Configs to test the universal tokenizer in the generator (`tiger-{beauty,toys}-universal`,
  `tiger-sports-universal-120k`) and a longer Sports run (`tiger-sports-120k`).
- Results: the universal 4-level tokenizer's IDs give 21-33% lower test Recall@10 than per-dataset
  IDs (Beauty 0.0428 vs 0.0541, Toys 0.0336 vs 0.0482, Sports 0.0216 vs 0.0321). Training Sports
  for 120k steps raises its per-dataset Recall@10 from 0.0228 to 0.0321, close to an independent
  TIGER reproduction (0.0342). Figure: `docs/latex/figures/validation_curves.pdf`.

## [0.8.0] - 2026-11-28

### Added

- TIGER-style baseline generator: a T5 encoder-decoder over semantic-ID tokens (`prism.models`),
  leave-one-out training and evaluation examples, Recall/NDCG, and beam search decoding with
  optional constraint to real items.
- `tools/train_tiger.py` and `configs/tiger-{beauty,sports,toys}.yaml`. Results in
  `results/baselines/`: test Recall@10 of 0.0541 (Beauty), 0.0228 (Sports) and 0.0482 (Toys)
  after 50k steps, next to TIGER's published numbers.
- `tools/check_split_ties.py`: on the Amazon 2014 benchmarks 43-49% of users' last two reviews share
  a date, and file order (sorted by ASIN) then decides the test target. Results in
  `results/data/amazon2014_ties.json`.

## [0.7.3] - 2026-11-28

### Added

- Paper: a figure of the tokenizer's architecture with a real example (two unseen Beauty items
  that share their first code), its encoding and fitting cost, and an appendix with the
  projection and codebook-shape ablations. Tables and the numbers quoted in the text are
  generated by `tools/make_tables.py` from `results/`.

## [0.7.2] - 2026-11-28

### Changed

- The tokenizer's Hugging Face repo is renamed to `sartajbhuvaji/prism-ads-semantic-id-tokenizer` so it is easier to find, and its card
  carries more search tags (tokenizer, semantic-id, sid, ads, recommender-system). The `v0` tag is
  unchanged.

## [0.7.1] - 2026-11-28

### Added

- `tools/hf_upload.py --license none`: publishes a tokenizer without a licence and states on the
  card that it is for educational use only, because the Amazon data states no licence.
- Tokenizer v0 (4 levels, fit on 1.66M Amazon 2023 items) published privately as
  `sartajbhuvaji/prism-tokenizer`; recorded in `data/LICENSES.md`.

## [0.7.0] - 2026-11-28

### Added

- Tokenizers load from a local directory or a Hugging Face repo ID
  (`SemanticIDTokenizer.from_pretrained`, `prism tokenize --tokenizer <repo>`), with a new `hub`
  extra.
- `tools/hf_upload.py` and `model_cards/tokenizer.md`: writes a tokenizer's model card from its
  results file and uploads only with `--upload`, an explicit `--license` and `HF_TOKEN`. Repos are
  private unless `--public` is given.

## [0.6.0] - 2026-11-28

### Changed

- The tokenizer now defaults to 4 levels of 256 codes (`TokenizerConfig`, `tools/train_tokenizer.py`).
  With 3 levels, 61% of the 1.66M 2023 training items share their codes; with 4, 23%, and held-out
  Beauty, Sports and Toys drop to 0.130, 0.104 and 0.061.

### Added

- Paper: tokenizer results table (generated by `tools/make_tables.py`), the tokenizer content in
  the experimental setup, and the reason for 4 levels in the method.

## [0.5.2] - 2026-11-28

### Added

- Paper method: the universal tokenizer (text, embedding, projection, residual k-means,
  uniqueness code). Experimental setup: the Amazon 2014 datasets, with a statistics table
  generated by `tools/make_tables.py` from `results/data/amazon2014.json`.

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
