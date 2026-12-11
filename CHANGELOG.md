# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.28.0] - 2026-12-11

### Added

- Phase 5, quantization. `prism.quant.formats` rounds tensors to FP8 (e4m3, per-row scales),
  INT4 (asymmetric, groups of 128) and NVFP4 (e2m1 in blocks of 16) exactly as torchao 0.18's
  kernels store them, and `prism.quant.simulate` gives a copy of a decoder with its blocks' linear
  layers in a format. The shared-history search takes a `kv=` hook that rounds stored keys and
  values, for FP8 and INT4 caches.
- Shared-history engines take `-w<format>` and `-kv<format>` suffixes
  (`prism-shared-fp32-wint4-kvfp8`). On the fp32 and fp16 engines the formats are simulated,
  which measures quality on any device; new `prism-shared-bf16` and `prism-graph-bf16` engines
  run the model in bfloat16 and, with `-w<format>`, torchao's real kernels
  (`prism.quant.kernels`), for timing on a GPU.
- A bench config's `speed.engines` limits timing to the engines listed.
- `tools/check_quant.py` checks on a GPU, in a minute, that torchao's kernels run, agree with the
  simulation and run inside a CUDA graph.
- `docs/design/quantization.md`, the GPU runbook `docs/experiments/quantization.md`, and the
  configs `configs/bench/quant-quality-cpu.yaml`, `quant.yaml` and `quant-smoke.yaml`.
- The CPU quality study, `results/quant/quality-cpu.json`: every weight format times every cache
  format at 128 beams on 300 users of each 2014 benchmark. Overlap@10 with full precision is 0.983
  for an FP8 cache, 0.935 for FP8 weights, 0.843 for INT4 weights and 0.791 for NVFP4 weights;
  recall stays within a few users of full precision. `tools/quant_table.py` prints it as markdown.

### Changed

- Without autocast, the shared-history search computes attention in the model's own dtype
  instead of float32.

## [0.27.0] - 2026-12-08

### Added

- `spaces/generator_demo`, a Gradio demo of the pretrained generator written for people new to
  recommendation. Visitors search 3.9M products by name, build a purchase history, and see the
  suggestions by name with the model's probability for each. Under the suggestions, the page
  explains what the model reads, how beam search ranks its guesses, and how the top suggestion's
  code narrows the catalog down to one product. It runs on CPU in about 3 GB.
- `tools/build_item_titles.py` looks up every catalog item's title and rating count in the Amazon
  Reviews 2023 metadata, streaming each category's file once and resuming dropped connections.
- `tools/hf_upload_space.py` stages the demo and, only when asked, uploads it as a private Space.

## [0.26.4] - 2026-12-08

### Changed

- The pretrained generator, `sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m`, is
  public. The README links it, and the tokenizer's card points to it.

## [0.26.3] - 2026-12-08

### Changed

- The generator's model card gains an install line, an example that keeps recommendations to one
  category, links to the Qwen3 code, the dataset's Hub page and scripts, and a column for GenRec's
  open TIGER reproduction. These follow the model-card study behind the release checklist
  (Wu et al., arXiv 2611.20227).

## [0.26.2] - 2026-12-08

### Changed

- The pretrained generator's Hub repo is renamed from `sartajbhuvaji/prism-gen-100m` to
  `sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m`, after the tokenizer's name and
  the words people search for, and its card gains the ads, advertising and recommendation tags.

## [0.26.1] - 2026-12-08

## [0.26.0] - 2026-12-08

### Added

- `tools/hf_upload_generator.py` and `model_cards/generator.md`: stage the pretrained generator
  with its catalog (semantic IDs, item ASINs and categories) and a model card filled in from
  `results/pretrain/` and `results/finetune/recipe.json`, and upload it only when asked. The
  release generator is on the Hub as `sartajbhuvaji/prism-gen-100m` v0, private, with no
  licence, for educational use only.

## [0.25.1] - 2026-12-08

### Changed

- Paper: the fine-tuning sweep and the release generator. The fine-tuning table adds the tuned
  100M recipe over three seeds (pretraining adds 14-28% against the 28-51% of the inherited
  recipe, whose from-scratch control was weak); the pretraining table adds the release model
  pretrained on all 21 categories; setup describes both, limitations and the compute appendix
  include them (`tools/make_tables.py`, `results/compute/gpu_hours.json`).

## [0.25.0] - 2026-12-08

### Added

- Runbook and configs for the 100M fine-tuning sweep and the release pretrain
  (`docs/experiments/finetune-and-release.md`): 36 fine-tuning runs crossing learning rate and
  dropout for the pretrained and the from-scratch start, checked every 1,000 steps
  (`configs/finetune/`, written by `tools/make_finetune_sweep.py`); one recipe per start picked on
  validation, then three seeds each (`tools/pick_finetune_recipe.py`); and the generator to
  publish, pretrained on all 21 product categories with 5-core data
  (`configs/pretrain/decoder-100m-release.yaml`).
- `tools/build_pretrain_data.py --set release` builds every product category with 5-core data
  (`RELEASE_CATEGORIES`).
- `tools/train_tiger.py --seed N` reruns a config with another seed as `<name>-seed<N>`, and a
  config's `results_dir` keeps a sweep's results apart.
- `tools/run_finetune_queue.sh` runs fine-tuning jobs a few at a time, fewer while pretraining
  runs, skipping finished ones.

- Results of the fine-tuning sweep and the release pretrain on one B300
  (`docs/experiments/finetune-and-release.md`, `results/finetune/`,
  `results/pretrain/decoder-100m-release.json`). Learning rate 1e-4 with dropout 0.2 is best for
  both starts; with it and three seeds, pretraining adds 14-28% test Recall@10 on Beauty, Toys and
  Sports. The release generator beats popularity in 20 of 21 categories (mean Recall@10 0.0257
  against 0.0135).
- `tools/check_gpu.py`: compiles the 100M model and runs a few training steps before any long
  job, so a torch build without the GPU's kernels, a missing C compiler or a compile failure
  shows up in a minute.

### Changed

- `prism finetune` defaults to learning rate 1e-4 and dropout 0.2 (was 3e-4 and 0.1), the
  sweep's choice.
- The release runbook installs torch's CUDA 13.0 build on Blackwell GPUs, pins transformers
  5.26.0, sizes the number of fine-tunes from GPU memory, and starts them two minutes apart.
- `tools/pretrain.py` skips the zero-shot test when the data includes a benchmark's domain.
- A fine-tuned checkpoint's `prism_config.yaml` is the config as run, with overrides applied.

## [0.24.0] - 2026-12-05

### Added

- `prism finetune`: fine-tune a pretrained generator on a CSV or Parquet log of user, item and
  time (optionally filtered by `event_type`) with the catalog's semantic IDs from
  `prism tokenize`. It builds leave-one-out sequences, matches the checkpoint's vocabulary,
  trains with early stopping on validation Recall@10, and writes the model, its catalog, the
  recipe and test results next to a most-popular baseline (`prism.train.finetune`). The recipe's
  defaults are provisional until the 100M fine-tuning sweep.
- README: the pretraining results so far and how to fine-tune on your own logs.
- `train.eval_batch_size`: users decoded at once in validation (default 256).

### Fixed

- `prism finetune` on a CPU no longer runs out of memory: it splits each batch into
  micro-batches of at most 16 rows and decodes 16 users at a time, so fine-tuning the 5M model on Beauty peaks at
  2.1 GB instead of passing 3.5 GB. On a GPU the defaults stay at one pass and 256 users.

## [0.23.1] - 2026-12-05

### Added

- `tools/check_prefix_overlap.py`: the share of each 2014 benchmark's items whose first k codes
  match a pretraining item (`results/pretrain/prefix_overlap.json`). 15-24% share three codes and
  at most 2.0% all four, which is why zero-shot decoding rarely writes a benchmark item.
- Paper: cross-category pretraining in the method and setup, the results section on pretraining
  and fine-tuning (two generated tables), the pretrained generator's limitations, and the
  pretraining machines in the compute appendix.

### Fixed

- The 5M write-up said under 2% of benchmark items share all four codes with a pretraining item;
  on Sports it is 2.0%.

## [0.23.0] - 2026-12-05

### Added

- Configs and runbook for the 100M pretraining run (`configs/pretrain/decoder-100m*.yaml`,
  `docs/experiments/pretrain-100m.md`): a 104M-parameter decoder on the 5M run's data and tests,
  then fine-tuning on Beauty, Sports and Toys against the same model trained from scratch.
- `train.accumulate`: gradient accumulation over micro-batches, so a step sees the full batch with
  a fraction of the activation memory. The 100M run uses two micro-batches of 512, since a
  full-width batch of 1,024 needs about 84 GB.
- `gradient_checkpointing:` in pretraining configs, and peak GPU memory in the training curve.
- Faster training step: decoder batches drop the padding mask (they are padded on the right, so
  the causal mask already keeps real tokens off the padding), which lets attention use the causal
  FlashAttention kernel; `train.amp_dtype: bfloat16`; `train.compile` (`torch.compile`, with
  widths padded to multiples of 16); fused AdamW and TF32 on CUDA. All on for the 100M configs.
- `tools/pretrain.py --accumulate N` overrides the micro-batch count (recorded in the results),
  so a GPU with room for the whole batch runs it in one pass. The 100M runbook picks it from the
  GPU's memory, runs the from-scratch controls beside pretraining, uses CUDA MPS where available,
  and runs fine-tuning three at a time on 120 GB or more.
- Results of the 100M run (`results/pretrain/decoder-100m.json`,
  `results/baselines/decoder-100m-*.json`, written up in `docs/experiments/pretrain-100m.md`): in
  domain the model beats per-category popularity (mean Recall@10 0.0274 against 0.0159);
  zero-shot stays far below popularity; fine-tuning it beats the same model from scratch on
  Beauty, Toys and Sports (Recall@10 0.0604 / 0.0513 / 0.0371 against 0.0466 / 0.0339 / 0.0291).

### Fixed

- The 100M runbook's input download passes one `--include` per pattern; newer `hf` CLIs read
  only the first value of a flag given several.

## [0.22.0] - 2026-12-04

### Added

- Cross-category pretraining data from the Amazon 2023 5-core leave-last-out files
  (`prism.data.amazon2023_5core`, `tools/build_pretrain_data.py`): 12.1M user sequences and
  75.0M training examples over 3.4M items in the 17 product categories that do not cover the 2014
  benchmarks, with the v0.2 codes plus a uniqueness code (512 codes per level, since collision
  groups reach 335 items).
- Streamed training batches from flat arrays (`prism.train.stream`), sorted by history length,
  and a decoder loss that projects only the labelled positions onto the vocabulary.
- `tools/pretrain.py`: pretraining with in-domain and zero-shot tests and most-popular baselines;
  `train_tiger.py` can start from a pretrained checkpoint (`init:`).
- First 5M pretraining experiment (`docs/experiments/pretrain-5m.md`): in domain the model is
  level with per-category popularity, zero-shot it is below it, and fine-tuning from it beats
  training from scratch on Beauty, Sports and Toys by 4-10% Recall@10 (one seed).

## [0.21.1] - 2026-12-02

### Added

- Paper: Phase 3 method (constrained beam search on the GPU, the shared history cache, CUDA
  graphs) and serving results, with an ablation table (`tables/serving.tex`) and the engine
  figure, both generated from `results/bench/phase3.json` and
  `results/bench/phase3-constrained.json` by `tools/make_tables.py` and `tools/make_figures.py`.
  The Qwen3 technical report is cited, with a notes file.

## [0.21.0] - 2026-12-02

### Added

- Constrained decoding on the GPU (`prism.decode.constrain`): the catalog's trie as per-depth
  tensors, applied with one `searchsorted` and a mask per step, with no host round trip.
  `generate(constrained=True)` now uses it as a logits processor instead of
  `prefix_allowed_tokens_fn`, and new engines run it alone on `generate`
  (`hf-generate-constrained-fp16/fp32`) and with the shared history cache and CUDA graphs
  (`prism-shared-constrained-fp16`, `prism-graph-constrained-fp16`). Every beam ends on a real
  item. Design in `docs/design/constrained-decoding.md`.
- `prism bench --jobs N`: runs the quality passes, which time nothing, of N models at once on
  the same GPU, each in its own process, then times every model alone as before. Parallel quality
  passes give the same numbers as serial ones (tested). In the constrained run it saved little
  (2.5 hours against 2.7 serial): one pass of 16,384 sequences already keeps an H100 98% busy.
  `--stage quality` and `--model` run part of a config.
- Constrained decoding benchmark on an H100 (`configs/bench/phase3-constrained.yaml`,
  `results/bench/phase3-constrained.json`, runbook `docs/experiments/phase3-constrained.md`).
  Validity is 1.0 everywhere and Recall@10 is unchanged; Recall@all at 1024 beams rises most
  where validity was lowest (Toys decoder 0.3956 to 0.4053). Under CUDA graphs it costs nothing
  measurable (Beauty decoder batch-1 P50 7.9 ms at 128 beams); without graphs it adds 2-4 ms per
  request at batch 1.

## [0.20.0] - 2026-12-02

### Added

- `tools/hf_upload_tiger.py` and `model_cards/tiger.md`: stage a baseline generator for Hugging
  Face with its catalog's semantic IDs, the item ASINs and a model card filled in from
  `results/baselines/` and `results/bench/phase3.json`, and upload it only when asked. The three
  baselines are uploaded, private, as `sartajbhuvaji/prism-tiger-{beauty,sports,toys}` (tag
  `v0`), with no licence and for educational use only, the same terms as the tokenizer.

## [0.19.0] - 2026-12-01

### Added

- `prism-graph-fp16` and `prism-graph-fp32` engines: the shared-history search captured as one
  CUDA graph per batch size and beam width, with a prefill written from the
  model's own weights so the whole search can be captured. Every prompt is padded to one
  length, so serving never captures. Design in `docs/design/cuda-graphs.md`. On an H100 with the
  Beauty decoder, one request takes 8.5 ms at 128 beams and 9.9 ms at 1024, against 32.8 and
  39.2 ms under `hf-generate-fp16`, at the same Recall@10.
- Phase 3 benchmark on an H100 (`configs/bench/phase3.yaml`, `results/bench/phase3.json`): the
  three T5s under `generate` and the three dropout decoders under `generate`, shared history and
  CUDA graphs, at 128-1024 beams, every test user. The decoder's best engine serves 6.3x the
  T5's best throughput at 128 beams and 8.3x at 1024. Chart in
  `docs/design/figures/engine_speed_{light,dark}.png`, drawn by `tools/make_figures.py`.
- `speed.max_sequences` in benchmark configs: a per-engine cap on requests x beams per batch.
- `configs/bench/dev-rtx2060.yaml`: the decoder engines side by side on the laptop's RTX 2060, for
  development only (its timings vary up to 3x between runs under WSL).
- Engines that cannot run a model (the decoder-only engines on a T5) are skipped, so one benchmark
  config can cover both architectures.

## [0.18.0] - 2026-12-01

### Added

- `prism-shared-fp16` and `prism-shared-fp32` engines (`prism.decode.shared`): beam search for the
  decoder-only generator that runs each request's history once and shares its KV cache across
  beams, instead of copying the history to every beam as `generate` does. Beams are ranked by the
  summed log-probability of the codes and the end token, the exact retrieval score. Design and
  checks in `docs/design/shared-history-kv.md`. On the laptop's RTX 2060 with the Beauty decoder
  it serves 13-16x the requests per second of `hf-generate-fp16` at 128 and at 1024 beams, and
  needs about 17x less memory at the same batch size; timed results come from the H100.
- `Catalog.lookup_tensor`: maps generated codes to items on the GPU in one `searchsorted`.

## [0.17.1] - 2026-12-01

### Added

- Paper: the decoder-only generator in the method section (architecture, input sequence, why it
  needs training-only dropout, and why the history costs once per beam when an engine copies the
  sequence). Numbers and timings follow with the Phase 3 baseline on an H100.

### Fixed

- `tools/make_tables.py`: the paper's minimum validity counts the Phase 2 T5 runs only. It read
  every file in `results/baselines/`, so the decoder runs would have moved it from 99.9% to 98.4%.

## [0.17.0] - 2026-12-01

### Added

- Decoder-only generator (`prism.models.decoder`): Qwen3 blocks over the same semantic-ID
  vocabulary, about 4.9M parameters by default (the TIGER baseline has 4.85M), so the serving
  engines Phase 3 compares can load it. Training, beam search, exact retrieval and `prism bench`
  handle both architectures; a config chooses with `model.arch: qwen3`
  (`configs/decoder-beauty.yaml`, `configs/bench/decoder-smoke.yaml`).
- `DecoderConfig.dropout`: dropout on the embeddings and each attention and MLP block's output, in
  training only, as the T5's `dropout_rate`. Qwen3 has attention dropout only, and without more
  the decoder fits the training set within 10k steps. Configs for all three datasets, with and
  without it.
- Decoder checkpoints carry `rope_theta` at the top level of `config.json` as well as under
  `rope_parameters`: loaders that read the older layout, such as sid-gr-inference, otherwise
  fall back to a RoPE base of 1e6 without a warning.
- `tools/check_sid_gr.py` runs a decoder checkpoint in NVIDIA's sid-gr-inference, with decode
  attention in PyTorch (its kernel is not public), and compares its beams with ours.
- `docs/experiments/decoder-generator.md` and results on an A100: training
  (`results/baselines/decoder-*.json`), the sid-gr-inference check
  (`results/serving/sid_gr_check.json`) and the T5 and decoder benchmarked in one run
  (`results/bench/decoder.json`, `configs/bench/decoder.yaml`). With dropout, test Recall@10 is
  0.0541 on Beauty (T5 0.0541), 0.0311 on Sports (0.0321) and 0.0440 on Toys (0.0482).
  sid-gr-inference returns the same beams as Hugging Face in float32. With `generate`, the
  decoder serves 2.3-2.9x fewer requests per second than the T5 at the largest batch, because
  every beam re-reads the user's history.

## [0.16.5] - 2026-11-30

### Added

- `docs/design/phase3-serving.md`: the Phase 3 plan. What the baseline showed (the top 10 is
  exact at 128 beams, large batches are bound by memory, single requests by fixed costs), the
  engines to compare, with NVIDIA's `sid-gr-inference` as the strongest baseline, what Prism
  builds itself, and the order of work.

## [0.16.4] - 2026-11-30

### Changed

- `prism bench` records how many batches each speed setting timed and how many lie beyond its
  P99, and leaves P99 out when fewer than `p99_min_tail` (default 10) do. A request is charged
  its batch's time, so at batch size 32 the baseline's 2,000 requests make 63 batches and P99
  came from one of them; between the two H100 runs it moved by more than 10% at 14 of 48
  settings. `min_batches` times more batches where P99 is wanted at a larger batch size.
- A speed setting whose batch size is above the number of requests now cycles the requests to
  fill one batch, so it times the batch size it reports.

## [0.16.3] - 2026-11-30

### Added

- Paper: baseline serving cost (§5.4). A table of recall over the candidate set, overlap with
  exact retrieval, largest batch, throughput, median latency and memory at each beam width, the
  recall-against-throughput figure, and what they show: wider beams buy candidates, not a better
  top 10, at about ten times less throughput. Generated by `tools/make_tables.py` from
  `results/bench/baseline.json`.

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
