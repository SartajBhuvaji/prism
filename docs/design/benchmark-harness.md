# Benchmark harness

`prism bench --config configs/bench/baseline.yaml` measures how well a generator retrieves and
how fast it serves, at the beam widths ad retrieval runs at. Phase 2 uses it to fix the baseline;
every later phase (serving techniques, speculative decoding, precision) is a new engine measured
by the same harness on the same requests.

## What one run measures

For each model, engine and beam width (128, 256, 512, 1024):

**Quality**, on every test user (leave-one-out, as in training):

- Recall@5/10/100 and NDCG@5/10/100, and Recall over every candidate the beam returns
  (`all`, K = beam width). At these catalog sizes 128 beams already find the exact top 10, so
  top-10 metrics do not change with the beam; the candidate set handed to ranking does.
- Validity: the share of generated sequences that map to a real item.
- Top-K overlap with a reference: the share of the reference's top 10 that this engine also has
  in its top 10, averaged over users. When invalid IDs leave the reference with fewer than 10
  items, the share is taken over what it has. The references are defined below.
- Revenue-weighted recall@10 with synthetic bids (below).

**Speed**, on a fixed set of requests:

- Latency per request at batch size 1: P50, P99 and mean, in milliseconds.
- Throughput at larger batches (8, 32, and the largest that fits): requests per second.
- Peak GPU memory per setting (`torch.cuda.max_memory_allocated`, reset before each setting).

## Two references

1. **Exact retrieval.** The catalogs are small (12-18k items), so the model can score every
   item for a user: the sum of log-probabilities of the item's codes and the end token, with the
   decoder fed the true codes. Ranking all items by that score is the exact top-K that beam
   search approximates. It costs one decoder pass per item per user, so it runs on a seeded
   sample of 1,000 test users. Overlap with it shows how wide a beam has to be before beam search
   stops losing items. This is a result in its own right for the paper.
2. **Reference beam search.** Hugging Face `generate` in float32 at the same beam width. Faster
   engines in later phases (shared KV, layer sharing, FP8) are compared with it, so overlap
   measures what each technique changes. In Phase 2 the baseline engine is the same `generate`
   in float16, so its overlap with the reference is a first measure of what precision alone does. It
   runs on the first 5,000 quality users, since it only feeds the overlap numbers.

Beam search here scores by sum of log-probabilities; every item has the same length, so length
normalisation does not change the ranking, and both references rank the same way.

## Synthetic bids

Real bids are not public. Each item gets a bid drawn once from a log-normal distribution
(μ = 0, σ = 1, seed 0), scaled so the mean bid is 1. Log-normal because real ad prices are
heavy-tailed: a few items carry most of the value. Bids are independent of the item and the
model.

Revenue-weighted recall@10 is the bid-weighted share of users whose target is in the top 10:
Σ bid(target) · hit / Σ bid(target). Since no Phase 2 model sees bids, it should track plain
recall; it is there so later methods that change which items survive (dynamic beam width,
quantization, and value-aware ranking in OpenAdsOneRec) can be checked for losing high-value
items. Bids are not stored: every run regenerates the same ones from the seed. The paper and README
will say plainly that this is a proxy.

## How speed is measured

- **What is timed:** from a batch of tokenized histories on the CPU to top-K item IDs on the
  CPU. That includes the copy to the GPU, generation and the lookup from codes to items. Model
  loading and tokenization are not timed.
- **Requests:** the first 2,000 test users in a seeded shuffle, the same users for every engine
  and beam width. 200 warm-up requests are run and discarded before each setting.
- **Timing:** `time.perf_counter` around each batch, with `torch.cuda.synchronize()` before
  reading the clock. Each request is charged its batch's time, so percentiles over requests are
  percentiles over batches. P99 from 2,000 requests at batch size 1 rests on 20 batches beyond
  it, enough to compare settings. At batch size 32 the same requests make 63 batches and P99 is
  set by one of them, so each setting records `batches` and `p99_tail_batches`, and P99 is left
  out (`null`) below `p99_min_tail` (default 10). `min_batches` times more batches, cycling
  through the requests, for a setting where P99 is wanted.
- **Batching:** Phase 2 engines run in-process, so concurrency means batch size, and every
  engine is measured at the same batch sizes. Server engines in Phase 3 (vLLM, SGLang) get a
  load generator that sends the same requests at a fixed concurrency, and the README will keep
  the two modes in separate tables.
- **Fair comparison:** techniques are compared at matched recall or matched latency, never one
  number alone. Each results file records the GPU, driver, CUDA, torch and transformers versions,
  the git commit, and whether the checkout was clean.
- **Where:** published numbers come from a rented A100 or H100. The local RTX 2060 is for
  development and smoke tests only.

## Config and output

```yaml
# configs/bench/baseline.yaml
name: baseline
models: [tiger-beauty, tiger-sports-120k, tiger-toys]
engines: [hf-generate-fp16]
reference: hf-generate-fp32
beams: [128, 256, 512, 1024]
ks: [5, 10]
quality: {users: all, reference_users: 5000, exact_users: 1000, batch_sequences: 16384}
speed: {requests: 2000, warmup: 200, batch_sizes: [1, 8, 32, max], max_batch: 512}
bids: {distribution: lognormal, sigma: 1.0, seed: 0}
seed: 0
```

`speed.max_sequences` optionally caps, per engine, the sequences (requests x beams) one batch may
hold: listed batch sizes above it are skipped and `max` searches no higher. Engines differ in
memory, and under WSL running out of GPU memory can kill the process instead of raising an error
the largest-batch search could catch (`configs/bench/dev-rtx2060.yaml` uses it).

The baseline uses the per-dataset checkpoints. A model has to be benchmarked with exactly the
semantic IDs it was trained on, and IDs rebuilt from embeddings computed on another GPU can move a
few items (the v0.2 checkpoints lose about 1% validity that way). Training now saves the IDs in
the checkpoint as `semantic_ids.npy`, and the harness prefers them, so later checkpoints can be
benchmarked anywhere.

### Running quality passes in parallel

Quality is most of a run: on the H100, 2.7 of the Phase 3 benchmark's 4.4 hours. Nothing in a
quality pass is timed, so `prism bench --jobs N` runs the quality stage (the exact search and every engine's
quality pass) of N models at once, each in its own process on the same GPU, with the CPU cores
split between them. It then times every model alone, one after another, in one process, so the
speed numbers are measured as before. A process sees the same inputs in the same batches as a
serial run, so its quality numbers are the same (a test checks this). Each model's quality
results go to `runs/bench/<name>-quality/`, so a rerun at the same commit skips the finished ones;
a model whose process fails, most likely out of GPU memory, is run again alone. The results file
records `quality_jobs`.

How much it saves depends on how busy one pass keeps the GPU. In the constrained Phase 3 run
(`docs/experiments/phase3-constrained.md`) three at once took 2.5 hours against 2.7 serial: at
16,384 sequences per batch one pass already kept the H100 98% busy. It can only help where one
pass leaves the GPU idle.

Results go to `results/bench/<name>.json`, one entry per (model, engine, beam). A table script
writes the README table and the paper table, and the figure is recall over every returned
candidate against throughput across beam widths, one line per model. That is the one chart
Phase 2 adds. Recall@10 did not change with the beam, and P99 is only reported at batch size 1,
so the planned Recall@10 against P99 chart would have been flat.

## Code

- `src/prism/bench/engines.py`: an `Engine` interface (`retrieve(requests, beams, top_k)` →
  ranked items and scores) and the Hugging Face `generate` engine. Later engines implement the
  same interface.
- `src/prism/bench/exact.py`: exhaustive scoring of every item.
- `src/prism/bench/bids.py`, and new metrics in `metrics.py` (overlap, revenue-weighted recall).
- `src/prism/bench/run.py`: runs a config; `prism bench` calls it.
- Tests for each, on a tiny model, so CI checks the whole path on the CPU.

## Not in this step

- Constrained decoding. The Python trie is too slow at these beam widths; the GPU bitmask
  version is Phase 3 and becomes its own engine.
- NVIDIA `recsys-examples`. Whether its semantic-ID path runs on our model shape is checked in a
  separate PR before it is added as an engine.
