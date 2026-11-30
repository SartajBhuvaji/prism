# Baseline serving benchmark

## Question

What does the Phase 2 generator cost to serve, and what does that buy? For the three per-dataset
TIGER checkpoints, with Hugging Face `generate` in float16 (and float32 as the reference), at
128-1024 beams: Recall and NDCG, validity, revenue-weighted recall, top-10 overlap with
float32 and with exact retrieval, P50/P99 latency, requests per second and peak GPU memory.
Recall and overlap are scored at 5, 10 and 100 items and over every candidate the beam returns
(`all`, K = beam width): retrieval hands a candidate set to ranking, and that set is what a wider
beam buys. Every later engine (Phase 3 onward) is measured against this. What each number means is in
`docs/design/benchmark-harness.md`.

## Inputs

`configs/bench/baseline.yaml` benchmarks `tiger-beauty`, `tiger-sports-120k` and `tiger-toys`.
They were trained before checkpoints carried their semantic IDs, so the checkpoints, the IDs
they were trained on and the Amazon 2014 sequences are in the private Hugging Face repo
`sartajbhuvaji/prism-experiment-artifacts` under `2026-11-30-bench-inputs/`, laid out as in the
repo, with a `SHA256SUMS` manifest. Use those files rather than rebuilding them: IDs rebuilt
from embeddings computed on another GPU can move a few items, and the checkpoints would no
longer match them.

## Steps

```bash
# 1. Fetch the inputs (needs a read token for the artifacts repo in HF_TOKEN), copy them into
#    the clone and check them. sha256sum must print nothing.
hf download sartajbhuvaji/prism-experiment-artifacts --repo-type model \
  --include "2026-11-30-bench-inputs/*" --local-dir ~/bench-inputs
cp -r ~/bench-inputs/2026-11-30-bench-inputs/models ~/bench-inputs/2026-11-30-bench-inputs/data .
sha256sum -c --quiet ~/bench-inputs/2026-11-30-bench-inputs/SHA256SUMS

# 2. The harness end to end in a few minutes. Writes runs/bench/smoke.json, not committed.
prism bench --config configs/bench/smoke.yaml

# 3. The benchmark. Nothing else may use the GPU while it runs: it measures latency.
nohup prism bench --config configs/bench/baseline.yaml > runs/bench-baseline.log 2>&1 &

# 4. If it stops, rerun with --resume: models already in the results file are kept.
nohup prism bench --config configs/bench/baseline.yaml --resume >> runs/bench-baseline.log 2>&1 &
```

The results file is saved after each model, with `"complete": false` until the last one is done.

On an H100 the whole run takes about 75 minutes (22-28 minutes per model). Peak memory is set
by the `max` batch at 1024 beams, about 0.65 MB per sequence, so that batch settles around 64
requests.

## Sanity checks

- Every model reports `"ids_source": "checkpoint"`.
- Validity is above 0.9 at 128 beams (0.95-0.98 on small Beauty samples on another GPU).
  It counts every returned beam, not just the top 10, so it is expected to fall as beams grow
  (0.92-0.94 at 1024 on the same samples); that alone is not a failure. IDs that do not match the
  checkpoint show up as validity near zero.
- Test Recall@10 at 128 beams is within about 10% of `test_unconstrained.recall@10` in
  `results/baselines/<model>.json` (Beauty 0.0541, Sports 0.0321, Toys 0.0482). Those were
  measured with 20 beams; more beams change the top 10 little.
- Overlap with float32 (`overlap@10_reference`) is above 0.95 for float16.
- Overlap with exact retrieval (`overlap@10_exact`) does not fall as beams grow.
- `recall@all` and `overlap@all_exact` rise with the beam width: more beams return more of the
  candidates exact retrieval ranks highest. `overlap@100_exact` rises until it levels off, near
  0.998 in float16 (float16 scores rank a few items differently from exact retrieval, which
  scores in float32) and at 1.0 in float32.
- P50 is at most P99 where P99 is reported, and latency at a fixed batch size grows with the
  beam width.

## What gets committed

- `results/bench/baseline.json`, with `"complete": true`.

Nothing under `data/`, `models/` or `runs/`.

## Results

First run on an H100 80GB SXM (2026-11-30, commit `f13b93b`, top-10 metrics only): every check
passed, and Recall@10 was identical at every beam width, since 128 beams already return the
exact top 10 (overlap 0.997-0.998, all of it from float16; float32 matches exact retrieval). The
run was repeated with K = 100 and K = all so the benchmark shows what wider beams buy. A
repeat must give the same Recall@10 to four decimals (decoding is unchanged; only more of each
beam's output is kept).

The rerun (same machine, commit `19236f9`, `results/bench/baseline.json`) gave the same
Recall@10 at every width, in float16 and float32, and passed every check. Float16 results:

| Model | Recall@10 | Recall@all, 128 / 256 / 512 / 1024 beams | `overlap@all_exact` at 128 / 1024 |
|---|---|---|---|
| Beauty | 0.0542 | 0.220 / 0.297 / 0.386 / 0.479 | 0.927 / 0.956 |
| Sports | 0.0334 | 0.162 / 0.233 / 0.319 / 0.429 | 0.874 / 0.986 |
| Toys | 0.0483 | 0.202 / 0.274 / 0.359 / 0.453 | 0.914 / 0.959 |

Going from 128 to 1024 beams more than doubles the share of test items in the candidate set,
and costs about 10x in throughput at the largest batch (about 700 to 70 requests per second)
but little at batch 1 (P50 34 to 38 ms). Recall@100 is flat from 256 beams on.

Medians and throughput were within 10% of the first run at every setting. P99 was not: it moved
more than 10% at 14 of 48 settings, in both directions, most at batch 32. At batch 32, 2000
requests make about 62 batches and every request is charged its batch's time, so P99 is set by
one slow batch. Tail latency at large batches needs more batches before it is quoted; runs after
this one report P99 only where at least 10 batches lie beyond it (`p99_min_tail`, and
`min_batches` to time more).
