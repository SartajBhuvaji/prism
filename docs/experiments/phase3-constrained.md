# Constrained decoding on the H100

## Question

What does constraining beam search to real items (`docs/design/constrained-decoding.md`) buy and
cost? For the three T5s and the three dropout decoders, at 128-1024 beams: validity, Recall and
the candidate set (Recall@all), revenue-weighted recall, overlap with the constrained float32
search and with exact retrieval, P50/P99 latency, requests per second and peak memory. The
constraint runs alone on Hugging Face `generate` and on the decoder with the shared history KV
cache and CUDA graphs.

`configs/bench/phase3-constrained.yaml` uses the settings and models of
`configs/bench/phase3.yaml`, so `results/bench/phase3.json` (unconstrained, same GPU type) and
this run together give every technique with and without the constraint.

## Inputs

The six checkpoints (with their semantic IDs) and the three test sequence files are in the
private Hugging Face repo `sartajbhuvaji/prism-experiment-artifacts` under
`2026-12-02-phase3-inputs/`, laid out as in the repo, with a `SHA256SUMS` manifest. Use those
files rather than rebuilding them.

## Steps

```bash
# 0. Environment: Python 3.11-3.13 in a fresh venv, a CUDA build of torch for the machine's
#    driver (the unconstrained run used torch 2.14.1+cu126 and transformers 5.24.1), then from
#    the clone, on this branch:
pip install -e ".[dev,hub,embed,notebook]"

# 1. Fetch the inputs (needs a read token for the artifacts repo in HF_TOKEN), copy them into
#    the clone and check them. sha256sum must print nothing.
hf download sartajbhuvaji/prism-experiment-artifacts --repo-type model \
  --include "2026-12-02-phase3-inputs/*" --local-dir ~/bench-inputs
cp -r ~/bench-inputs/2026-12-02-phase3-inputs/models ~/bench-inputs/2026-12-02-phase3-inputs/data .
sha256sum -c --quiet ~/bench-inputs/2026-12-02-phase3-inputs/SHA256SUMS

# 2. Tests, including the CUDA graph tests that CI skips. All must pass.
pytest -q

# 3. The constrained engines end to end in a few minutes, twice: once as one process, once with
#    the quality passes of both models in parallel (--jobs 2). Neither is committed. The check
#    must print "same quality": parallel quality passes give the same numbers as serial ones.
prism bench --config configs/bench/phase3-constrained-smoke.yaml --out runs/bench/smoke-serial.json
prism bench --config configs/bench/phase3-constrained-smoke.yaml --jobs 2 --out runs/bench/smoke-jobs.json
python - <<'PY'
import json
a, b = (json.load(open(f"runs/bench/smoke-{x}.json"))["models"] for x in ("serial", "jobs"))
strip = lambda m: [{k: v for k, v in r["quality"].items() if k != "seconds"} for r in m["results"]]
assert all(strip(a[n]) == strip(b[n]) for n in a), "quality differs"
print("same quality")
PY

# 4. Monitors, then the benchmark. --jobs 3 runs the quality passes (nothing timed) of three
#    models at once on the GPU, then times each model alone. Nothing else may use the GPU after
#    the log says the quality stage is done: from then on it measures latency.
mkdir -p runs
export PYTHONUNBUFFERED=1  # the log shows progress as it happens
nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm \
  --format=csv -l 10 > runs/gpu_monitor.csv 2>&1 &
nohup vmstat -t 10 > runs/cpu_monitor.txt 2>&1 &
nohup prism bench --config configs/bench/phase3-constrained.yaml --jobs 3 > runs/phase3-constrained.log 2>&1 &

# 5. If it stops, run the same command with --resume. Models already timed are kept, and so are
#    quality passes already finished at this commit (runs/bench/phase3-constrained-quality/).
nohup prism bench --config configs/bench/phase3-constrained.yaml --jobs 3 --resume >> runs/phase3-constrained.log 2>&1 &
```

Each model's quality log is in `runs/bench/phase3-constrained-quality/<model>.log`; the main log
shows when each starts and finishes, then the timing. The results file is saved after each model
is timed, with `"complete": false` until the last one is done.

The unconstrained run of the same shape took about 4.4 hours on an H100 80GB, run serially: 2.7
hours of quality passes and 1.7 of timing. With `--jobs 3` the quality stage should take about
half as long or less; expect 3-5 hours in all. A quality pass of the decoder's `generate` in
float32 at 1024 beams can need close to 30 GB, so three at once fit in 80 GB but six might not.
If a quality process runs out of memory, the harness runs that model again alone after the
others; that costs time, not correctness. Report how long the quality stage took (from the log)
and the GPU utilization during it (from `runs/gpu_monitor.csv`).

On an RTX 2060, constrained `generate` on the Beauty T5 was as fast as plain `generate` at
batch 1 (175 vs 197 ms P50, 16 beams) but about 5x slower at batch 64 with 64 beams (2,003 vs 380
ms), so the `generate` rows at large batches and wide beams may take longer than before. Measuring
that is part of the point; it is not a failure.

## Sanity checks

- Every model reports `"ids_source": "checkpoint"`, the environment shows `git_dirty: false`,
  and the file records `"quality_jobs": 3`.
- Validity is 1.0 for every constrained engine at every beam width. Anything below 0.999 is a
  failure: stop and report it.
- Recall@10 is close to the unconstrained run's (`results/bench/phase3.json`, `hf-generate-fp16`):
  T5 Beauty 0.0542, Sports 0.0335, Toys 0.0485; decoder Beauty 0.0541, Sports 0.0316, Toys
  0.0439. A drop of more than 5% is a failure.
- Recall@all is at least the unconstrained run's at the same beam width: the slots that held
  invalid tuples now hold items. At 1024 beams the unconstrained values are T5 0.479 / 0.428 /
  0.452 and decoder 0.438 / 0.402 / 0.396 (Beauty / Sports / Toys).
- For each decoder, `prism-shared-constrained-fp16` and `prism-graph-constrained-fp16` give the
  same Recall@10 as `hf-generate-constrained-fp16` to three decimals, and `overlap@10_reference`
  is above 0.99 for every float16 engine.
- The graph engine's batch-1 P50 at 128 beams is about 7-10 ms on the decoders (8.5 ms
  unconstrained); `hf-generate-constrained-fp16` at batch 1 is about 30-40 ms.
- P50 is at most P99 where P99 is reported, and latency at a fixed batch size grows with the
  beam width.

## What gets committed

- `results/bench/phase3-constrained.json`, with `"complete": true`.
- `handoff/phase3-constrained.log`, `handoff/gpu_monitor.csv` and `handoff/cpu_monitor.txt`:
  copies of the files under `runs/`, with local paths replaced by `~`. They are removed before the branch is merged.

Nothing under `data/`, `models/` or `runs/`.

## Results

Run on an H100 80GB HBM3 (driver 580.196.07) at commit `0b6906b`, 2026-12-02, 3.9 hours:
the quality stage with `--jobs 3` took 2 h 28 min and the timing 1 h 27 min. No model needed
`--resume` or a rerun. What the numbers say is in `docs/design/constrained-decoding.md`.

Every check passed except one cell of one check. Recall@all with the constraint was at least the
unconstrained value in 23 of 24 cells; at 128 beams the Beauty T5 gave 0.2196 against 0.2200, 9
of 22,363 users. The check assumed the constraint can only add candidates. It does not hold
strictly: the constraint changes which partial beams survive, so another valid item can push out
one the unconstrained search kept. Everything else: validity 1.0 in every row, Recall@10
unchanged to four decimals, the shared and graph engines equal to constrained `generate`,
`overlap@10_reference` at least 0.996, graph batch-1 P50 at 128 beams 7.8-7.9 ms, and constrained
`generate` at batch 1 29.6-29.8 ms on the T5s and 36.4-36.6 ms on the decoders. The serial and
`--jobs 2` smoke runs gave the same quality numbers.

`--jobs 3` saved less than expected. The serial quality stage of the unconstrained run took 2.7
hours; this one took 2.5. GPU utilization during the quality stage averaged 98% (54% of memory
bandwidth), with up to 70 GB of the 80 GB in use: a quality pass of 16,384 sequences already keeps
the GPU busy, so three at once mostly take turns. Parallel passes can only help where one pass
leaves the GPU idle. The 47 out-of-memory warnings in
the log come from the largest-batch search during timing, which probes 4,096 requests and backs
off; they are expected.
