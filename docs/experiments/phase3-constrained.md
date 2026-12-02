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

# 3. The constrained engines end to end in a few minutes. Writes
#    runs/bench/phase3-constrained-smoke.json, not committed.
prism bench --config configs/bench/phase3-constrained-smoke.yaml

# 4. GPU monitor, then the benchmark. Nothing else may use the GPU while it runs: it measures
#    latency.
mkdir -p runs
nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu \
  --format=csv -l 10 > runs/gpu_monitor.csv 2>&1 &
nohup prism bench --config configs/bench/phase3-constrained.yaml > runs/phase3-constrained.log 2>&1 &

# 5. If it stops, rerun with --resume: models already in the results file are kept.
nohup prism bench --config configs/bench/phase3-constrained.yaml --resume >> runs/phase3-constrained.log 2>&1 &
```

The results file is saved after each model, with `"complete": false` until the last one is done.
The unconstrained run of the same shape took about 4.4 hours on an H100 80GB; expect 4.5-7
hours. On an RTX 2060, constrained `generate` on the Beauty T5 was as fast as plain `generate` at
batch 1 (175 vs 197 ms P50, 16 beams) but about 5x slower at batch 64 with 64 beams (2,003 vs 380
ms), so the `generate` rows at large batches and wide beams may take longer than before. Measuring
that is part of the point; it is not a failure.

## Sanity checks

- Every model reports `"ids_source": "checkpoint"`, and the environment shows `git_dirty: false`.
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
- `handoff/phase3-constrained.log` and `handoff/gpu_monitor.csv`: copies of the two files under
  `runs/`, with local paths replaced by `~`. They are removed before the branch is merged.

Nothing under `data/`, `models/` or `runs/`.
