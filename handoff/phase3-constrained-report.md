# Final report — phase3-constrained benchmark

## 1. Pushed commit
**e00bb4354ce5d9faf7b5c98384abc4eb7df7ebeb** on `phase3-constrained` (`0b6906b..e00bb43`, verified as remote head). Message: "Constrained decoding benchmark results on an H100", author Sartaj Bhuvaji <sbhuvaji@seattleu.edu> via `-c` flags, no trailers. Files: `results/bench/phase3-constrained.json`, `handoff/phase3-constrained.log`, `handoff/gpu_monitor.csv`, `handoff/cpu_monitor.txt`. Handoff copies had the one absolute path (`~/prism/...`) replaced; scrub scan found no hostnames, IPs, usernames, or tokens. Nothing from `data/`, `models/`, `runs/` committed. No code or config was changed at any point; no `--no-verify` (fresh clone has no hooks installed — nothing was bypassed).

## 2. Sanity checks (from the runbook, with numbers)
- **ids_source / git_dirty / quality_jobs / complete — PASS**: all 6 models `"ids_source": "checkpoint"`, `git_dirty: false`, `quality_jobs: 3`, `complete: true`.
- **Validity = 1.0 everywhere — PASS**: min validity 1.0 across every constrained engine and beam width (0 rows below 1.0; threshold 0.999).
- **Recall@10 vs unconstrained (≤5% drop) — PASS**: max drop 0.2% (decoder-sports 0.0315 vs 0.0316 at 256–1024 beams); all other cells ≤0.1% (e.g. T5 beauty 0.0542 vs 0.0542).
- **Recall@all ≥ unconstrained at same beam width — FAIL (1 of 24 cells)**: tiger-beauty **beams 128: 0.2196 constrained vs 0.2200 unconstrained (−0.0004)**. The other 23 cells pass; at 1024 beams all six models beat the unconstrained values (0.4818/0.4292/0.4560 T5, 0.4428/0.4034/0.4053 decoders vs runbook's 0.479/0.428/0.452 and 0.438/0.402/0.396). Reported, not fixed; the benchmark was not rerun or altered.
- **Decoder shared/graph == generate recall@10 to 3 decimals; overlap@10_reference > 0.99 — PASS**: all 24 shared/graph comparisons match generate at every beam width; min overlap@10_reference over all fp16 rows = **0.9962** (tiger-toys generate-fp16, 1024 beams).
- **Batch-1 P50 at 128 beams — PASS**: graph engine on decoders 7.94 / 7.76 / 7.76 ms (expected ~7–10 ms, 8.5 unconstrained); `hf-generate-constrained-fp16` at batch 1: 36.36 / 36.42 / 36.58 ms on decoders and 29.58 / 29.80 / 29.75 ms on T5s (expected ~30–40 ms).
- **P50 ≤ P99; latency grows with beams at fixed batch — PASS**: 0 violations of P50>P99 (where P99 reported); 0 violations of beam-width monotonicity at any fixed batch size.

## 3. Smoke "same quality"
**PASS** — serial and `--jobs 2` runs of `phase3-constrained-smoke.yaml` produced identical quality numbers (seconds excluded); the check printed **"same quality"**.

## 4. GPU, timing, GPU hours
- GPU: **NVIDIA H100 80GB HBM3**, driver **580.196.07** (CUDA 12.6; torch 2.14.1+cu126, transformers 5.24.1, Python 3.13.18).
- Benchmark start: **2026-12-02T19:04:58Z**; end: **2026-12-02T23:00:07Z** (results file write).
- Quality stage (`--jobs 3`): **2 h 28 m 30 s** (19:04:58–21:33:28). Timing stage: **1 h 26 m 39 s** (21:33:28–23:00:07).
- Total: **3 h 55 m 09 s ≈ 3.92 GPU-hours**. Steps before that: env setup ~30 s, input fetch ~1 s (122 MB, checksums passed), pytest 99 passed, two smoke runs ~4 min each.

## 5. Quality-stage GPU stats (gpu_monitor.csv, 891 samples)
- **Mean GPU utilization 98.6%, peak 100%** (min 0% only at the initial model-load moment).
- **Peak GPU memory 69,830 MiB** (of 81,559 MiB; mean 45,110 MiB).
- Clocks held 1980 MHz under load (no throttling), temp max 64 °C, power max 636 W; zero swap (si/so = 0 throughout), disk peaked at 4%.

## 6. Unusual log entries
- **47 PyTorch CUDA-caching-allocator OOM warnings** during the timing stage — all from the by-design max-batch search: the config says the shared-history engines' largest batch is "searched up to 4096 requests"; the harness probes 4096, the allocator flushes cache and retries, and where it still doesn't fit it falls back (shared: beams 512→batch 2048, beams 1024→1024; graph: beams 256→2048, beams 512→1024). Every probed cell produced a normal p50. The first warning (21:34:53, 4.1 GB attempt) was during tiger-beauty's generate 128-beam max-batch 512; the batch-512 result (718 ms) matches sports (717 ms) and toys (720 ms).
- **T5 models have no shared/graph timing rows by design** — "prism-shared/graph-constrained-fp16 needs a decoder-only model" (visible in the smoke log; the full-run main log doesn't print the skips). Not a failure.
- **No `--resume` was ever needed**, no NaN, no quality-process OOM reruns (the "run that model again alone" path never triggered), no crashes.
- Process notes (not benchmark issues): first input-fetch attempts failed because the HF token arrived truncated (30 of 37 chars, "Invalid user token") — fixed by retransmitting with a length check; token was never printed, written, or committed. First monitor launch mis-chained so vmstat/bench started from the wrong cwd and failed instantly — relaunched 48 s later; `gpu_monitor.csv` therefore spans 19:04:10–23:22:48 (48 s before bench start and ~22 min of idle after the 23:00:07 end; quality/timing stats were computed on the exact stage windows). The `uv` venv lacks pip, so installs used `uv pip` (equivalent).

## 7. Per-model results (constrained run, `results/bench/phase3-constrained.json`)

Recall@10 / validity at 128 and 1024 beams, every engine, plus batch-1 P50 at 128 beams:

| Model | Engine | R@10 @128 | Validity @128 | R@10 @1024 | Validity @1024 | Batch-1 P50 @128 |
|---|---|---|---|---|---|---|
| tiger-beauty | hf-generate-constrained-fp16 | 0.0542 | 1.000 | 0.0542 | 1.000 | 29.58 ms |
| tiger-beauty | hf-generate-constrained-fp32 (ref) | 0.0526 | 1.000 | 0.0526 | 1.000 | — |
| tiger-sports-120k | hf-generate-constrained-fp16 | 0.0335 | 1.000 | 0.0335 | 1.000 | 29.80 ms |
| tiger-sports-120k | hf-generate-constrained-fp32 (ref) | 0.0348 | 1.000 | 0.0348 | 1.000 | — |
| tiger-toys | hf-generate-constrained-fp16 | 0.0485 | 1.000 | 0.0485 | 1.000 | 29.75 ms |
| tiger-toys | hf-generate-constrained-fp32 (ref) | 0.0492 | 1.000 | 0.0492 | 1.000 | — |
| decoder-beauty | hf-generate-constrained-fp16 | 0.0541 | 1.000 | 0.0541 | 1.000 | 36.36 ms |
| decoder-beauty | prism-shared-constrained-fp16 | 0.0541 | 1.000 | 0.0541 | 1.000 | 34.86 ms |
| decoder-beauty | prism-graph-constrained-fp16 | 0.0541 | 1.000 | 0.0541 | 1.000 | 7.94 ms |
| decoder-beauty | hf-generate-constrained-fp32 (ref) | 0.0538 | 1.000 | 0.0538 | 1.000 | — |
| decoder-sports-120k | hf-generate-constrained-fp16 | 0.0316 | 1.000 | 0.0315 | 1.000 | 36.42 ms |
| decoder-sports-120k | prism-shared-constrained-fp16 | 0.0315 | 1.000 | 0.0315 | 1.000 | 35.03 ms |
| decoder-sports-120k | prism-graph-constrained-fp16 | 0.0315 | 1.000 | 0.0315 | 1.000 | 7.76 ms |
| decoder-sports-120k | hf-generate-constrained-fp32 (ref) | 0.0342 | 1.000 | 0.0342 | 1.000 | — |
| decoder-toys | hf-generate-constrained-fp16 | 0.0439 | 1.000 | 0.0439 | 1.000 | 36.58 ms |
| decoder-toys | prism-shared-constrained-fp16 | 0.0438 | 1.000 | 0.0439 | 1.000 | 35.22 ms |
| decoder-toys | prism-graph-constrained-fp16 | 0.0439 | 1.000 | 0.0439 | 1.000 | 7.76 ms |
| decoder-toys | hf-generate-constrained-fp32 (ref) | 0.0460 | 1.000 | 0.0460 | 1.000 | — |

(fp32 reference rows are quality-only, untimed, as designed.)

## 8. Machine status
The GPU box is **still RUNNING** — it was not shut down. Only the two monitors were stopped (after the benchmark ended); the GPU is idle (0 MiB, 0%), the clone, venv, inputs, runs, and the scratch log at `~/run-log.md` (never committed) are all in place for verification.
