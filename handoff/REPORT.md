# The 100M pretraining run: report

Everything below comes from running the branch's runbook, `docs/experiments/pretrain-100m.md`,
in a clean checkout of 0428cd4 on a single-GPU machine, on 2026-12-04/05 (UTC). No fallback
was needed, so no config changed and every results file records `git_dirty: false` at 0428cd4.

## Machine and software

- GPU: NVIDIA H200, 141 GB, driver 580.196.07; 24 CPU cores, 235 GB RAM.
- torch 2.14.1+cu126 (CUDA 12.6), transformers 5.26.0, Python 3.13.18.
- CUDA MPS was on for the whole run (started before pretraining; nothing failed under it).
- No fallbacks: `torch.compile` worked, pretraining ran with `--accumulate 1` (the whole batch
  of 1,024 in one pass, as the runbook prescribes for a GPU with 120 GB or more), gradient
  checkpointing stayed off, and no run went out of memory, so there were no out-of-memory reruns.

## Wall times

| Stage | Start | End | Wall |
|---|---|---|---|
| Input download, placement, checksums | 15:47:25 | ~15:48:30 | ~1 min |
| Tests (`pytest -q`, all pass) | | | 20 s |
| Data build (incl. the 7.3 GB 5-core download) | 15:48:38 | 15:49:48 | 70 s |
| Pretraining + in-domain/zero-shot tests | 15:51:48 | 22:21:18 | 6h 29m 30s |
| — training, incl. the 30 validation checks | | | 6h 16m 05s (22,565 s) |
| — startup + catalog build | | | 22 s |
| — tests and checkpoint save | | | ~13 min (in-domain decoding 137 s, zero-shot 628 s) |
| Control beauty-scratch, beside pretraining | 15:59:17 | 17:23:39 | 1h 24m 22s |
| Control toys-scratch, beside pretraining | 17:23:39 | 19:39:57 | 2h 16m 18s |
| Control sports-120k-scratch, beside pretraining | 19:39:57 | 21:45:48 | 2h 05m 51s |
| Fine-tunes, three at a time | 22:21:18 | 00:15:01 | 1h 53m 43s |
| — beauty-pretrained | 22:21:18 | 23:57:58 | 1h 36m 40s |
| — toys-pretrained | 22:21:18 | 23:57:58 | 1h 36m 40s |
| — sports-120k-pretrained | 22:21:18 | 00:15:01 | 1h 53m 43s |
| Total, input download to the last fine-tune | 15:47:25 | 00:15:01 | 8h 27m 36s |

The controls ran alongside pretraining from 8 minutes after it started, one after another, so
they filled the gaps pretraining's validation checks left; the GPU was busy from 15:51 to 00:15.

## Speed and utilization

- Pretraining: 6.9 training steps/s at the end (pure training time, cumulative), peak memory
  57.6 GB. 150,000 steps in 22,565 s of training time; 6.4 steps/s over wall time.
- Controls: 15.6 / 15.8 / 16.0 training steps/s (beauty / toys / sports-120k), peak 28.17 GB each.
- Fine-tunes: 13.8 / 13.9 / 17.1 training steps/s (beauty / toys / sports-120k; sports finished
  alone and sped up), peak 28.17 GB each.
- Mean GPU utilization over the 30 s samples in `gpu_monitor.csv`: 98.5% during pretraining
  (15:51:48-22:21:18) and 98.0% during fine-tuning (22:21:18-00:15:01). Machine memory peak
  102.8 GiB (the three fine-tunes together). Mean power 663 W, max 701 W, max temperature 75 C.
- Disk stayed around 5% used; no swapping.

## Pretraining

- Ran the full 150,000 steps (`max_steps`; patience 6 never triggered), about 2.05 epochs.
- Best validation was the last check: step 150,000, valid recall@10 0.0232, validity 1.000.
- Final training loss 1.8587.
- The checkpoint is in `models/pretrain/decoder-100m/` on the machine and was uploaded to
  `sartajbhuvaji/prism-experiment-artifacts` under
  `2026-12-04-pretrain-100m-outputs/models/pretrain/decoder-100m/` with a `SHA256SUMS` manifest;
  a re-download of the folder verified all five checksums.

## Sanity checks

| Check | Result |
|---|---|
| `runs/build.log` matches the 5M build | PASS: 3,362,571 items, 12,073,759 sequences, 111,173,891 ratings, 74,952,614 training examples, collision rate 0.2804, largest group 335 |
| Pretraining log's first line | PASS: 104,194,304 parameters, vocab 4562 |
| Validity at the first validation check above 0.9 | PASS: 0.9918 |
| In-domain `validity` above 0.95 | PASS: 0.99996 |
| Constrained zero-shot validity 1.0 on all three benchmarks | PASS: 1.000 x3 |
| Training loss below the 5M final 2.3 | PASS: 1.8587, first below at the 10,000-step check (2.2671) |
| Every `*-pretrained` log prints `initialised from models/pretrain/decoder-100m` | PASS: 3/3 |
| No `*-scratch` log prints it | PASS: 0/3 |
| Every results file records `git_dirty: false` | PASS: 7/7 at 0428cd4 |
| Out-of-memory reruns | none |

## Headline numbers

In domain (held-out purchases, the full pretraining catalog, mean over the 17 categories,
2,000 users per category):

| | recall@10 | ndcg@10 |
|---|---|---|
| Pretrained 100M | 0.0274 | 0.0151 |
| Per-category popularity | 0.0159 | 0.0081 |
| 5M run | 0.0146 | |

Question 1: at 100M the model clearly beats per-category popularity in domain (0.0274 against
0.0159), where the 5M model was level with it.

Zero-shot on the 2014 benchmarks, constrained to each benchmark's catalog, every test user
(unconstrained is ~0, as at 5M):

| Benchmark | Pretrained 100M | 5M | Popularity |
|---|---|---|---|
| Beauty | 0.0024 | 0.0028 | 0.0112 |
| Sports | 0.0027 | 0.0017 | 0.0090 |
| Toys | 0.0031 | 0.0033 | 0.0089 |

Question 2: no. Constrained zero-shot recall stays far below popularity on all three benchmarks;
only Sports moved above its 5M value.

Fine-tuning, test Recall@10 (unconstrained, the 5M run's setup):

| Benchmark | Pretrained | From scratch | Gain | 5M pretrained / scratch |
|---|---|---|---|---|
| Beauty | 0.0604 | 0.0466 | +29.6% | 0.0564 / 0.0529 (+6.6%) |
| Toys | 0.0513 | 0.0339 | +51.3% | 0.0444 / 0.0403 (+10.2%) |
| Sports | 0.0371 | 0.0291 | +27.5% | 0.0274 / 0.0263 (+4.2%) |

Question 3: yes, on all three benchmarks, and by much more than at 5M (27-51% against 4-10%).

## Notes and oddities

- Every fine-tune and control peaked at its first or an early validation check and declined
  after: the 104M model overfits the 2014 benchmarks quickly, and pretraining's value is mostly
  the level it starts from. Best validation steps: beauty-pretrained 5,000 (0.0800),
  toys-pretrained 5,000 (0.0755), sports-pretrained 5,000 (0.0430), beauty-scratch 5,000 (0.0600),
  toys-scratch 35,000 (0.0545), sports-scratch 5,000 (0.0430). The two sports runs stopped at
  45,000 steps (patience 8) with the same best value, 0.0430 at step 5,000 — the same validation
  set, coincidentally equal to four decimals; their test results differ clearly (0.0371 vs 0.0291).
- The 100M from-scratch controls are not uniformly better than the 5M ones: worse on Beauty
  (0.0466 against 0.0529) and Toys (0.0339 against 0.0403), better on Sports (0.0291 against
  0.0263).
- The runbook's step-1 download command fetched only 8 of the 60 input files: the installed hf
  CLI takes one value per `--include` (it printed "Ignoring `--include` since filenames have been
  explicitly set"). One `--include` per pattern fetched all 60 files, and the checksums passed.
- No NaNs, no stalls, no throttling.

## Files

- `results/pretrain/decoder-100m.json` and the six `results/baselines/decoder-100m-*.json`,
  committed with this report.
- `handoff/`: `build.log`, `decoder-100m.log`, the six fine-tune and control logs, and
  `gpu_monitor.csv`, all with local paths replaced by `~`, and this report.
