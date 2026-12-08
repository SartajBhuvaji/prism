# Release run report: 100M decoder on a Blackwell GPU

Run of `docs/experiments/finetune-and-release.md` on an NVIDIA B300 (275 GB), driver 580.196.11,
torch 2.14.1+cu130, transformers 5.26.0. `tools/check_gpu.py` output:

```
compiled the loss in 21 s
compiled the training step in 39 s
25.5 steps/s at batch 256 x 112 tokens, peak 15.5 GB; loss 6.906 -> 0.071
GPU check passed
```

## Job counts, speed and utilization

Step 4's formula on 275040 MiB gave `--accumulate 1`, DURING=4, AFTER=8. The beside count was
lowered as the run progressed, each time because pretraining's rate dropped more than a third:

| Time (UTC) | Beside count | Reason (measured pretrain steps/s) |
| --- | --- | --- |
| 20:13 | 4 | initial value from memory sizing |
| 20:38 | 3 | 16.7 solo fell to 8.3 with 4 beside |
| 21:40 | 2 | solo 11.6 fell to 6.8 with 3 beside |
| 22:56 | 1 | wall-rate measurements: solo 13.3, 2-beside 6.5, 3-beside 5.0 |
| 02:58 | 8 | pretraining finished; queue switched to AFTER automatically |

Pretraining alone ran at 16.7 steps/s steady (11.6-13.3 in later solo intervals), 8-13 steps/s
while fine-tunes ran beside it. Fine-tuning runs did 8-15 steps/s each at 8-up (25.5 steps/s
alone at GPU-check time). Peak memory: 57.59 GB pretraining, 28.17 GB per fine-tuning run,
274 GB total at 8-up. `torch.compile` stayed on throughout; CUDA MPS was on; `--accumulate 2`
was never needed; no run died of GPU memory.

Mean GPU utilization from `runs/gpu_monitor.csv`: 98.4% during the pretraining phase, 89.4%
after it, 92.8% over the whole session (which includes ~15 idle minutes before pretraining
started).

## Wall times

| Stage | Wall |
| --- | --- |
| Data build (21 workers) | ~2 min (read 47 s, write 67 s, downloads inside; catalog 35 s) |
| Release pretrain | 19:53 -> 02:50, train_seconds 6.88 h incl. 40 evals, then the 21-category in-domain test |
| Sweep queue | first start 20:13, "queue done" 12:45 (~16.5 h, includes the beside-count rebalances) |
| Seed queue | 13:53 -> 17:10 (~3.3 h at 8-up) |
| Uploads (7 checkpoints) | ~1 min each incl. re-download verification |

Pretraining stopped at step 200,000 on patience (best validation at step 160,000, recall@10
0.0206), short of the 300,000-step budget.

## Sweep

Validation Recall@10 of all 36 runs (seed 0):

| start | benchmark | lr | dropout | valid Recall@10 |
| --- | --- | --- | --- | --- |
| pre | beauty | lr1e-4 | d10 | 0.0871 |
| pre | beauty | lr1e-4 | d20 | 0.0887 |
| pre | beauty | lr3e-4 | d10 | 0.0839 |
| pre | beauty | lr3e-4 | d20 | 0.0852 |
| pre | beauty | lr3e-5 | d10 | 0.0876 |
| pre | beauty | lr3e-5 | d20 | 0.0857 |
| pre | sports-120k | lr1e-4 | d10 | 0.0497 |
| pre | sports-120k | lr1e-4 | d20 | 0.0512 |
| pre | sports-120k | lr3e-4 | d10 | 0.0440 |
| pre | sports-120k | lr3e-4 | d20 | 0.0483 |
| pre | sports-120k | lr3e-5 | d10 | 0.0490 |
| pre | sports-120k | lr3e-5 | d20 | 0.0504 |
| pre | toys | lr1e-4 | d10 | 0.0779 |
| pre | toys | lr1e-4 | d20 | 0.0809 |
| pre | toys | lr3e-4 | d10 | 0.0771 |
| pre | toys | lr3e-4 | d20 | 0.0785 |
| pre | toys | lr3e-5 | d10 | 0.0805 |
| pre | toys | lr3e-5 | d20 | 0.0782 |
| scratch | beauty | lr1e-4 | d10 | 0.0742 |
| scratch | beauty | lr1e-4 | d20 | 0.0776 |
| scratch | beauty | lr3e-4 | d10 | 0.0728 |
| scratch | beauty | lr3e-4 | d20 | 0.0743 |
| scratch | beauty | lr3e-5 | d10 | 0.0698 |
| scratch | beauty | lr3e-5 | d20 | 0.0758 |
| scratch | sports-120k | lr1e-4 | d10 | 0.0409 |
| scratch | sports-120k | lr1e-4 | d20 | 0.0410 |
| scratch | sports-120k | lr3e-4 | d10 | 0.0387 |
| scratch | sports-120k | lr3e-4 | d20 | 0.0411 |
| scratch | sports-120k | lr3e-5 | d10 | 0.0388 |
| scratch | sports-120k | lr3e-5 | d20 | 0.0384 |
| scratch | toys | lr1e-4 | d10 | 0.0614 |
| scratch | toys | lr1e-4 | d20 | 0.0659 |
| scratch | toys | lr3e-4 | d10 | 0.0650 |
| scratch | toys | lr3e-4 | d20 | 0.0664 |
| scratch | toys | lr3e-5 | d10 | 0.0630 |
| scratch | toys | lr3e-5 | d20 | 0.0590 |

Chosen recipes (`runs/chosen.txt`, validation-based): **both starts** lr 1e-4, dropout 0.2
(pretrained relative score 1.0, scratch 0.9972).

Seed-0 runs of the chosen recipes had their best validation at: beauty pre step 15,000
(0.0945), sports pre 16,000 (0.0555), toys pre 11,000 (0.0865), beauty scratch 7,000 (0.0790),
sports scratch 13,000 (0.0450), toys scratch 9,000 (0.0670) — none at the first check.

## Test results (3 seeds per start, `recipe.json`)

| benchmark | pretrained | scratch | gain |
| --- | --- | --- | --- |
| beauty | 0.0659 ± 0.0002 | 0.0576 ± 0.0020 | +14.4% |
| sports | 0.0393 ± 0.0014 | 0.0306 ± 0.0013 | +28.4% |
| toys | 0.0588 ± 0.0007 | 0.0460 ± 0.0023 | +27.8% |

## Sanity checks

1. Build stats — pass (collision rate 0.2741, largest group 335; stats.json 3,888,823 items).
2. Pretrain first line and zero-shot skip — pass (104,194,304 parameters, vocab 4562; "no
   zero-shot test: pretrained on All_Beauty, ...").
3. In-domain validity — pass (0.99996 > 0.95). Over the 17 categories shared with the held-out
   model the release mean Recall@10 is 0.0278 against 0.0274 held-out: not lower.
4. Initialisation — pass (all 24 `*-pre-*` logs print "initialised from
   models/pretrain/decoder-100m"; none of the 24 scratch logs do).
5. Recipe runs vs baselines — pass. Best validation of the lr3e-4-d10 runs against the held-out
   100M run's test Recall@10: beauty pre 0.0890 vs 0.0604, beauty scratch 0.0715 vs 0.0466,
   sports pre 0.0475 vs 0.0371, sports scratch 0.0435 vs 0.0291, toys pre 0.0785 vs 0.0513,
   toys scratch 0.0625 vs 0.0339.
6. Best-validation steps — none at the first check (values above).
7. `git_dirty` — pass for all 49 result files this run wrote. (Older committed files under
   `results/baselines/`, `results/tokenizer/` etc. predate this run and were not touched; a few
   of them recorded `true` or no flag under an older schema.)

No checksum failures, no out-of-memory reruns, no numerical sanity failure.

## Uploads (each manifest-uploaded, re-downloaded and SHA256-verified)

- models/pretrain/decoder-100m-release — verified
- models/decoder/ft-100m-beauty-pre-lr1e-4-d20 — verified
- models/decoder/ft-100m-sports-120k-pre-lr1e-4-d20 — verified
- models/decoder/ft-100m-toys-pre-lr1e-4-d20 — verified
- models/decoder/ft-100m-beauty-scratch-lr1e-4-d20 — verified
- models/decoder/ft-100m-sports-120k-scratch-lr1e-4-d20 — verified
- models/decoder/ft-100m-toys-scratch-lr1e-4-d20 — verified

## Problems hit and fixed

1. Torch's CUDA build did not advertise the GPU's architecture in its kernel list.
   Cause: compute capability 10.3 absent from the arch list the build reports. Change: probe
   the GPU kernels before use. Commit 1e59092.
2. `tools/run_finetune_queue.sh` was not executable on the box, so the queue failed with
   "Permission denied". Change: chmod +x. Commit 4bf5415.
3. Pretraining slowed more than a third with 4 fine-tunes beside it (16.7 -> 8.3 steps/s).
   Change: restarted the queue with 3 beside (logged in `runs/sweep_queue.log`; no code change).
4. A queue restart while the old supervisor's children still ran produced duplicate jobs,
   because the script counts only its own children. Change: killed the orphaned jobs and let the
   fresh supervisor own every run; killed runs have no results file and so re-run. No commit.
5. A restart wrapper ran without the venv (`python: command not found`). Change: activate the
   venv in the wrapper. No commit.
6. Pretraining still lost more than a third at 3 and at 2 beside. Change: measured the regimes
   (solo 13.3, 2-beside 6.5, 3-beside 5.0 steps/s) and dropped to 2, then 1, beside pretraining,
   staying at 8 once it finished. Logged with the measurements in `runs/sweep_queue.log`.
   The trade bought pretraining's early finish (6.9 h) at the price of a slower sweep queue.
