# Fine-tuning recipe and the release generator (100M)

## Questions

The 100M run (`docs/experiments/pretrain-100m.md`) showed that fine-tuning the pretrained model
beats training from scratch by 28-51% Recall@10, but at its recipe (learning rate 3e-4, dropout
0.1, a validation check every 5,000 steps) five of the six runs peaked at the first check and
declined: a 104M model overfits these benchmarks within 5,000 steps, so neither arm was measured
at its best, and the 104M control ended below the 5M one on two benchmarks. This run answers:

1. **Recipe.** Which learning rate and dropout fine-tune the pretrained 100M model best, checked
   every 1,000 steps? This becomes the default of `prism finetune`.
2. **Fair gain.** With each start given its own best recipe, chosen on validation, how much does
   pretraining help, with an error bar from three seeds?
3. **Release.** The generator to publish: the same model and recipe pretrained on all 21 product
   categories with 5-core data, the benchmarks' domains included, for up to 300,000 steps. How
   does it do in domain against popularity?

## Design

**Sweep** (`configs/finetune/`, written by `tools/make_finetune_sweep.py`): on Beauty, Toys and
Sports, from the pretrained 100M checkpoint and from random weights, learning rate 3e-4, 1e-4 or
3e-5 crossed with dropout 0.1 or 0.2: 36 runs. Everything else is the 100M run's fine-tuning
recipe (batch 256, 1,000 warm-up steps, 50,000 steps on Beauty and Toys and 120,000 on Sports at
most), except that validation Recall@10 on 2,000 users is checked every 1,000 steps and a run
stops 8 checks after its best. The pretrained start is the held-out 100M model, which has never
seen the benchmarks' categories, so the test stays clean.

**Choice** (`tools/pick_finetune_recipe.py`): for each start, the recipe with the best validation
Recall@10 relative to that start's best run on each benchmark, averaged over the benchmarks. Test
results play no part in it.

**Seeds**: the chosen recipe of each start runs again with seeds 1 and 2 on each benchmark (12
runs), so each start has three seeds per benchmark. The tool then reports test Recall@10 as mean
and standard deviation, and the gain.

**Release pretrain** (`configs/pretrain/decoder-100m-release.yaml`): decoder-100m's model and
recipe on every product category with 5-core data (`tools/build_pretrain_data.py --set release`),
up to 300,000 steps with patience 8, because decoder-100m was still improving at 150,000. It has
seen the benchmarks' domains, and the 2023 release holds many of the 2014 reviews, so it is never
tested on the 2014 benchmarks; `tools/pretrain.py` skips the zero-shot test for it.

## Speed and utilization

The same fast paths as the 100M run (causal FlashAttention, bfloat16, `torch.compile`, fused AdamW,
length bucketing; see `docs/experiments/pretrain-100m.md`). The GPU stays full by running the
sweep beside the release pretrain:

- Pretraining needs about 58 GB with the whole batch of 1,024 in one pass (`--accumulate 1`, on a
  GPU with 120 GB or more) and about 45 GB with two micro-batches of 512 (80 GB GPUs).
- A fine-tuning run needs about 28 GB.
- `tools/run_finetune_queue.sh` runs jobs from a list, skipping any whose results exist, and
  starts them two minutes apart so they don't all compile at once; later runs then reuse the
  kernels the first ones compiled. Step 4 sizes the number of jobs from the GPU's memory, leaving
  about 10 GB free: 1 beside pretraining and 2 after it on an 80 GB GPU, 2 and 4 on an H200, 4
  and 8 on a B300. Beside pretraining it runs at most 4, because pretraining is the longest job
  and every job beside it slows it down.
- CUDA MPS, where the machine has it, lets the processes' kernels run at the same time.
- `tools/check_gpu.py` (step 2) compiles the 100M model and runs a few training steps before
  anything long starts, so a torch build without kernels for the GPU, a missing C compiler or a
  compile failure shows up in a minute, with the real error.

On the 100M run's H200 a fine-tuning run beside pretraining did about 15 steps/s, and validation
on 2,000 users took about 18 s. A sweep run should take 20-60 minutes there, depending on how long
it keeps improving. Expect the sweep and the seeds to finish within the release pretrain, which at
the 100M run's 6.9 steps/s would take about 12 hours for 300,000 steps on an H200. A B300 should
be faster, but by less than its peak compute suggests: a model this small is limited by kernel
launches and memory traffic more than by matrix throughput. Its first log lines give the real
rate.

## Inputs

In the private Hugging Face repo `sartajbhuvaji/prism-experiment-artifacts`:

- `2026-11-29-all-amazon/codes/`: the v0.2 codes of every 2023 product, checked by
  `2026-11-29-all-amazon/SHA256SUMS`.
- `2026-12-04-pretrain-100m-inputs/`: the 2014 Beauty, Sports and Toys sequences and their v0.2
  semantic IDs, laid out as in the repo, with a `SHA256SUMS` manifest.
- `2026-12-04-pretrain-100m-outputs/models/pretrain/decoder-100m/`: the held-out pretrained
  100M checkpoint the sweep fine-tunes, with a `SHA256SUMS` manifest.

The 5-core rating files come from the public release; step 3 downloads them.

## Steps

```bash
# 0. Environment: Python 3.11-3.13 in a fresh venv, a C compiler and the Python headers (for
#    torch.compile), and the torch and transformers versions of the 100M run. Blackwell GPUs
#    (B200, B300; compute capability 10 and up) need torch's CUDA 13.0 build, which needs driver
#    580 or newer; older GPUs use the CUDA 12.6 build the 100M run used. From the clone, on this
#    branch:
command -v gcc >/dev/null || sudo apt-get install -y build-essential python3-dev
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
cuda=$([ "${cap%%.*}" -ge 10 ] && echo cu130 || echo cu126)
echo "compute capability $cap: torch build $cuda"
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/$cuda
pip install -e ".[dev,hub,embed]" transformers==5.26.0

# 1. Fetch the inputs (HF_TOKEN must be able to write to the artifacts repo: step 8 uploads),
#    put them in place and check them. The three sha256sum commands must print nothing.
#    One --include per pattern: newer hf CLIs take a single value per flag.
hf download sartajbhuvaji/prism-experiment-artifacts --repo-type model \
  --include "2026-11-29-all-amazon/codes/*" --include "2026-11-29-all-amazon/SHA256SUMS" \
  --include "2026-12-04-pretrain-100m-inputs/*" \
  --include "2026-12-04-pretrain-100m-outputs/models/pretrain/decoder-100m/*" \
  --local-dir ~/inputs
mkdir -p data/processed/amazon2023-full-codes models/pretrain
cp -r ~/inputs/2026-11-29-all-amazon/codes data/processed/amazon2023-full-codes/
(cd data/processed/amazon2023-full-codes && \
  grep " ./codes/" ~/inputs/2026-11-29-all-amazon/SHA256SUMS | sha256sum -c --quiet)
cp -r ~/inputs/2026-12-04-pretrain-100m-inputs/data .
sha256sum -c --quiet ~/inputs/2026-12-04-pretrain-100m-inputs/SHA256SUMS
cp -r ~/inputs/2026-12-04-pretrain-100m-outputs/models/pretrain/decoder-100m models/pretrain/
(cd models/pretrain/decoder-100m && sha256sum -c --quiet SHA256SUMS)

# 2. Tests, then the GPU check. All tests must pass, and the check must end with "GPU check
#    passed". If it fails, stop and put its output in the report.
pytest -q
python tools/check_gpu.py

# 3. Download the 5-core files and build the release data, one worker per category (up to 21).
#    The last line must read "collision rate 0.2741, largest group 335, ...".
mkdir -p runs
python tools/build_pretrain_data.py --set release --download \
  --workers $(( $(nproc) < 21 ? $(nproc) : 21 )) | tee runs/build.log

# 4. Monitors, MPS, then the release pretrain. It trains, saves the best checkpoint to
#    models/pretrain/decoder-100m-release/, runs the in-domain test (its log says it skips the
#    zero-shot test) and writes results/pretrain/decoder-100m-release.json. If pretraining fails
#    to start under MPS, stop MPS (echo quit | nvidia-cuda-mps-control), say so in the report and
#    go on without it.
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
command -v nvidia-cuda-mps-control >/dev/null && nvidia-cuda-mps-control -d && echo "MPS started"
nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu \
  --format=csv -l 30 > runs/gpu_monitor.csv 2>&1 &
# Job counts from the GPU's memory: pretraining about 58 GB (45 GB with --accumulate 2), each
# fine-tune about 28 GB, 10 GB left free; at least 1 and at most 4 beside pretraining, at most 8
# after it.
total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
accumulate=$(( total_mib >= 120000 ? 1 : 2 ))
during=$(( (total_mib - (accumulate == 1 ? 60000 : 47000) - 10000) / 28000 ))
during=$(( during < 1 ? 1 : during > 4 ? 4 : during ))
after=$(( (total_mib - 10000) / 28000 )); after=$(( after > 8 ? 8 : after ))
echo "GPU memory ${total_mib} MiB: --accumulate ${accumulate}, ${during} fine-tunes beside" \
  "pretraining, ${after} after"
nohup python tools/pretrain.py --config configs/pretrain/decoder-100m-release.yaml \
  --accumulate "$accumulate" > runs/decoder-100m-release.log 2>&1 &
echo $! > runs/pretrain.pid

# 5. After pretraining's first two "training steps/s" lines (1,000 steps), note the speed and the
#    peak memory (about 58 GB with --accumulate 1, 45 GB with 2).
#    - If it failed inside torch.compile (a traceback through torch._dynamo or torch._inductor),
#      set compile: false in configs/pretrain/decoder-100m-release.yaml, commit, and start step 4
#      again; the sweep configs then need it too (rerun tools/make_finetune_sweep.py after setting
#      it in configs/pretrain/decoder-100m-*-{pretrained,scratch}.yaml, and commit).
#    - If it ran out of GPU memory with --accumulate 1, start step 4 again with --accumulate 2.
#    Then start the sweep beside it, Sports first since its runs are longest. It runs in the
#    background; check on it now and then.
ls configs/finetune/ft-100m-sports-*.yaml configs/finetune/ft-100m-{beauty,toys}-*.yaml \
  > runs/sweep_jobs.txt
nohup tools/run_finetune_queue.sh runs/sweep_jobs.txt "$during" "$after" \
  > runs/sweep_queue.log 2>&1 &
echo $! > runs/sweep.pid

# 6. When the sweep queue log says "queue done" and results/finetune/ holds 36 ft-100m-*.json
#    files: pick the recipes and run their seeds.
ls results/finetune/ft-100m-*.json | wc -l    # must be 36
# The same job counts as step 4 (pretraining may still be running).
total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
during=$(( (total_mib - (total_mib >= 120000 ? 60000 : 47000) - 10000) / 28000 ))
during=$(( during < 1 ? 1 : during > 4 ? 4 : during ))
after=$(( (total_mib - 10000) / 28000 )); after=$(( after > 8 ? 8 : after ))
python tools/pick_finetune_recipe.py --configs > runs/chosen.txt
cat runs/chosen.txt                             # six configs: three per start
awk '{print $1, 1; print $1, 2}' runs/chosen.txt > runs/seed_jobs.txt
nohup tools/run_finetune_queue.sh runs/seed_jobs.txt "$during" "$after" \
  > runs/seed_queue.log 2>&1 &

# 7. When the seed queue log says "queue done": summarise. The test section of
#    results/finetune/recipe.json must be filled in (not null).
python tools/pick_finetune_recipe.py

# 8. When pretraining has written results/pretrain/decoder-100m-release.json: upload the
#    checkpoints to keep, each with a SHA256SUMS manifest, and verify each upload by downloading
#    it again and checking the manifest. Upload the release checkpoint and the six seed-0
#    fine-tunes of the chosen recipes (runs/chosen.txt).
out=2026-12-05-release-100m-outputs
upload() {  # upload LOCAL_DIR
  (cd "$1" && sha256sum $(ls | grep -v '^SHA256SUMS$' | sed 's|^|./|') > SHA256SUMS)
  hf upload sartajbhuvaji/prism-experiment-artifacts "$1" "$out/$1" --repo-type model
  rm -rf ~/verify && hf download sartajbhuvaji/prism-experiment-artifacts --repo-type model \
    --include "$out/$1/*" --local-dir ~/verify
  (cd ~/verify/"$out/$1" && sha256sum -c --quiet SHA256SUMS) && echo "verified $1"
}
upload models/pretrain/decoder-100m-release
for c in $(cat runs/chosen.txt); do upload models/decoder/$(basename "$c" .yaml); done
```

If a fine-tuning run stops with `torch.OutOfMemoryError`, start its queue again after the others
finish (finished runs are skipped); that costs time, not correctness. Fine-tuning runs write
`results/finetune/<name>.json` and their checkpoints to `models/decoder/<name>/`.

## Sanity checks

- `runs/build.log` reports collision rate 0.2741 and largest group 335, and
  `data/processed/amazon2023-5core/release/stats.json` 3,888,823 items (measured locally from
  the same files and codes).
- The pretraining log's first line reports 104,194,304 parameters and vocab 4562, and it prints
  `no zero-shot test: pretrained on All_Beauty, Beauty_and_Personal_Care, Sports_and_Outdoors,
  Toys_and_Games`.
- In-domain `validity` in `results/pretrain/decoder-100m-release.json` is above 0.95. Compare its
  Recall@10 on the 17 categories both models share with the held-out model's
  (`in_domain_test` in `results/pretrain/decoder-100m.json`, mean 0.0274) and say if it is lower;
  the test users differ between the two builds, so small differences are noise.
- Every `ft-100m-*-pre-*` log prints `initialised from models/pretrain/decoder-100m`; no
  `ft-100m-*-scratch-*` log does.
- The runs `ft-100m-*-{pre,scratch}-lr3e-4-d10` are the 100M run's recipe with finer checks. Their
  best validation score should be at least that of `results/baselines/decoder-100m-*.json`.
- For each chosen recipe, say at which step its seed-0 runs had their best validation score. If
  it is the first check (step 1,000), say so: even 1,000 steps would then be too coarse.
- Every results file records `git_dirty: false`.

## What gets committed

- `results/pretrain/decoder-100m-release.json`.
- `results/finetune/`: the 36 sweep results, the 12 seed results and `recipe.json`.
- `handoff/`: copies of `runs/*.log`, `runs/chosen.txt` and `runs/gpu_monitor.csv` with local
  paths replaced by `~`, and `handoff/REPORT.md` (below). Removed before the branch is merged.

Nothing under `data/`, `models/` or `runs/`; the checkpoints go to the artifacts repo in step 8.

`handoff/REPORT.md` gives: the GPU, driver, torch and transformers versions, and the output of
`tools/check_gpu.py`; the job counts step 4 chose; wall times of the
build, the release pretrain (training and tests separately), the sweep, the seeds and the
uploads; training speed and peak memory of pretraining and of a fine-tuning run; mean GPU
utilization over the whole session and during pretraining (from `runs/gpu_monitor.csv`); whether
`compile: false` or `--accumulate 2` was needed and whether MPS was on; the release pretrain's
stopping step and best validation step; the sweep table (each start's six recipes with their
relative score and per-benchmark validation Recall@10, from `recipe.json`); the chosen recipes;
test Recall@10 per benchmark for each start as mean and standard deviation over three seeds, and
the gain; every sanity check with pass or fail; any out-of-memory reruns; and each uploaded folder
with its verification result.

## Results

All numbers are from `results/pretrain/decoder-100m-release.json` and `results/finetune/` (the 36
sweep runs, the 12 seed runs and `recipe.json`), run with a clean tree at commit `4bf5415` (the
pretraining and the sweep) and `725fbf7` (the seeds, which only adds a results file to it), on one
B300 (torch 2.14.1+cu130, transformers 5.26.0). `torch.compile` stayed on, pretraining ran the
whole batch in one pass (`--accumulate 1`) at a peak of 57.6 GB, CUDA MPS was on, and nothing ran
out of memory. From the start of pretraining to the last seed run took 21 h 21 min; GPU
utilization averaged 98.4% while pretraining ran and 91.2% after it (30-second samples).

Three fixes came out of the run, two committed:

- `tools/check_gpu.py` failed on the B300 because the GPU reports compute capability 10.3
  (`sm_103`) while the CUDA 13.0 build lists only `sm_100`, whose kernels run on it. The check now
  runs a matrix product before it gives up.
- `tools/run_finetune_queue.sh` had lost its executable bit.
- Four fine-tunes beside pretraining were too many. Pretraining alone did about 16.7 steps/s, and
  about 8 with four fine-tunes beside it; with three and with two it still lost more than a
  third. The queue was restarted with fewer jobs beside it, down to one, and went to eight once
  pretraining had finished. That finished pretraining in 6 h 53 min of training but left the
  sweep to run for another 10 hours. Killed runs left no results file and ran again from the
  start.

### Release pretrain

It stopped on patience at step 200,000 of 300,000 (204.8M examples, 2.43 epochs), with its best
validation Recall@10 at step 160,000. Validation Recall@10 on 5,000 sequences, every other check:

| step | 10k | 30k | 50k | 70k | 90k | 110k | 130k | 150k | 160k | 170k | 180k | 190k | 200k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall@10 | 0.0080 | 0.0128 | 0.0134 | 0.0138 | 0.0162 | 0.0150 | 0.0168 | 0.0188 | **0.0206** | 0.0178 | 0.0194 | 0.0182 | 0.0190 |

Training loss was still falling slowly (2.30 at 10k, 1.94 at 100k, 1.89 at 160k, 1.83 at 200k),
so validation plateaued before training loss did.

Test Recall@10 on 2,000 sequences per category (253 for All_Beauty, which has no more), against
the full 3.9M-item catalog, with the category's most popular training items as the baseline. The
last column is the held-out 100M model (`results/pretrain/decoder-100m.json`), which was trained
on 17 of these categories and tested on other users of them:

| category | release | most popular | held-out 100M |
|---|---:|---:|---:|
| All_Beauty | 0.0000 | 0.0119 | |
| Arts_Crafts_and_Sewing | 0.0205 | 0.0090 | 0.0185 |
| Automotive | 0.0105 | 0.0050 | 0.0110 |
| Baby_Products | 0.0200 | 0.0195 | 0.0165 |
| Beauty_and_Personal_Care | 0.0185 | 0.0085 | |
| Cell_Phones_and_Accessories | 0.0175 | 0.0085 | 0.0165 |
| Clothing_Shoes_and_Jewelry | 0.0165 | 0.0130 | 0.0110 |
| Electronics | 0.0275 | 0.0150 | 0.0235 |
| Grocery_and_Gourmet_Food | 0.0250 | 0.0145 | 0.0230 |
| Health_and_Household | 0.0160 | 0.0100 | 0.0190 |
| Home_and_Kitchen | 0.0075 | 0.0050 | 0.0060 |
| Industrial_and_Scientific | 0.0245 | 0.0155 | 0.0200 |
| Musical_Instruments | 0.0320 | 0.0255 | 0.0345 |
| Office_Products | 0.0205 | 0.0105 | 0.0205 |
| Patio_Lawn_and_Garden | 0.0160 | 0.0075 | 0.0155 |
| Pet_Supplies | 0.0235 | 0.0100 | 0.0250 |
| Software | 0.1425 | 0.0605 | 0.1545 |
| Sports_and_Outdoors | 0.0140 | 0.0040 | |
| Tools_and_Home_Improvement | 0.0070 | 0.0065 | 0.0100 |
| Toys_and_Games | 0.0120 | 0.0040 | |
| Video_Games | 0.0450 | 0.0185 | 0.0400 |
| **mean** | **0.0257** | **0.0135** | |

**Question 3.** The release model beats popularity in 20 of 21 categories, at 1.9 times its mean
(0.0187 against 0.0111 without Software; medians 0.0185 against 0.0100), and 99.996% of its beams
are real items. The exception is All_Beauty, where it gets none of 253 test users right and
popularity gets about three. On the 17 categories both models cover, its mean is 0.0278 against
the held-out model's 0.0274: adding four categories, and 14M more ratings (125.1M against 111.2M), cost nothing there.

The checkpoint on the artifacts repo was downloaded again and tested from scratch: the 21
categories' scores matched these exactly.

### Fine-tuning sweep

Validation Recall@10 on every validation user, and the relative score that picks the recipe (the
mean over the benchmarks of each run's score divided by that start's best on the benchmark):

| start | lr | dropout | relative score | Beauty | Toys | Sports |
|---|---:|---:|---:|---:|---:|---:|
| pretrained | 1e-4 | 0.2 | **1.0000** | 0.0887 | 0.0809 | 0.0512 |
| pretrained | 3e-5 | 0.1 | 0.9803 | 0.0876 | 0.0805 | 0.0490 |
| pretrained | 3e-5 | 0.2 | 0.9731 | 0.0857 | 0.0782 | 0.0504 |
| pretrained | 1e-4 | 0.1 | 0.9723 | 0.0871 | 0.0779 | 0.0497 |
| pretrained | 3e-4 | 0.2 | 0.9588 | 0.0852 | 0.0785 | 0.0483 |
| pretrained | 3e-4 | 0.1 | 0.9196 | 0.0839 | 0.0771 | 0.0440 |
| random | 1e-4 | 0.2 | **0.9972** | 0.0776 | 0.0659 | 0.0410 |
| random | 3e-4 | 0.2 | 0.9858 | 0.0743 | 0.0664 | 0.0411 |
| random | 1e-4 | 0.1 | 0.9583 | 0.0742 | 0.0614 | 0.0409 |
| random | 3e-4 | 0.1 | 0.9531 | 0.0728 | 0.0650 | 0.0387 |
| random | 3e-5 | 0.2 | 0.9530 | 0.0758 | 0.0630 | 0.0384 |
| random | 3e-5 | 0.1 | 0.9108 | 0.0698 | 0.0590 | 0.0388 |

**Question 1.** Learning rate 1e-4 with dropout 0.2 is best for both starts, and it is now the
default of `prism finetune`. The old recipe (3e-4, dropout 0.1) is last for the pretrained start.
Dropout 0.2 beats 0.1 in five of the six pairs of start and learning rate. The seed-0 runs of the chosen recipe had
their best validation at steps 15k, 11k and 16k (pretrained; Beauty, Toys, Sports) and 7k, 9k
and 13k (random), never at the first check: checks every 1,000 steps are fine enough. Every
`lr3e-4-d10` run's best validation score on 2,000 users is at least that of the 100M run's
matching fine-tune.

### Pretrained against random start, three seeds

Test on every user, unconstrained, chosen recipe, mean ± standard deviation over seeds 0-2:

| benchmark | start | Recall@5 | Recall@10 | NDCG@10 | best validation steps |
|---|---|---:|---:|---:|---|
| Beauty | pretrained | 0.0456 | 0.0659 ± 0.0002 | 0.0384 | 15k, 10k, 13k |
| Beauty | random | 0.0388 | 0.0576 ± 0.0020 | 0.0327 | 7k, 5k, 7k |
| Toys | pretrained | 0.0402 | 0.0588 ± 0.0007 | 0.0337 | 11k, 12k, 16k |
| Toys | random | 0.0301 | 0.0460 ± 0.0023 | 0.0257 | 9k, 7k, 11k |
| Sports | pretrained | 0.0256 | 0.0393 ± 0.0014 | 0.0213 | 16k, 18k, 17k |
| Sports | random | 0.0198 | 0.0306 ± 0.0013 | 0.0166 | 13k, 11k, 8k |

**Question 2.** Pretraining adds 14.4% Recall@10 on Beauty, 27.8% on Toys and 28.4% on Sports,
each gap four to six times the larger seed standard deviation. That is less than the 28-51% of the 100M run, and the
difference is the control: with its own recipe and finer checks the random start gained far more
(Beauty 0.0466 to 0.0576, Toys 0.0339 to 0.0460, Sports 0.0291 to 0.0306) than the pretrained
start (0.0604 to 0.0659, 0.0513 to 0.0588, 0.0371 to 0.0393). These are the fair numbers.

The pretrained runs are the best this repo has produced on all three benchmarks. Against the
TIGER paper's 0.0648, 0.0712 and 0.0400, Beauty is now above it, Sports within 0.0007 and Toys
0.012 below.

### What this says

- The released generator is as good as the held-out one where they overlap, beats popularity in
  every category but the smallest, and stopped on its own at 200,000 steps, so a longer budget
  would likely not have helped at this size and learning rate.
- Fine-tuning a 104M model on these benchmarks wants a lower learning rate and more dropout than
  the 5M recipe it inherited, and early checks: the chosen recipe's runs peaked between 5,000 and
  18,000 steps.
- The pretraining gain survives a fair comparison with seeds, at 14-28%.
- For the next run on a B300: one fine-tune beside pretraining, not four, and more after it.
