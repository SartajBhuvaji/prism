# Cross-category pretraining at 100M parameters

## Question

The 5M run (`docs/experiments/pretrain-5m.md`) showed the pipeline works but the model is too
small: it stopped improving after a quarter of an epoch, ended level with per-category popularity
in domain, and fine-tuning from it beat training from scratch by only 4-10% Recall@10 on one seed.
This run asks the same three questions with a 104M-parameter decoder:

1. In domain: does Recall@10 on held-out purchases clearly beat per-category popularity
   (5M: 0.0146 against 0.0159)?
2. Zero-shot, constrained to each benchmark's catalog: does it get closer to popularity
   (5M: 0.0028 / 0.0017 / 0.0033 against 0.0112 / 0.0090 / 0.0089 on Beauty / Sports / Toys)?
3. Transfer: does fine-tuning the pretrained model beat the same 104M model trained from scratch
   on each benchmark, and by more than at 5M?

## Model

`configs/pretrain/decoder-100m.yaml`: Qwen3 blocks, hidden size 768, 16 layers, 12 query and 4 KV
heads of width 64, MLP width 2,048, 104,194,304 parameters with the 4,562-token vocabulary. No
dropout. Batch 1,024 as two accumulated micro-batches of 512, bfloat16, learning rate 3e-4 with
4,000 warm-up steps and inverse square root decay, up to 150,000 steps (about two epochs),
validation Recall@10 with 20 beams on 5,000 sequences every 5,000 steps, stopping after 6 checks
without improvement.

Why two micro-batches: the activations kept for the backward pass, counted on the CPU with
autograd hooks, come to about 81.5 MB per row at the longest row (108 tokens: 20 history items),
17 MB at 23 tokens. With length bucketing the median batch is 28 tokens wide but about 9% of
batches are full width, and a full-width batch of 1,024 needs about 84 GB, more than an H100's
80 GB. Micro-batches of 512 need about 42 GB, plus 1.7 GB for the weights, gradients and Adam
state and up to 11 GB of cache during validation beam search. The summed gradients equal those of
one batch of 1,024 (a test checks this), so the recipe is unchanged. On a GPU with 120 GB or
more, such as an H200, the whole batch fits in one pass and step 4 runs with `--accumulate 1`,
which gives the same result with larger kernels.

Fine-tuning (`configs/pretrain/decoder-100m-{beauty,toys,sports-120k}-pretrained.yaml`) uses the
5M recipe (dropout 0.1, batch 256, 50,000 steps for Beauty and Toys and 120,000 for Sports,
patience 5 and 8) at learning rate 3e-4. The controls (`decoder-100m-*-scratch.yaml`) are the
same runs from random weights.

## Speed and utilization

The run is long, so the training step uses what the GPU offers (`prism.train.tiger`):

- **Causal FlashAttention.** Batches are padded on the right, so under the causal mask no real
  token attends to padding and the padding mask can be dropped without changing the loss (a test
  checks it against the model's own masked loss). With no mask, scaled-dot-product attention
  takes PyTorch's built-in FlashAttention kernel instead of the slower masked one, and stores no
  attention matrix for the backward pass.
- **bfloat16** autocast (`amp_dtype: bfloat16`), with no loss scaling.
- **`torch.compile`** of the training step (`compile: true`), which fuses the norms, SwiGLU and
  rotary embeddings into fewer kernels. Widths are padded to multiples of 16, so it compiles
  about seven shapes; the first steps of each are slow.
- **Fused AdamW** and TF32 for the float32 matrix products.
- **Only labelled positions** go through the vocabulary projection, and batches are sorted by
  length within runs of 128 micro-batches, so most of the padding is gone.

The CPU's jobs are building the dataset (one process per category, so use every core) and
building batches, which happens in a background thread and takes a few milliseconds per batch,
far below a 104M training step. Beam search during validation is GPU work driven from Python, one
core per process.

The from-scratch controls do not need the pretrained model, so they run beside pretraining
(step 5): from the start on a GPU with 120 GB or more, and on an 80 GB GPU only if pretraining
leaves it under 90% busy. Pretraining stops every 5,000 steps for validation beam search, which
is Python-driven and leaves the GPU partly idle; a control fills those gaps. CUDA MPS, where the
machine has it, lets the processes' kernels run at the same time rather than taking turns.
Fine-tuning then runs three at a time on 120 GB or more (step 6). On an H200 the GPU should
never be idle from the start of pretraining to the last fine-tuning run.

## Inputs

In the private Hugging Face repo `sartajbhuvaji/prism-experiment-artifacts`:

- `2026-11-29-all-amazon/codes/`: the v0.2 codes of every 2023 product (52 files, 263 MB),
  checked by `2026-11-29-all-amazon/SHA256SUMS`.
- `2026-12-04-pretrain-100m-inputs/`: the 2014 Beauty, Sports and Toys sequences and their v0.2
  semantic IDs (`a23-products-L4.npy`), laid out as in the repo, with a `SHA256SUMS` manifest.

The 5-core rating files (7.3 GB) come from the public release; step 3 downloads them.

## Steps

```bash
# 0. Environment: Python 3.11-3.13 in a fresh venv and a CUDA build of torch for the machine's
#    driver (the 5M run used torch 2.14.1+cu126 and transformers 5.24.1), then, from the clone,
#    on this branch:
pip install -e ".[dev,hub,embed]"

# 1. Fetch the inputs (needs a read token for the artifacts repo in HF_TOKEN), put them in place
#    and check them. Both sha256sum commands must print nothing.
#    One --include per pattern: newer hf CLIs take a single value per flag and would fetch only
#    part of the inputs.
hf download sartajbhuvaji/prism-experiment-artifacts --repo-type model \
  --include "2026-11-29-all-amazon/codes/*" --include "2026-11-29-all-amazon/SHA256SUMS" \
  --include "2026-12-04-pretrain-100m-inputs/*" --local-dir ~/pretrain-inputs
mkdir -p data/processed/amazon2023-full-codes
cp -r ~/pretrain-inputs/2026-11-29-all-amazon/codes data/processed/amazon2023-full-codes/
(cd data/processed/amazon2023-full-codes && \
  grep " ./codes/" ~/pretrain-inputs/2026-11-29-all-amazon/SHA256SUMS | sha256sum -c --quiet)
cp -r ~/pretrain-inputs/2026-12-04-pretrain-100m-inputs/data .
sha256sum -c --quiet ~/pretrain-inputs/2026-12-04-pretrain-100m-inputs/SHA256SUMS

# 2. Tests. All must pass.
pytest -q

# 3. Download the 5-core files and build the pretraining data with one worker per category (up
#    to 17; each holds one category's ratings, Clothing's needing several GB), about 2 minutes once
#    downloaded. The last line must read "collision rate 0.2804, largest group 335, 74,952,614
#    training examples".
mkdir -p runs
python tools/build_pretrain_data.py --download --workers $(( $(nproc) < 17 ? $(nproc) : 17 )) \
  | tee runs/build.log

# 4. Monitors, then pretraining. It trains, saves the best checkpoint to
#    models/pretrain/decoder-100m/, runs the in-domain and zero-shot tests and writes
#    results/pretrain/decoder-100m.json.
#    GPU size decides two things:
#    - Micro-batches. On a GPU with 120 GB or more (H200: 141 GB) the whole batch of 1,024 fits in
#      one pass (about 80 GB of activations at the longest batches), so it runs with
#      --accumulate 1: the same batch and result, with bigger kernels. On an 80 GB GPU it keeps
#      the config's two micro-batches of 512. The flag is recorded in the results file.
#    - CUDA MPS. Step 5 runs other jobs beside pretraining; MPS lets their kernels run at the same
#      time instead of taking turns. Start it if the tool is there. If pretraining then fails to
#      start, stop MPS (echo quit | nvidia-cuda-mps-control), say so in the report, and go on
#      without it.
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
command -v nvidia-cuda-mps-control >/dev/null && nvidia-cuda-mps-control -d && echo "MPS started"
nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu \
  --format=csv -l 30 > runs/gpu_monitor.csv 2>&1 &
total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
accumulate=$(( total_mib >= 120000 ? 1 : 2 ))
echo "GPU memory ${total_mib} MiB: --accumulate ${accumulate}"
nohup python tools/pretrain.py --config configs/pretrain/decoder-100m.yaml \
  --accumulate "$accumulate" > runs/decoder-100m.log 2>&1 &

# 5. After the first two "training steps/s" lines (1,000 steps), note the speed and the peak
#    memory they print: expected at most about 45 GB with --accumulate 2, about 85 GB with 1.
#    - If it failed inside torch.compile (a traceback through torch._dynamo or torch._inductor),
#      set compile: false in configs/pretrain/decoder-100m.yaml, commit that, and start step 4
#      again.
#    - If it ran out of GPU memory with --accumulate 1, start step 4 again with --accumulate 2.
#      If it runs out with 2, set gradient_checkpointing: true in the config, commit, and start
#      step 4 again.
#    Then start the from-scratch controls beside pretraining, one after another, so the GPU is
#    never idle while pretraining waits on validation or batches. Each needs about 25 GB:
#    - With 120 GB or more: start them now.
#    - With 80 GB: only after pretraining's first validation check (step 5,000), and only if GPU
#      utilization over the last 10 minutes averages below 90%:
python - <<'PY'
import csv
rows = list(csv.reader(open("runs/gpu_monitor.csv")))[1:][-20:]  # 30 s apart: last 10 minutes
print("mean GPU utilization %:", sum(float(r[1].split()[0]) for r in rows) / len(rows))
PY
nohup bash -c 'for b in beauty toys sports-120k; do
  python tools/train_tiger.py --config configs/pretrain/decoder-100m-$b-scratch.yaml \
    > runs/decoder-100m-$b-scratch.log 2>&1
done' > /dev/null 2>&1 &
echo $! > runs/controls.pid

# 6. When pretraining has written its results file: fine-tune, several runs at a time. At batch
#    256 a 104M run needs about 25 GB in all (21 GB of activations on a full-width batch, plus
#    weights, optimizer state and cache): three at a time on 120 GB or more (four jobs with a
#    step-5 control, about 100 GB), two on an 80 GB GPU, or one while a control is still running
#    there. Then any control without a results
#    file (not started, or crashed) runs the same way. Runs with a results file are skipped.
#    A bare `wait` would also wait for the GPU monitor, which never ends; wait on PIDs only.
total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
per=$(( total_mib >= 120000 ? 3 : 2 ))
missing() { for n in "$@"; do [ -f results/baselines/$n.json ] || echo "$n"; done; }
run_groups() {  # run_groups SIZE NAME...: train NAMEs, SIZE at a time
  local size=$1; shift; local names=("$@") pids i name
  for ((i = 0; i < ${#names[@]}; i += size)); do
    pids=()
    for name in "${names[@]:i:size}"; do
      nohup python tools/train_tiger.py --config configs/pretrain/$name.yaml \
        > runs/$name.log 2>&1 &
      pids+=($!)
    done
    wait "${pids[@]}"
  done
}
controls_running() { [ -f runs/controls.pid ] && kill -0 "$(cat runs/controls.pid)" 2>/dev/null; }
size=$per; controls_running && [ "$per" -lt 3 ] && size=1
echo "fine-tuning ${size} at a time"
run_groups "$size" $(missing decoder-100m-{beauty,toys,sports-120k}-pretrained)
while controls_running; do sleep 60; done
run_groups "$per" $(missing decoder-100m-{beauty,toys,sports-120k}-scratch)
```

If a run in step 6 stops with `torch.OutOfMemoryError`, run it again alone after the others
finish; that costs time, not correctness. Each writes `results/baselines/<name>.json` and its
checkpoint to `models/decoder/<name>/`.

How long it takes is not known yet; measuring it is part of the run. The 5M model trained at 13.4
steps/s on an A100 40GB and stopped after 40,000 steps. The 104M model does about 20 times the
work per step, so expect a few steps per second on an H100, somewhat more on an H200, and up to
150,000 steps if it keeps improving: possibly most of a day. Each fine-tuning run should take one
to a few hours. On an H200 the controls finish during pretraining and the three fine-tuning runs
go together afterwards; on an 80 GB GPU the six take about three rounds.

## Sanity checks

- `runs/build.log` matches the 5M build: 3,362,571 items, 12,073,759 sequences, 111,173,891
  ratings, 74,952,614 training examples, collision rate 0.2804, largest group 335.
- The pretraining log's first line reports 104,194,304 parameters and vocab 4562.
- Validity at the first validation check is above 0.9 and the in-domain `validity` in the
  results file is above 0.95. Constrained zero-shot validity is 1.0 on all three benchmarks.
- The training loss falls below the 5M run's final 2.3 (`train_curve` in
  `results/pretrain/decoder-5m.json`). If it stays above it, say so in the report.
- Every `*-pretrained` log prints `initialised from models/pretrain/decoder-100m`; no `*-scratch`
  log does.
- Every results file records `git_dirty: false`.

For comparison, the 5M results are in `results/pretrain/decoder-5m.json` and
`results/baselines/decoder-{beauty,toys,sports-120k}-{pretrained,products}.json`. Test
Recall@10, pretrained against scratch: Beauty 0.0564 / 0.0529, Toys 0.0444 / 0.0403, Sports
0.0274 / 0.0263.

## What gets committed

- `results/pretrain/decoder-100m.json` and `results/baselines/decoder-100m-*.json` (six files).
- `handoff/`: copies of `runs/build.log`, `runs/decoder-100m*.log` and `runs/gpu_monitor.csv`
  with local paths replaced by `~`, and `handoff/REPORT.md` (below). Removed before the branch
  is merged.

Nothing under `data/`, `models/` or `runs/`. If `HF_TOKEN` can write to the artifacts repo, upload
`models/pretrain/decoder-100m/` to `2026-12-04-pretrain-100m-outputs/models/pretrain/decoder-100m/`
in it, with a `SHA256SUMS` manifest; otherwise leave it on the machine and say where it is.

`handoff/REPORT.md` gives: the GPU, driver, torch and transformers versions; wall time of the build,
pretraining (training and tests separately) and each fine-tuning run; training speed and peak
memory; mean GPU utilization during pretraining (from `runs/gpu_monitor.csv`); whether `compile:
false`, `--accumulate 2` (on a large GPU) or gradient checkpointing was needed; whether MPS was on;
and whether the controls ran alongside pretraining; the step pretraining stopped at and its best
validation step; every sanity check with pass or fail; any out-of-memory reruns; and the headline
numbers (in-domain mean against popularity, zero-shot constrained against popularity, and the six
fine-tuning test Recall@10 values).

## Results

All numbers are from `results/pretrain/decoder-100m.json` and
`results/baselines/decoder-100m-{beauty,toys,sports-120k}-{pretrained,scratch}.json`, every one run
at commit `0428cd4` with a clean tree, on one H200 (torch 2.14.1+cu126, transformers 5.26.0). No
fallback was needed: `torch.compile` worked, pretraining ran the whole batch in one pass
(`--accumulate 1`, recorded in the results file) at a peak of 57.6 GB, and nothing ran out of
memory. GPU utilization averaged 98.5% during pretraining and 98.0% during fine-tuning
(30-second samples). From the start of pretraining to the last fine-tuning run took 8 h 23 min.

One runbook fix came out of the run: step 1's download passed three patterns to one `--include`,
which the installed `hf` CLI reads as one, so it fetched 8 of the 60 input files. The checksums
caught it, and the command now uses one `--include` per pattern.

### Pretraining

Pretraining ran all 150,000 steps (153.6M examples, 2.05 epochs, 6 h 16 min of training at 6.9
steps/s) without early stopping. Validation Recall@10 on 5,000 sequences, every other check:

| step | 5k | 15k | 25k | 35k | 45k | 55k | 65k | 75k | 85k | 95k | 105k | 115k | 125k | 135k | 145k | 150k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall@10 | 0.0088 | 0.0118 | 0.0148 | 0.0182 | 0.0170 | 0.0184 | 0.0188 | 0.0186 | 0.0204 | 0.0166 | 0.0212 | 0.0212 | 0.0222 | 0.0204 | 0.0216 | 0.0232 |

The best check was the last one, and training loss was still falling (2.27 at 10k, 2.00 at 40k,
1.89 at 100k, 1.86 at 150k), so the model had not finished learning when the step budget ran
out. The 5M model stopped at 0.0124 after a quarter of an epoch.

### In domain

Test Recall@10 on 2,000 sequences per category, against the full 3.4M-item catalog, with the
category's most popular training items as the baseline:

| category | 100M | most popular | 5M |
|---|---:|---:|---:|
| Arts_Crafts_and_Sewing | 0.0185 | 0.0085 | 0.0065 |
| Automotive | 0.0110 | 0.0050 | 0.0070 |
| Baby_Products | 0.0165 | 0.0165 | 0.0100 |
| Cell_Phones_and_Accessories | 0.0165 | 0.0060 | 0.0095 |
| Clothing_Shoes_and_Jewelry | 0.0110 | 0.0115 | 0.0065 |
| Electronics | 0.0235 | 0.0080 | 0.0130 |
| Grocery_and_Gourmet_Food | 0.0230 | 0.0125 | 0.0095 |
| Health_and_Household | 0.0190 | 0.0120 | 0.0115 |
| Home_and_Kitchen | 0.0060 | 0.0070 | 0.0030 |
| Industrial_and_Scientific | 0.0200 | 0.0145 | 0.0080 |
| Musical_Instruments | 0.0345 | 0.0270 | 0.0255 |
| Office_Products | 0.0205 | 0.0100 | 0.0120 |
| Patio_Lawn_and_Garden | 0.0155 | 0.0090 | 0.0075 |
| Pet_Supplies | 0.0250 | 0.0130 | 0.0130 |
| Software | 0.1545 | 0.0710 | 0.0860 |
| Tools_and_Home_Improvement | 0.0100 | 0.0060 | 0.0025 |
| Video_Games | 0.0400 | 0.0335 | 0.0165 |
| **mean** | **0.0274** | **0.0159** | **0.0146** |

**Question 1: yes.** The 100M model beats the baseline in 14 categories, ties in one (Baby) and
loses narrowly in two (Clothing and Home, by 0.0005 and 0.0010). Software lifts the mean, but
without it the means are still 0.0194 against 0.0125, and the medians are 0.0190 against 0.0115.
99.996% of its beams are real items. The 5M model was level with popularity; the 100M model is
1.7 times it, while searching all 17 categories' items at once against a per-category baseline.

### Zero-shot

Test Recall@10 on every test user of the 2014 benchmarks:

| | unconstrained | constrained | 5M constrained | most popular (benchmark's own counts) |
|---|---:|---:|---:|---:|
| Beauty | 0.0000 | 0.0024 | 0.0028 | 0.0112 |
| Sports | 0.0000 | 0.0027 | 0.0017 | 0.0090 |
| Toys | 0.0000 | 0.0031 | 0.0033 | 0.0089 |

**Question 2: no.** Unconstrained, under 0.6% of generated IDs are benchmark items, as at 5M.
Constrained, the scores barely move from 5M and stay at a fifth to a third of popularity. The
5M write-up's reading holds: benchmark items sit in code prefixes the pretraining catalog barely
uses, and a larger model does not change that.

### Fine-tuning against training from scratch

Test on every user, unconstrained, one seed each:

| benchmark | start | Recall@5 | Recall@10 | NDCG@10 | best validation step |
|---|---|---:|---:|---:|---:|
| Beauty | pretrained | 0.0418 | 0.0604 | 0.0351 | 5k |
| Beauty | random | 0.0316 | 0.0466 | 0.0265 | 5k |
| Toys | pretrained | 0.0361 | 0.0513 | 0.0307 | 5k |
| Toys | random | 0.0232 | 0.0339 | 0.0202 | 35k |
| Sports | pretrained | 0.0244 | 0.0371 | 0.0203 | 5k |
| Sports | random | 0.0194 | 0.0291 | 0.0157 | 5k |

**Question 3: yes, and by far more than at 5M.** Recall@10 rises by +0.0138 (+29.6%) on Beauty,
+0.0174 (+51.1%) on Toys and +0.0080 (+27.6%) on Sports, against +4 to +10% at 5M. Treating the
two runs as independent samples of users, the gaps are 6.5, 8.5 and 6.0 standard errors of the
difference. Each arm is still one seed, but seed-to-seed variation would have to be several times
what the 5M runs showed to close gaps this size.

Two things temper the size of the gain:

- **The 104M control is weak.** Trained from scratch it scores below the 5M control on Beauty
  (0.0466 against 0.0529) and Toys (0.0339 against 0.0403), and above it only on Sports (0.0291
  against 0.0263). Five of the six runs peaked at the first validation check (step 5,000) and
  declined after: a 104M model overfits these small benchmarks fast, so the true peak may come
  before step 5,000 and both arms may be under-tuned. Against the best from-scratch model of
  either size, the pretrained 100M model is still ahead by 14.0% on Beauty, 27.4% on Toys and
  27.6% on Sports.
- **Validation was coarse.** With checks every 5,000 steps on 2,000 users, the two Sports runs
  share a best validation score (0.0430 at 5k) while their test scores differ clearly.

The pretrained 100M model is the best this repo has produced on all three benchmarks: the
previous best Recall@10 were 0.0564 on Beauty (the 5M pretrained decoder), and 0.0482 on Toys and
0.0321 on Sports (the Phase 2 T5 on per-dataset IDs, `results/baselines/tiger-*.json`). The TIGER
paper reports 0.0648, 0.0712 and 0.0400; Sports is now within 0.003 of it, Toys is furthest off.

### What this says

- Scale was the missing piece in domain: 104M parameters turn a model level with popularity into
  one 1.7 times it, and it was still improving when it stopped. A longer run would likely gain
  more.
- Pretraining transfers through fine-tuning, not zero-shot. Starting from the pretrained model
  gives a large, consistent gain on every benchmark; scoring benchmark items without fine-tuning
  does not work with these IDs.
- The fine-tuning recipe needs work at this size: earlier and more frequent validation (or a
  lower learning rate or more dropout) would show whether the from-scratch control, and the
  pretrained run, can do better than their step-5,000 checkpoints. Seeds would put an error bar
  on the gain.
