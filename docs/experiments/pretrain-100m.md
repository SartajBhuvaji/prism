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

Pending.
