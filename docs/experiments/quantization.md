# Quantization: what FP8 and INT4 cost and buy (100M)

## Questions

1. **Quality.** How much retrieval quality does each format lose: FP8, INT4 and NVFP4 weights,
   and FP8 and INT4 KV caches, alone and combined? Measured as recall and as overlap with the
   full-precision model's own results, user by user.
2. **Speed and memory.** With torchao's real FP8 and INT4 kernels, how do latency (P50, P99),
   throughput and memory change at 128 to 1,024 beams, against the 16-bit Phase 3 engine?
3. **The trade.** Does a wider beam at lower precision beat a narrower beam in 16 bits at the
   same latency?

Formats, the two paths (simulation for quality, kernels for speed) and why the KV cache is
simulated only: docs/design/quantization.md.

## Design

**Models**: the 100M generator fine-tuned on each 2014 benchmark with the chosen recipe, seed 0
(`ft-100m-{beauty,sports-120k,toys}-pre-lr1e-4-d20`, results/finetune/recipe.json).

**Quality on CPU** (`configs/bench/quant-quality-cpu.yaml`): every weight format (full, FP8, INT4,
NVFP4) times every cache format (full, FP8, INT4), simulated, at 128 beams, on the same 300
random test users of each benchmark. Reference: the float32 model.

**Quality and speed on a GPU** (`configs/bench/quant.yaml`): at 128, 256, 512 and 1,024 beams,

- timed: the Phase 3 engine (`prism-graph-fp16`), the model in bfloat16 (`prism-graph-bf16`),
  and the same with FP8 and with INT4 weights on torchao's kernels;
- quality only: the bf16 engines with FP8 and INT4 caches (simulated) and the combinations,
  and FP8 and INT4 weights simulated in float32, which checks the simulation (and so the CPU
  study) against the kernels;
- quality on the same 5,000 random test users per benchmark, exact top-K on 1,000;
- speed on 2,000 requests after 200 warm-up, at batch 1, 8, 32 and the largest that fits.

## Inputs

In the private Hugging Face repo `sartajbhuvaji/prism-experiment-artifacts`:

- `2026-12-04-pretrain-100m-inputs/`: the 2014 Beauty, Sports and Toys sequences and their v0.2
  semantic IDs, with a `SHA256SUMS` manifest.
- `2026-12-05-release-100m-outputs/models/decoder/ft-100m-{beauty,sports-120k,toys}-pre-lr1e-4-d20/`:
  the three fine-tuned checkpoints, each with a `SHA256SUMS` manifest.

## Steps (GPU)

An H100 (compute capability 9.0) runs FP8 and INT4. NVFP4 needs a Blackwell GPU (10.0 or newer);
on one, add `prism-graph-bf16-wnvfp4` to `engines` and `speed.engines` in
`configs/bench/quant.yaml` first, and commit that.

```bash
# 0. Environment: Python 3.11-3.13 in a fresh venv; torch's CUDA 12.6 build (CUDA 13.0 on
#    Blackwell, which needs driver 580 or newer); torchao 0.18. From the clone, on this branch:
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
cuda=$([ "${cap%%.*}" -ge 10 ] && echo cu130 || echo cu126)
echo "compute capability $cap: torch build $cuda"
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/$cuda
pip install -e ".[dev,hub]" transformers==5.26.0 torchao==0.18.0

# 1. Inputs. The two sha256sum lines and the loop must print nothing.
hf download sartajbhuvaji/prism-experiment-artifacts --repo-type model \
  --include "2026-12-04-pretrain-100m-inputs/*" \
  --include "2026-12-05-release-100m-outputs/models/decoder/ft-100m-*-pre-lr1e-4-d20/*" \
  --local-dir ~/inputs
cp -r ~/inputs/2026-12-04-pretrain-100m-inputs/data .
sha256sum -c --quiet ~/inputs/2026-12-04-pretrain-100m-inputs/SHA256SUMS
mkdir -p models/decoder runs
cp -r ~/inputs/2026-12-05-release-100m-outputs/models/decoder/ft-100m-*-pre-lr1e-4-d20 models/decoder/
for m in models/decoder/ft-100m-*-pre-lr1e-4-d20; do (cd "$m" && sha256sum -c --quiet SHA256SUMS); done

# 2. Tests, then the quantization check. All tests must pass, and the check must end with
#    "quantization check passed": torchao's kernels run, agree with the simulation, and run
#    inside a CUDA graph. If a format fails, see "If something fails".
pytest -q
python tools/check_quant.py --checkpoint models/decoder/ft-100m-beauty-pre-lr1e-4-d20 | tee runs/check_quant.log

# 3. Smoke run, a few minutes: every kind of engine on one model. It must end with "wrote
#    runs/bench/quant-smoke.json".
export PYTHONUNBUFFERED=1
prism bench --config configs/bench/quant-smoke.yaml 2>&1 | tee runs/quant-smoke.log

# 4. The full run: the three models' quality passes side by side, then each model timed alone.
nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
  --format=csv -l 30 > runs/gpu_monitor.csv 2>&1 &
nohup prism bench --config configs/bench/quant.yaml --jobs 3 > runs/quant.log 2>&1 &
echo $! > runs/quant.pid
```

If the run stops, `prism bench --config configs/bench/quant.yaml --jobs 3 --resume` keeps the
models already in results/bench/quant.json.

## If something fails

Fix and go on; the GPU time is paid for. Every fix is a commit with a test where one fits, and
the report lists it.

- **A format's kernel fails** (step 2): read the error. A torchao or torch version problem can
  often be fixed by the matching versions; a kernel that cannot be captured in a CUDA graph can
  be timed on `prism-shared-bf16-w<format>` (no graphs) instead, named as such in the config.
  If a format cannot run at all, remove its engines from `configs/bench/quant.yaml`, commit, and
  say why in the report. Never swap one format for another under the same name.
- **The check's agreement is low** (below 95%): the kernels and the simulation round
  differently. Report the numbers before the full run; do not change the simulation to match
  the kernels without saying so.
- **Out of GPU memory** in the quality stage: lower `quality.batch_sequences` to 8192.

## Sanity checks

1. results/bench/quant.json has `"complete": true`, three models, and every engine at every
   width.
2. The reference (`prism-shared-fp32`) has overlap 1.0 with itself; `prism-graph-fp16` and
   `prism-graph-bf16` have overlap@10 with it above 0.9.
3. Simulated and real weights agree: for FP8 and for INT4, `prism-shared-fp32-w<format>` and
   `prism-graph-bf16-w<format>` differ in recall@10 by less than 0.005 and in overlap@10 with the
   reference by less than 0.02.
4. The CPU study agrees at 128 beams: the GPU's overlap@10 with the reference for each format
   is within 0.05 of results/quant/quality-cpu.json's (different users, so not exact).
5. Every timed engine has latency at batch 1, 8, 32 and a largest batch at every width, with
   peak memory.

## What gets committed

On a branch from this one: results/bench/quant.json, runs/check_quant.log copied to
results/quant/check_quant.log, and any fixes. The report gives the start and end time of the GPU
session, the GPU model, the results of the sanity checks, and every fix. No provider names.

## Results

### Quality on CPU

results/quant/quality-cpu.json, from `configs/bench/quant-quality-cpu.yaml`: every format
simulated, 128 beams, the same 300 random test users per benchmark. 36 passes in 4.7 hours on a
laptop CPU, 2.6 GB at most. `python tools/quant_table.py` prints all four measures; two are here.

**Overlap@10 with full precision**: the share of the float32 model's top 10, user by user, that
the format still returns.

| Format | Beauty | Sports | Toys | Mean |
| --- | ---: | ---: | ---: | ---: |
| FP8 cache | 0.982 | 0.986 | 0.982 | 0.983 |
| INT4 cache | 0.945 | 0.953 | 0.939 | 0.946 |
| FP8 weights | 0.939 | 0.941 | 0.925 | 0.935 |
| FP8 weights, FP8 cache | 0.932 | 0.940 | 0.929 | 0.934 |
| FP8 weights, INT4 cache | 0.919 | 0.930 | 0.907 | 0.919 |
| INT4 weights | 0.839 | 0.854 | 0.835 | 0.843 |
| INT4 weights, FP8 cache | 0.840 | 0.854 | 0.832 | 0.842 |
| INT4 weights, INT4 cache | 0.833 | 0.854 | 0.819 | 0.835 |
| NVFP4 weights | 0.789 | 0.814 | 0.771 | 0.791 |
| NVFP4 weights, FP8 cache | 0.780 | 0.816 | 0.775 | 0.790 |
| NVFP4 weights, INT4 cache | 0.773 | 0.810 | 0.770 | 0.784 |

**Recall@all** (all 128 returned items):

| Format | Beauty | Sports | Toys | Mean |
| --- | ---: | ---: | ---: | ---: |
| Full precision | 0.243 | 0.160 | 0.217 | 0.207 |
| FP8 cache | 0.243 | 0.160 | 0.217 | 0.207 |
| INT4 cache | 0.240 | 0.150 | 0.220 | 0.203 |
| FP8 weights | 0.243 | 0.153 | 0.220 | 0.206 |
| FP8 weights, FP8 cache | 0.237 | 0.157 | 0.220 | 0.204 |
| FP8 weights, INT4 cache | 0.237 | 0.163 | 0.223 | 0.208 |
| INT4 weights | 0.240 | 0.147 | 0.217 | 0.201 |
| INT4 weights, FP8 cache | 0.233 | 0.150 | 0.213 | 0.199 |
| INT4 weights, INT4 cache | 0.233 | 0.153 | 0.210 | 0.199 |
| NVFP4 weights | 0.237 | 0.150 | 0.207 | 0.198 |
| NVFP4 weights, FP8 cache | 0.237 | 0.150 | 0.230 | 0.206 |
| NVFP4 weights, INT4 cache | 0.237 | 0.150 | 0.223 | 0.203 |

What this says:

- **The weights matter far more than the cache.** An FP8 cache keeps 98% of the top 10 and an
  INT4 cache 95%. FP8 weights keep 93%, INT4 weights 84% and NVFP4 weights 79%. On top of 4-bit
  weights an FP8 cache changes nothing measurable (0.843 against 0.842 for INT4).
- **NVFP4 changes more than INT4** here, on every benchmark, though its blocks of 16 have finer
  scales than INT4's groups of 128. NVFP4 also rounds each layer's input to 4 bits, as its
  kernel does, while INT4 is weight-only and keeps the input in 16 bits. The study does not
  separate the two causes.
- **Recall hardly moves.** Mean recall@all is 0.207 in full precision and 0.198 to 0.208 for
  every format; recall@10 (`tools/quant_table.py`) is 0.052 to 0.058 against 0.056. On 300 users
  one user is 0.003, so no format's recall differs from full precision by more than a few users.
  The items the formats swap are mostly ones the user did not pick. The GPU run's 5,000 users
  will measure the smaller differences.
- The ranking of formats is the same on all three benchmarks; Sports keeps the most.

### Quality and speed on a GPU

Not run yet.
