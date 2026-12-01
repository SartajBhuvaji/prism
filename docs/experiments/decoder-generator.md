# Decoder-only generator

## Question

Can a decoder-only generator built from Qwen3 blocks replace the TIGER-style T5 as Prism's
generator? Phase 3 needs a model that the serving engines it compares can load (Hugging Face,
SGLang, vLLM and NVIDIA's sid-gr-inference), and none of them serve T5 encoder-decoders with
beam search. Three things have to hold:

1. At the same size and on the same data, its recall is close to the T5 baseline's.
2. sid-gr-inference loads it and returns the same beams as our Hugging Face beam search.
3. Its serving cost with Hugging Face `generate` is measured, as the starting point for the Phase 3
   techniques.

## Inputs

- Models: `prism.models.decoder`, Qwen3 with hidden size 192, 8 layers, 6 query heads, 2 KV
  heads, head dimension 32, 4,910,144 parameters (the T5 has 4,846,976). Same vocabulary,
  semantic IDs (per-dataset, 3 levels of 256 plus the uniqueness code), splits and training
  recipe as the Phase 2 T5 runs.
- Configs: `configs/decoder-{beauty,toys,sports-120k}.yaml` (no dropout beyond attention) and
  `configs/decoder-{beauty,toys,sports-120k}-dropout.yaml` (dropout 0.1 on the embeddings and on
  each attention and MLP block's output, in training only, as the T5's `dropout_rate`).
- Benchmark: `configs/bench/decoder.yaml`, the settings of `configs/bench/baseline.yaml` for the
  three T5 checkpoints and the three dropout decoders, in one run.
- sid-gr-inference: NVIDIA/recsys-examples at `bb2569c`, `examples/sid-gr-inference`.
- Hardware: one A100 40GB SXM4 (AMD EPYC 7J13), 9.3 hours in total.

## Steps

```bash
# Training: the three runs share the GPU.
for c in decoder-beauty-dropout decoder-toys-dropout decoder-sports-120k-dropout; do
  nohup python -u tools/train_tiger.py --config configs/$c.yaml > runs/$c.log 2>&1 &
done

# sid-gr-inference in its own environment, with Prism installed without dependencies.
git clone https://github.com/NVIDIA/recsys-examples ~/recsys-examples
pip install -e ~/recsys-examples/examples/sid-gr-inference
pip install --no-deps -e .
python tools/check_sid_gr.py --model decoder-beauty-dropout --sid-gr ~/recsys-examples

# The benchmark, alone on the GPU.
prism bench --config configs/bench/decoder.yaml
```

Checkpoints written before `prism.models.decoder.save` existed need
`prism.models.decoder.add_rope_theta` before sid-gr-inference reads them (see below).

## Results

### Training

Test Recall@10, unconstrained beam search with 20 beams, as in `results/baselines/`:

| Dataset | T5 | Decoder, no dropout | Decoder, dropout |
| --- | ---: | ---: | ---: |
| Beauty | 0.0541 | 0.0520 | 0.0541 |
| Sports (120k steps) | 0.0321 | stopped | 0.0311 |
| Toys | 0.0482 | 0.0368 | 0.0440 |

- Without dropout the decoder fits the training set: training loss is about 0.1 by step 20k
  (the T5's is 1.7 there), validation Recall@10 peaks at step 5k (Beauty 0.071, Toys 0.056,
  Sports 0.044) and falls after, and validity drops to 0.89-0.93. Early stopping keeps the
  step 5k checkpoint. The Sports run was stopped at step 21k for this reason and has no results
  file.
- With dropout every run peaks at step 10k and then declines more slowly. On validation the
  dropout decoder is above the T5 (Beauty 0.0778 against 0.0765, Toys 0.0648 against 0.0618,
  Sports 0.0433 against 0.0449), but its drop from validation to test is larger. The test split
  favours less popular items (`tools/check_split_ties.py`, `results/data/amazon2014_ties.json`); a
  model that leans on popularity loses more there. This is a likely reason, not a tested one.
- Beauty and Sports are within the 5% noise floor of the T5. Toys is 9% below it.
- The decoder reaches its best checkpoint at 10k steps; the T5 needed 40-50k (120k on Sports).

### sid-gr-inference

`results/serving/sid_gr_check.json`, `decoder-beauty-dropout`, 500 Beauty test users.
sid-gr-inference's decode attention kernel is not public, so decode attention is a PyTorch
version of its contract. Paths compare the same search on both sides (every beam runs to full
length, ranked by summed log-probability); items compare against Prism's engine, which stops a
beam at EOS.

| Beams | sid-gr dtype | Paths shared | Top path equal | Recall@10 (sid-gr / HF) | Recall@all (sid-gr / HF) |
| ---: | --- | ---: | ---: | --- | --- |
| 128 | float32 | 1.000 | 1.00 | 0.062 / 0.062 | 0.212 / 0.212 |
| 128 | bfloat16 | 0.985 | 0.97 | 0.062 / 0.062 | 0.214 / 0.212 |
| 1024 | float32 | 1.000 | 1.00 | 0.062 / 0.062 | 0.430 / 0.430 |
| 1024 | bfloat16 | 0.989 | 0.97 | 0.062 / 0.062 | 0.430 / 0.430 |

In float32 the runtime returns exactly the Hugging Face beams. Item overlap over all candidates
is 0.997 at 128 beams and 0.991 at 1024, not 1.0, because the two searches handle EOS
differently; recall is the same.

Before the check passed, the runtime had read our checkpoints with RoPE base 1e6 instead of
10,000: it reads `rope_theta` from the top level of `config.json`, and transformers 5 writes it
only under `rope_parameters`. Prism's decoder checkpoints now carry it at both places.

### Serving cost with Hugging Face `generate`

`results/bench/decoder.json`, all six models in one run on the A100, float16. The T5 numbers
here are the A100's, not the H100 baseline's, so the two architectures are on the same machine.
The T5's recall and validity agree with the H100 baseline within 0.0005 at every beam width and
in both precisions.

| Model | Recall@10 | Recall@all 128 | Recall@all 1024 | Validity 1024 | P50 batch 1, 128 / 1024 | Req/s at largest batch, 128 / 1024 | Peak memory, largest batch |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| T5 Beauty | 0.0542 | 0.220 | 0.479 | 0.963 | 46 / 53 ms | 411 / 42 | 20.8 GB |
| Decoder Beauty | 0.0541 | 0.205 | 0.438 | 0.953 | 59 / 67 ms | 144 / 18 | 27.9 GB |
| T5 Sports | 0.0333 | 0.162 | 0.428 | 0.994 | 46 / 53 ms | 411 / 42 | 20.8 GB |
| Decoder Sports | 0.0315 | 0.147 | 0.402 | 0.992 | 59 / 67 ms | 149 / 18 | 27.9 GB |
| T5 Toys | 0.0484 | 0.202 | 0.452 | 0.962 | 46 / 53 ms | 411 / 42 | 20.8 GB |
| Decoder Toys | 0.0440 | 0.172 | 0.396 | 0.928 | 59 / 66 ms | 149 / 18 | 27.9 GB |

The largest batch is 256 requests at 128 beams and 32 at 1024 for both architectures.

- The decoder's top 10 matches the T5's on Beauty and is 5-9% lower on Sports and Toys. Its
  candidate set is weaker: Recall@all is 7-15% lower at 128 beams and 6-12% lower at 1024.
- Its beams leave the catalogue more often as the beam widens (Toys validity 0.928 at 1024,
  against 0.962). Constrained decoding (Phase 3, technique 1) recovers those slots.
- With `generate` it serves 2.3-2.9x fewer requests per second at the largest batch and is 13-14 ms
  slower at batch 1,
  and it needs a third more memory. `generate` copies the prompt to every beam before the first
  forward pass, so the decoder reads each user's history once per beam (128-1024 times) and
  keeps a KV cache for each copy; the T5 encodes the history once. Storing the history's KV
  once per request is technique 2 of `docs/design/phase3-serving.md` and what sid-gr-inference's
  ContextKV does.
- Batch-1 P99 at 1024 beams is 96 ms against a P50 of 67 ms for the decoder (T5: 57 against 53).

## What this means for Phase 3

- The decoder is usable as Phase 3's generator: sid-gr-inference runs it unchanged once
  `rope_theta` is in place, and its top-10 recall is at or near the T5's on two of three
  datasets.
- Its serving cost with off-the-shelf `generate` is the baseline the techniques are measured
  against, and the first one to build is clear: a shared history KV cache.
- The remaining gap is in the candidate set and on Toys. Stronger regularization (more dropout,
  weight decay, evaluating more often than every 5k steps to catch the peak) is the first thing
  to try. A larger model is only worth its serving cost if it raises recall.

## Limits

- One seed per configuration.
- sid-gr-inference's speed is not measured: its kernel is not public.
- Timings are on an A100 and are not comparable with the H100 baseline in
  `results/bench/baseline.json`.
