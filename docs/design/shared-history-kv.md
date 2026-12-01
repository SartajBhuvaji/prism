# Shared history KV cache

Phase 3, technique 2 (`docs/design/phase3-serving.md`). Status: building.

## Problem

Hugging Face `generate` copies the prompt to every beam before the first forward pass. For the
decoder-only generator the prompt is the user's history, up to 82 tokens (the user token, 20
items of 4 codes, the end token), and a beam adds 5 tokens (4 codes and the end token). So at
1024 beams `generate` processes the history 1024 times and keeps 1024 copies of its KV cache,
where once would do. On the A100 the decoder serves 2.3-2.9x fewer requests per second than the
T5, which encodes the history once (`docs/experiments/decoder-generator.md`).

## What the engine does

A new engine, `prism-shared-fp16`, runs the same model with its own beam loop:

1. **Prefill once per request.** One forward pass over the left-padded batch of histories
   (`B` rows), with position IDs counted from each row's first real token, as `generate` does.
   This gives each layer's history keys and values, `[B, kv_heads, P, head_dim]`, and the
   logits for the first code. No beam has been created yet.
2. **First step.** The top `W` first codes per request become the beams.
3. **Decode steps.** For each remaining code, run the decoder layers on the `B x W` new tokens
   with the model's own weights (RMSNorm, projections, q/k norm, RoPE at the right position,
   MLP). Attention for a beam is over the request's history keys, shared by all `W` beams and
   never copied, plus that beam's own decoded keys, `[B, W, t, kv_heads, head_dim]` with
   `t <= 4`. The two parts are scored together, with the history's padding masked, and go
   through one softmax.
4. **Pruning.** Add each beam's next-token log-probabilities to its score, keep the top `W` of
   the `W x V` candidates per request, and gather the decoded keys and values by parent beam.
   Only those few decoded tokens are reordered; the history cache does not move.
5. **End.** After the last code, add each beam's log-probability of the end token and rank by
   the total. Every beam is the same length, so no length penalty applies.

The score is the summed log-probability of the item's codes and the end token: the score that
exact retrieval (`prism.bench.exact`) ranks every item by. `generate` instead stops a beam when it
emits the end token early and ranks finished beams with a length penalty, so its candidates can
differ in a few slots (the sid-gr-inference check measured 0.991-0.997 item overlap between the
two searches in float32, with equal recall). The harness reports overlap with exact retrieval and
with the float32 `generate` reference for every engine, so that difference is measured, not
hidden.

Half precision works as in `hf-generate-fp16`: projections and MLPs under float16 autocast,
attention softmax in half precision with float32 accumulation (as attention kernels do), beam
scores in float32.

Implementation details that profiling on the RTX 2060 showed to matter:

- Under autocast, the prefill leaves the history's keys and values in float32. They are cast to
  half precision once after the prefill; otherwise every layer recasts them at every step.
- The history's attention is one batched product per request and kv head over the `W x groups`
  query rows, with the padding as an additive bias, and the softmax runs on half-precision scores
  instead of a float32 copy.
- Next-token log-probabilities come from one `log_softmax` that reads the half-precision logits and
  writes float32, and beam scores are added in place.
- Generated codes map to items on the GPU (`Catalog.lookup_tensor`: one `searchsorted` over the
  catalog's packed codes) instead of a Python dictionary lookup per beam, which took 37-44 ms per
  large batch on the laptop's CPU. Only de-duplication within a row runs in Python.

The engine makes no GPU-to-CPU transfer until the search ends.

## Correctness checks

- Against a plain reference beam search that recomputes the full sequence every step (no cache),
  with the same pruning and scoring rule: identical beams and scores in float32 (tests, tiny
  model).
- Padding: a request's beams do not change when it is batched with longer or shorter histories.
- Against exact retrieval: with as many beams as items, the beam order equals the exact order.
- On the trained Beauty decoder, on the 2060: overlap with `hf-generate-fp32` at 128 and 1024
  beams, and the same Recall@10.

## What to measure

The baseline settings (`configs/bench/baseline.yaml`), decoder checkpoints, both engines, on
the H100 with the rest of the Phase 3 baseline:

- Throughput at the largest batch and the largest batch that fits: the history cache shrinks by
  a factor of `W`, so the batch can grow.
- Batch-1 latency: the prefill shrinks by a factor of `W`; the decode steps stay. At batch 1 the
  host-side loop may dominate, which is what CUDA graphs (technique 3) address.
- Quality: Recall@10 and Recall@all, overlap with exact retrieval and with the float32 reference.

The 2060 runs the checks and a smoke benchmark for a first speed-up figure; timed results come
from the H100.

## Not in scope

- The T5: `generate` also copies the encoder output to every beam, and each beam computes its own
  cross-attention keys and values. The same idea applies, but the decoder is Phase 3's model.
- Constrained decoding (technique 1), CUDA graphs (technique 3), paged beam KV (technique 4).
- Custom kernels: attention is PyTorch matrix products. A fused kernel is worth writing only if
  profiling shows attention dominates after this change.
