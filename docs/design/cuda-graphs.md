# CUDA graphs over the decoder's beam search

Phase 3, technique 3 (`docs/design/phase3-serving.md`), on top of the shared history KV cache
(technique 2, `docs/design/shared-history-kv.md`).

## Problem

A search launches about a thousand small kernels from Python: a prefill over 8 layers, then 4
decode steps of 8 layers each, with norms, projections, RoPE, attention, the MLP, the vocabulary
log-softmax, top-k and gathers. At batch size 1 each kernel finishes long before Python launches
the next, so launch time, not the GPU, sets the latency. The shared history cache does not
change this: at batch 1 it was as slow as `generate`.

## What the engine does

`prism-graph-fp16` (and `prism-graph-fp32`) records the whole search as one CUDA graph and
replays it: one launch per search instead of about a thousand.

- **One graph per batch size and beam width.** A graph is fixed to its tensor shapes. Every
  prompt is padded on the right to one length, 96 tokens (a 20-item history is at most 82), and
  `left_align` moves the padding to the left inside the graph as before. A request's length
  therefore never selects a graph, so nothing is captured while timing; an earlier version padded
  to multiples of 16 and, at batch size 1, captured new graphs inside the timed run. The padding
  costs little: a request's decode steps process as many tokens per step as there are beams. The
  harness times each batch size after a warm-up, so capture (about a second) is never timed. All
  graphs share one memory pool.
- **Own prefill.** Hugging Face's forward pass builds its attention mask with checks that can
  synchronise with the host, which a capture does not allow. The prefill is therefore written
  from the model's own weights, like the decode steps: causal attention over real tokens through
  `scaled_dot_product_attention`, with grouped heads. A padding position attends to itself only,
  so no row is empty, and padding is masked out of every later use of the cache.
- **Inputs and outputs.** Token IDs and the mask are copied into the graph's input buffers; codes
  and scores are copied out after the replay. Nothing else crosses to the host.
- **Autocast** runs with its weight cache off during capture, as PyTorch requires; the casts are
  recorded in the graph.

On a CPU the same search runs eagerly, so the tests exercise the padding and the prefill without a
GPU.

## Checks

- The own prefill gives the same beams and scores as the Hugging Face prefill (float32, tests).
- Graphed search on the GPU, first call and replay with new inputs, equals the eager search,
  including prompts padded to the bucket (tests, run on the RTX 2060; skipped in CI, which has no
  GPU).
- Trained Beauty decoder, 300 test users: the same Recall@10 and Recall@all as `generate` at 128
  and 1024 beams; in float32 the top 10 equals `generate`'s float32 top 10 for every user.

## Effect on the development GPU

![Throughput and batch-1 latency per engine](figures/engine_speed_light.png)

From `results/dev/rtx2060-engines.json` (`configs/bench/dev-rtx2060.yaml`). The laptop's RTX
2060 runs under WSL, where kernel launches are slow and timings of launch-bound engines vary up
to 3x between runs, so batch-1 savings here are larger than they will be on a server. Timed
results come from the H100.

## What to measure on the H100

Batch-1 latency and throughput for `generate`, shared history, and shared history with graphs, at
128-1024 beams, with the Phase 3 baseline. At large batches the GPU is busy, so graphs are expected
to add little there; at small batches they should remove most of the host time.

## Not in scope

- Graphs for `generate` or the T5: `generate` is not capturable as one graph.
- Custom kernels. If profiling on the H100 shows attention or the vocabulary projection dominates
  at large batches, that is the next step.
