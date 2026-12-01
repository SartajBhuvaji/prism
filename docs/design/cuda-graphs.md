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

## Results

![Throughput and batch-1 latency per engine](figures/engine_speed_light.png)

From `results/bench/phase3.json` (`configs/bench/phase3.yaml`): NVIDIA H100 80GB, float16, the
three dropout decoders and the three T5s, every test user for quality and 2,000 timed requests per
batch size. The chart shows Beauty. Sports and Toys time within 3% of it for the shared history
and graph engines, except one point noted below; `generate` varies more between models (up to 19%,
at 128 beams and batch 512).

Batch-1 P50 latency, Beauty:

| Engine | 128 beams | 1024 beams |
|---|---|---|
| T5, `generate` | 28.0 ms | 31.8 ms |
| Decoder, `generate` | 32.8 ms | 39.2 ms |
| Decoder, shared history | 31.9 ms | 32.5 ms |
| Decoder, shared history + CUDA graphs | 8.5 ms | 9.9 ms |

Best throughput over batch sizes 1, 8, 32 and the largest that fits, Beauty:

| Engine | 128 beams | 1024 beams |
|---|---|---|
| T5, `generate` | 704 req/s (batch 512) | 73 req/s (batch 64) |
| Decoder, `generate` | 284 req/s (batch 512) | 39 req/s (batch 8) |
| Decoder, shared history | 4,373 req/s (batch 4,096) | 606 req/s (batch 1,024) |
| Decoder, shared history + CUDA graphs | 4,405 req/s (batch 4,096) | 538 req/s (batch 32) |

- **Graphs fix batch-size-1 latency.** One request takes 3.9x less time than under `generate` at
  128 beams and 4.0x less at 1024, and 3.2-3.3x less than the T5 under `generate`. The shared history
  cache alone does not help at batch 1 (31.9 vs 32.8 ms), as expected: there the host launches
  set the time.
- **At small batches graphs also raise throughput:** at batch 32 and 128 beams, 2,013 req/s
  against 928 for the shared history search without graphs.
- **At the largest batches graphs add nothing**, as expected: the GPU is busy. At 1024 beams the
  graph engine fits 512 requests per batch where the eager engine fits 1,024, so its best
  throughput is lower (538 vs 606 req/s). The graphs captured for the smaller batch sizes keep
  their memory in the shared pool, which most likely accounts for the difference.
- **The decoder now out-serves the T5.** Its best engine serves 6.3x the T5's best throughput at
  128 beams and 8.3x at 1024, at the same Recall@10 on Beauty (0.0541 vs 0.0542).
- **Quality is unchanged.** On all three decoders, the shared and graph engines give the same
  Recall@10 as `generate` at every beam width (Beauty 0.0541, Sports 0.0315, Toys 0.0439), and
  their top 10 overlaps the float32 `generate` top 10 by 0.997, as `generate` in float16 does.

Two caveats on the file:

- The graph engine's `peak_memory_mb` under-reports: the graph's memory pool is allocated during
  capture, before the harness resets the peak counter. Use the shared history engine's figures for
  the search's memory.
- Toys, 256 beams, graph engine at batch 2,048: 1,089 req/s, against 2,289 and 2,318 for Beauty
  and Sports. It is a single timed batch; not rerun.

## Not in scope

- Graphs for `generate` or the T5: `generate` is not capturable as one graph.
- Custom kernels. If profiling on the H100 shows attention or the vocabulary projection dominates
  at large batches, that is the next step.
