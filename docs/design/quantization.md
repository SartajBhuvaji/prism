# Phase 5: quantization

Phase 5 asks what lower-precision numbers cost in retrieval quality and buy in speed and memory,
for the 100M generator at 128 to 1,024 beams. The headline the plan looks for: whether a wider
beam at lower precision beats a narrower beam in 16 bits at the same latency.

## Formats

| Name | Weights | Activations | Kernel (torchao 0.18) | GPU |
| --- | --- | --- | --- | --- |
| `fp8` | float8 e4m3, one scale per output channel | float8 e4m3, one scale per token, computed on the fly | row-wise scaled matmul | Hopper or newer |
| `int4` | 4-bit integers, asymmetric, groups of 128 | bfloat16 | tinygemm | Ampere or newer |
| `nvfp4` | float4 e2m1 in blocks of 16, float8 block scales, one float32 scale per tensor | the same, on the fly | NVFP4 matmul | Blackwell |

For the KV cache: `fp8` (float8 e4m3) and `int4` (asymmetric), with one scale per stored vector
(one token, one head).

Only the transformer blocks' linear layers change: the attention projections and the MLP, 100.7M
of the 100M model's 104.2M weights (97%). The embedding and the output layer, which Prism's
decoders tie (3.5M weights), stay in full precision, as vLLM and torchao do by default; the
output layer scores every code at every step.

## Two paths: simulation for quality, kernels for speed

`prism.quant.simulate` rounds the weights of a copy of the model to the format once, and rounds
each layer's input on the way in for the formats that quantize activations. The rounding is the
kernels' own, so the stored values are the same; only the matrix products differ, which a
kernel runs on the low-precision values with higher-precision accumulation. Recall measured this
way is the format's recall, on any device, a CPU included. Engines take the format as a suffix:
`prism-shared-fp32-wint4-kvfp8`.

`prism.quant.kernels` quantizes a bfloat16 copy of the model with torchao, so the layers store
the format and run its kernel. That is what latency, throughput and memory are measured on. The
engines are the bf16 ones: `prism-graph-bf16-wfp8` runs the whole search as CUDA graphs over
torchao's FP8 kernels.

Running both on the GPU checks one against the other: the simulated and the real engine should
return nearly the same items, and their recall should agree within noise.

## The KV cache is simulated only

Prism's search stores the history's keys and values once per request and each beam's own few
tokens separately, and attends over both with batched matrix products in 16 bits
(docs/design/shared-history-kv.md). Storing the cache in FP8 and converting it back to 16 bits
before each product would read more memory per step than it saves, so it would measure a slower
stand-in rather than the format. A real gain needs an attention kernel that reads FP8 or INT4
keys and values directly, which the shared-history layout would have to be fitted to. So this
phase measures what a lower-precision cache costs in quality, and its memory saving by
arithmetic; its speed waits for such a kernel. The hook (`kv=` in `prism.decode.shared`) is where
it would go.

## Order of work

1. **Quality on CPU** (`configs/bench/quant-quality-cpu.yaml`): every weight format times every
   cache format at 128 beams, on 300 test users of each 2014 benchmark, with the 100M generator
   fine-tuned on that benchmark. Cheap, and it shows which formats are worth timing.
2. **Quality and speed on an H100** (`configs/bench/quant.yaml`): the bf16 engines with real FP8
   and INT4 kernels, timed at every beam width and batch size, against the 16-bit engine; quality
   on 5,000 users at every width, including the simulated cache formats; and the simulated
   weight formats beside the real ones as the check above. Runbook:
   docs/experiments/quantization.md.
3. **NVFP4 on a Blackwell GPU**, the same config with `-wnvfp4`, if one is available.
