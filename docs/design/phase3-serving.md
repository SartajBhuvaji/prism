# Phase 3: decoder-only generator and serving techniques

Phase 3 trains a decoder-only generator and measures serving techniques against the Phase 2
baseline. This note says what the baseline showed, which existing engines Phase 3 compares
against, what Prism builds itself, and in what order.

## What the baseline showed

`results/bench/baseline.json` (Hugging Face `generate`, float16, H100 80GB) fixes three facts
that decide where serving work pays off:

1. **The top 10 is already exact at 128 beams.** Recall@10 is the same at every width.
   What a wider beam buys is the candidate set: recall over all returned candidates rises
   2.2-2.7x from 128 to 1024 beams. Every technique is therefore judged on recall over the
   candidate set and overlap with exact retrieval at K = 100 and K = beam width, not on
   Recall@10.
2. **Large batches are bound by memory.** Beams times the largest batch that fits is 65,536 at
   every width, and throughput at that batch falls about tenfold from 128 to 1024 beams. In
   `generate` each beam carries its own copy of the encoded history and its attention cache,
   so memory per request grows with the beam. Sharing the history across beams attacks this
   directly.
3. **Single requests are bound by fixed costs.** At batch size 1, P50 goes from 34 to 38 ms
   while the beam grows eightfold, so most of the time does not grow with the GPU work. That
   points to per-step overhead (Python, kernel launches, the beam bookkeeping in `generate`),
   which a profile of one request should confirm before work starts. CUDA graphs and a fused
   beam step attack it.

The history is short: at most 20 items of 4 codes, about 80 tokens. That matters when reading
other engines' results, which are mostly measured with 1,000-5,000 token contexts.

## Engines to compare

All engines run the same decoder-only checkpoint, so the generator must use an architecture
they all load. Qwen3 blocks with a semantic-ID vocabulary fit every engine below.

| Engine | What it is | Role in Phase 3 |
| --- | --- | --- |
| Hugging Face `generate` | The Phase 2 engine, now on the decoder-only model | Reference for recall and the slowest point |
| SGLang beam search | Beam search in SGLang. Large beams are in a pull request, not merged ([sgl-project/sglang#15645](https://github.com/sgl-project/sglang/pull/15645)) | General serving engine |
| vLLM | Offline beam search (`LLM.beam_search`), but no tuned beam path in the server | General serving engine, if a fair beam path exists |
| NVIDIA `sid-gr-inference` | A serving runtime for semantic-ID generation in [NVIDIA/recsys-examples](https://github.com/NVIDIA/recsys-examples), Apache-2.0 | Strongest baseline |
| Prism engine | Our beam search with the techniques below, added one at a time | What Phase 3 measures |

### NVIDIA `sid-gr-inference`

Read on 2026-11-30 from `examples/sid-gr-inference` in NVIDIA/recsys-examples. It already does
much of what the plan lists for Phase 3:

- The history's KV cache is stored once per request (`ContextKV`) and only the few decoded tokens
  per beam (`BeamKV`); a dedicated decode attention kernel (`gr_decode_atten`, CuTe DSL) reads
  both, so the cache is never copied per beam or reordered after pruning.
- Item-constrained decoding with tries and masks, dynamic beam policies (fixed, scheduled,
  score-margin), continuous batching by request and active beams, and CUDA graphs for prefill
  and decode.
- An HTTP server with SGLang-compatible output.

Its published comparison is Qwen3-1.7B on an H100 at 256 beams and 3 output tokens: 1.9-2.3x
faster than the SGLang beam search branch offline (context 1,000 and 5,000) and about 1.85x the
requests per second online (context 5,000). Its kernels need SM80 or newer (A100, H100, B200), so
it does not run on the local RTX 2060.

**Checked on 2026-11-30** (recsys-examples at `bb2569c`, on an A100; `tools/check_sid_gr.py`,
`results/serving/sid_gr_check.json`):

- The decode attention kernel is not in the public repository. `gr-decode-attention` is a git
  submodule whose repository is not public, and the only decode backend in the public code is a
  placeholder. The runtime's speed cannot be measured from the public code.
- Everything else runs on our checkpoint: loading, prefill, the beam loop and the beam path.
  With decode attention written in PyTorch to the kernel's contract, it returns the same beam
  paths as Hugging Face beam search on `decoder-beauty-dropout` in float32 at 128 and 1024 beams
  (500 Beauty test users), and the same Recall@10 and Recall@all. In bfloat16, its default,
  98.5-98.9% of paths are shared and recall is unchanged.
- It reads `rope_theta` from the top level of `config.json` and falls back to Qwen's 1e6 when it
  is missing. transformers 5 writes it only under `rope_parameters`, so our checkpoints were
  read with the wrong RoPE base without a warning. Prism's decoder checkpoints now carry it at
  both places (`prism.models.decoder.save`).

Its `examples/sid_gr` training example is a Megatron-Core decoder, so neither part can load the
Phase 2 T5 checkpoints. Both can load the Phase 3 decoder-only model if its architecture is
Qwen3; that is the main reason to choose Qwen3 blocks.

What it does not do, and Prism does:

- It reports latency and throughput, and checks that its beams match SGLang's. It does not
  report recall, overlap with exact retrieval, or revenue-weighted recall. Prism's harness
  measures each engine on the same quality metrics, so techniques can be compared at matched
  recall.
- It is its own runtime. Prism's constrained decoding is planned as a logits processor for vLLM
  and SGLang, so it helps users of those engines.
- It does not share decoder layers across beams (LazyAR-style), page the beam KV with block-ID
  reordering, or speculate (Phase 4).

## What Prism builds

Each technique is added to the Prism engine on its own, measured, then combined:

1. **Constrained decoding.** A trie or bitmask over valid codes on the GPU, as a logits processor
   that vLLM and SGLang can load. Removes invalid candidates (validity was 0.96-0.99 at 1024
   beams), so the candidate set is all real items.
2. **History KV shared across beams.** One copy of the history per request. Expected to raise the
   largest batch that fits, and throughput with it, most at 1024 beams.
3. **CUDA graphs over the decode loop and a fused beam step.** Expected to cut the fixed cost per
   step that dominates at batch size 1.
4. **Paged beam KV with block-ID reordering.** Reorders block tables, not KV, after each pruning.
5. **Shared lower layers (LazyAR-style).** The lower decoder layers run once and are shared
   across beams; sweep how many. This one changes what is computed, so its recall cost must be
   measured, not assumed.
6. **Dynamic beam width.** Narrow the beam where the scores are decisive.

Techniques 2 and 3 overlap with `sid-gr-inference`. Prism implements them to measure each one's
effect in isolation; the comparison with `sid-gr-inference` shows how close a simple
implementation gets to a dedicated runtime.

## The generator

- Qwen3 architecture, 100-500M parameters, semantic-ID vocabulary (the 4 x 256 codes, user
  buckets and special tokens), trained on the same Amazon 2014 splits as Phase 2 so recall is
  comparable with the T5 baseline.
- Start with the smallest size that matches the T5 baseline's Recall@10 on Beauty; a larger
  model is only worth its serving cost if it raises recall.
- `sid-gr-inference` accepts a vocabulary this small (3,026 tokens) and head dimension 32
  without changes, once `rope_theta` is at the top level of the config (see above).
- Qwen3 has no dropout outside attention, and without it the decoder fits the training set
  within 10k steps. Dropout on the embeddings and each block's output, as in the T5, is added in
  training only; see `docs/experiments/decoder-generator.md`.

## Order of work

1. Decoder-only training on Beauty, small model, locally on the RTX 2060 to get the code right;
   full runs on a rented GPU.
2. Load the checkpoint in `sid-gr-inference`, SGLang (beam search branch) and Hugging Face
   `generate`. Confirms the architecture choice before any technique is built.
3. Add the engines to `prism bench` (`prism.bench.engines`); a server engine gets the load
   generator described in `benchmark-harness.md`.
4. Baseline run of all engines on an H100, same requests and settings as Phase 2.
5. Techniques 1-6 in the Prism engine, each measured alone, then combined.
6. Ablation table in the paper: each technique alone and combined, at 128, 256, 512 and 1024
   beams, at matched recall.

What the RTX 2060 can do: training and tests for small models, engine correctness, smoke runs.
What needs an H100: every timed result (latency on a different GPU is not comparable with the
baseline), and anything that runs `sid-gr-inference`.

## Done when

- The decoder-only generator is within the noise floor of the T5 baseline's Recall@10, or the
  gap is explained.
- Every engine above (or a stated reason it was dropped) is in `results/bench/`, measured by the
  same harness.
- The ablation table shows each technique's effect on recall over the candidate set, latency
  and throughput, alone and combined, at all four beam widths.
