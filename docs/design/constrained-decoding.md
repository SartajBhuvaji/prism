# Constrained decoding on the GPU

Phase 3, technique 1 (`docs/design/phase3-serving.md`).

## Problem

Unconstrained beam search lets the model write code tuples that are no item. They are dropped
afterwards, so they take beam slots and return nothing: at 1024 beams 4-7% of the decoder's beams
and 1-4% of the T5's are invalid (`results/bench/decoder.json`), a candidate set smaller than the
beam paid for. Hugging Face's way to constrain a search, `prefix_allowed_tokens_fn`, calls a
Python function for every beam at every step and returns a Python list, about two million host
round trips for a test set at 1024 beams; Phase 2 found it unusable and left constrained
evaluation off.

## What it does

`prism.decode.constrain.PrefixMask` holds the catalog's trie as tensors on the GPU, one table per
depth: the sorted, packed prefixes of that length (codes as digits in base 256) and, for each, a
mask of the codes that may follow. A step packs every beam's prefix, finds its row with one
`searchsorted`, and masks the next-token log-probabilities: tokens outside the level's code block,
and codes no item continues with, get -inf. After the last code only the end token is allowed.
Building the tables for a catalog of 12,000-18,000 items takes milliseconds; they hold one boolean
row of 256 per prefix.

Masking happens after the log-softmax, without renormalising, as Hugging Face applies logits
processors. A beam's score therefore stays the model's log-probability of its tokens, the score
exact retrieval ranks items by; a constrained search with as many beams as items returns every
item at its exact score.

It runs in three places:

- `ConstrainedLogitsProcessor`, a Hugging Face logits processor: `generate` with
  `constrained=True` now uses it instead of `prefix_allowed_tokens_fn` (engines
  `hf-generate-constrained-fp16/fp32`). This is the technique on its own, and the form that other
  engines that accept logits processors can load.
- The shared-history search (`prism-shared-constrained-fp16`) and its CUDA graph
  (`prism-graph-constrained-fp16`): every op is on the GPU, so it is captured with the rest of the
  search.

When the beam is wider than the number of valid continuations (at 1024 beams the first step has
at most 256 first codes), the extra beams score -inf; the engines count them as invalid, and
wider steps refill them.

## Checks

- The tensor trie allows exactly the tokens the dictionary trie (`Catalog.children`) allows, for
  every prefix of every item, and nothing after a prefix no item has (tests).
- `generate` with the new processor returns the same items as with `prefix_allowed_tokens_fn`,
  for the T5 and the decoder (tests).
- With as many beams as items, the constrained shared search returns every item at its exact score
  (tests).
- The constrained shared engine returns the same items as constrained `generate` in float32, and
  every beam of every constrained engine is valid, including the CUDA graph (tests; the graph on
  a GPU only).

## Results

From `results/bench/phase3-constrained.json` (`configs/bench/phase3-constrained.yaml`): NVIDIA
H100 80GB, float16, the three T5s and the three dropout decoders, every test user for quality and
2,000 timed requests per batch size. Every setting matches `results/bench/phase3.json`, the same
benchmark without the constraint, so each number below compares the same engine with and without
it. The two runs were on different H100 machines (driver 570 and 580). How it was run:
`docs/experiments/phase3-constrained.md`.

**Every beam is an item.** Validity is 1.0 for every engine, model and beam width. Without the
constraint it fell as low as 0.919 (Toys decoder, shared history engine, 1024 beams).

**Recall@10 does not change**, to four decimals, for any engine, model or beam width: the top 10
were already real items.

**The candidate set grows a little.** The slots that held invalid tuples now hold items, so
Recall@all rises most where validity was lowest. `generate` in float16:

| Model, 1024 beams | Validity without | Recall@all without | Recall@all with |
|---|---|---|---|
| Decoder, Toys | 0.928 | 0.3956 | 0.4053 (+2.5%) |
| Decoder, Beauty | 0.953 | 0.4379 | 0.4428 (+1.1%) |
| Decoder, Sports | 0.992 | 0.4022 | 0.4034 (+0.3%) |
| T5, Toys | 0.962 | 0.4524 | 0.4560 (+0.8%) |
| T5, Beauty | 0.963 | 0.4793 | 0.4818 (+0.5%) |
| T5, Sports | 0.994 | 0.4284 | 0.4292 (+0.2%) |

The gain is about a third of the share of beams that were invalid: the freed slots go to items at
the bottom of the beam, which are the least likely to be the target. Revenue-weighted recall
moves the same way (Toys decoder, 512 beams: 0.3053 to 0.3135). Recall@all is not strictly higher
everywhere. At 128 beams the Beauty T5 returns 0.2196 against 0.2200 without the constraint (9 of
22,363 users; its float32 reference, 1 of 5,000). The constraint changes which partial beams survive each step, so a valid item the
unconstrained search kept can be pushed out by another valid one with a higher score.

**What it costs:**

| Beauty decoder, P50 | Without | With |
|---|---|---|
| `generate`, 128 beams, batch 1 | 32.8 ms | 36.4 ms |
| Shared history, 128 beams, batch 1 | 31.9 ms | 34.9 ms |
| Shared history + CUDA graphs, 128 beams, batch 1 | 8.5 ms | 7.9 ms |
| Shared history + CUDA graphs, 1024 beams, batch 1 | 9.9 ms | 9.3 ms |

- **Without graphs, 2-4 ms per request at batch 1** (+6-13% for `generate`, +9-10% for the
  shared history engine, over every model and beam width), and about the same at batch 8. That
  is what the extra kernels per step cost when Python launches them: packing the prefixes, a
  `searchsorted`, a gather and a mask at each of five steps.
- **With CUDA graphs, nothing measurable.** The constrained graph was 0.4-0.7 ms faster than the
  unconstrained one at batch 1 and 8, for every decoder and beam width. The constraint cannot
  make the search faster, so this is the difference between the two machines, and it means
  differences up to about 8% between the two files are within machine-to-machine variation.
- **Best throughput, within 4% lower to 7% higher** for every engine (Beauty decoder, shared
  history, 128 beams, batch 4,096: 4,352 against 4,373 req/s; T5 `generate`, 128 beams, batch
  512: 712 against 704). At large batches the GPU's work sets the time, and the mask is a small
  part of it. The one exception is the Toys graph at 256 beams, 53% higher, because the
  unconstrained run's batch-2,048 point there was the outlier noted in `cuda-graphs.md`.

Under CUDA graphs, the engine Prism serves with, constrained decoding costs nothing measurable
and every beam returns an item.
