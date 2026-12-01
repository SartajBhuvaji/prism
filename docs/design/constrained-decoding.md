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

## What to measure

Validity (1.0 by construction), Recall@all and revenue-weighted recall at 128-1024 beams against
unconstrained search: the slots that held invalid tuples now hold items, so recall over the
candidate set should rise most where validity was lowest (the decoder at 1024 beams). The cost is
a lookup and a mask per step; its effect on latency and throughput is measured on the H100 with
the other techniques.
