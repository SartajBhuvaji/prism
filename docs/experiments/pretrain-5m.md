# Cross-category pretraining at 5M parameters

## Question

Can one generator learn from purchase sequences across many Amazon categories and carry that to
categories it never saw? This is the first step toward one model for every category (Phase 6 in
the plan, brought forward). It uses the 4.9M-parameter decoder of the Phase 3 comparisons so the
pipeline and the tests are checked cheaply before a 100M model. Three things are measured:

1. In domain: Recall@10 on held-out purchases in the pretraining categories.
2. Zero-shot: Recall@10 on the 2014 Beauty, Sports and Toys benchmarks, whose categories were
   left out of pretraining, with no training on them.
3. Transfer: the same decoder fine-tuned on each benchmark, against the same decoder trained
   from random weights with everything else equal.

## Data

The Amazon Reviews 2023 release (`McAuley-Lab/Amazon-Reviews-2023` at `2b6d039`) ships 5-core
rating files (every user and item has at least five ratings within a category) already split
leave-last-out: each user's last rating is the test item, the one before it the validation item.
21 of the 26 product categories have them. Pretraining uses 17: the four covering the 2014
benchmarks (`All_Beauty`, `Beauty_and_Personal_Care`, `Sports_and_Outdoors`, `Toys_and_Games`)
are left out.

One sequence is one user in one category, because the 5-core filter and the split are per
category. The build (`tools/build_pretrain_data.py`, `prism.data.amazon2023_5core`) gives:

| | |
|---|---|
| categories | 17 |
| sequences (user, category) | 12,073,759 |
| ratings | 111,173,891 |
| training examples (next-item predictions) | 74,952,614 |
| items | 3,362,571 |

Items are written in the four v0.2 codes (`a23-products-L4`, the residual k-means tokenizer fit on
every 2023 product) that every product already has, plus a fifth code that separates items
sharing all four. Over the 21 categories with 5-core data, 27% of items share their four codes
with another item, and the largest group is 335 items (Clothing). That is more than one
256-value code can separate, so the vocabulary has 512 codes per level. Splitting the catalog by
category does not avoid it: the largest group inside one category is still 335. Measured on the
5-core items before the build:

| category | items | share colliding | largest group |
|---|---:|---:|---:|
| Clothing_Shoes_and_Jewelry | 714,957 | 0.340 | 335 |
| Electronics | 368,228 | 0.313 | 292 |
| Automotive | 267,275 | 0.275 | 266 |
| Tools_and_Home_Improvement | 274,732 | 0.220 | 130 |
| Pet_Supplies | 114,625 | 0.350 | 103 |
| Video_Games | 25,612 | 0.128 | 13 |

Building takes 94 seconds with 8 worker processes and the arrays take about 0.5 GB.

## What "zero-shot" means here

The generator sees no rating from the benchmark categories. The item tokenizer is a different
matter: `a23-products-L4` was fit on every 2023 product, the benchmark categories included, so
the benchmark items' codes come from codebooks that saw items like them. The zero-shot test
therefore measures transfer of purchase behaviour, not of item representation. The 2014
benchmarks also differ from the 2023 data in time (2014 against 1996-2023) and in how the users
were filtered.

## Model and training

- `configs/pretrain/decoder-5m.yaml`: the Phase 3 decoder shape (hidden 192, 8 layers, 6 query
  and 2 KV heads of width 32), 5,205,056 parameters with the larger vocabulary (4,562 tokens).
  No dropout. Batch 1,024, learning rate 1e-3 with 2,000 warm-up steps and inverse square root
  decay, up to 150,000 steps (about two epochs), validation Recall@10 with 20 beams on 5,000
  sequences every 5,000 steps, stopping after 4 checks without improvement.
- Batches are built on the fly from the flat arrays (`prism.train.stream`), sorted by history
  length within runs of 64 batches so rows are padded to similar lengths.
- The loss projects only the six labelled positions of each row onto the vocabulary. The first
  attempt projected every position, while sharing the GPU with the from-scratch runs, and
  managed 1.2 steps/s; alone and with both changes it runs at 13.3 steps/s.

Fine-tuning (`configs/pretrain/decoder-{beauty,toys,sports-120k}-pretrained.yaml`) starts from
the pretrained checkpoint and uses the recipe of `decoder-*-dropout` (dropout 0.1, batch 256,
50,000 steps for Beauty and Toys, 120,000 for Sports). The controls
(`decoder-*-products.yaml`) are identical except that they start from random weights.

## Evaluation

- In domain: the test item of 2,000 seeded sequences per pretraining category, against the full
  3.4M-item catalog, 20 beams, unconstrained.
- Zero-shot: every test user of each 2014 benchmark (leave-one-out, as in Phase 2), against the
  benchmark's own catalog, 20 beams, unconstrained.
- Fine-tuning and controls: `tools/train_tiger.py`'s usual validation and test on every user.

For reference, on the same v0.2 IDs the Phase 2 T5 (`tiger-*-products`) reaches test Recall@10
0.0513 on Beauty, 0.0267 on Sports and 0.0409 on Toys.

## Hardware

Two A100 40GB SXM4 machines, 6.2 GPU-hours in total. Pretraining and three of the six benchmark
runs used the first; the other three ran out of GPU memory there at their first validation check
(six processes and the zero-shot re-test shared 40 GB) and were run again on the second.

## Results

All numbers are from `results/pretrain/decoder-5m.json` and
`results/baselines/decoder-{beauty,toys,sports-120k}-{pretrained,products}.json`. Pretraining ran
at commit `6ce8acc` and the tests at `0a9191c`, which changed only `tools/pretrain.py`'s tests.
Three benchmark runs record `0a9191c` though they started at `6ce8acc`; `train_tiger.py` and the
training code are the same in both.

### Pretraining

Training stopped early at step 40,000 (41M examples, 0.55 epochs, 51 minutes). Validation
Recall@10 on 5,000 sequences:

| step | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall@10 | 0.0090 | 0.0090 | 0.0112 | 0.0124 | 0.0118 | 0.0094 | 0.0122 | 0.0104 |

It stopped improving after about a quarter of an epoch, at a training loss near 2.3.

### In domain

Test Recall@10 on 2,000 sequences per category, against the full 3.4M-item catalog, with the
category's most popular training items as the baseline:

| category | model | most popular |
|---|---:|---:|
| Arts_Crafts_and_Sewing | 0.0065 | 0.0085 |
| Automotive | 0.0070 | 0.0050 |
| Baby_Products | 0.0100 | 0.0165 |
| Cell_Phones_and_Accessories | 0.0095 | 0.0060 |
| Clothing_Shoes_and_Jewelry | 0.0065 | 0.0115 |
| Electronics | 0.0130 | 0.0080 |
| Grocery_and_Gourmet_Food | 0.0095 | 0.0125 |
| Health_and_Household | 0.0115 | 0.0120 |
| Home_and_Kitchen | 0.0030 | 0.0070 |
| Industrial_and_Scientific | 0.0080 | 0.0145 |
| Musical_Instruments | 0.0255 | 0.0270 |
| Office_Products | 0.0120 | 0.0100 |
| Patio_Lawn_and_Garden | 0.0075 | 0.0090 |
| Pet_Supplies | 0.0130 | 0.0130 |
| Software | 0.0860 | 0.0710 |
| Tools_and_Home_Improvement | 0.0025 | 0.0060 |
| Video_Games | 0.0165 | 0.0335 |
| **weighted mean** | **0.0146** | **0.0159** |

The model beats the baseline in 5 categories, ties in one and loses in 11. 98.6% of its beams
are real items. At 2,000 users a category, a difference of 0.003 is within noise, but on
average the 5M model does no better than recommending each category's best sellers. Note that the
baseline is per category, while the model searches all 17 categories' items at once.

### Zero-shot

Test Recall@10 on every test user of the 2014 benchmarks:

| | unconstrained | constrained | most popular (benchmark's own counts) |
|---|---:|---:|---:|
| Beauty | 0.0001 | 0.0028 | 0.0112 |
| Sports | 0.0000 | 0.0017 | 0.0090 |
| Toys | 0.0000 | 0.0033 | 0.0089 |

Unconstrained, 0.02% to 1.5% of the generated IDs exist in the benchmark's catalog: only 15% of
Beauty and Toys items and 24% of Sports items share their first three codes with any pretraining
item, and at most 2% share all four, so the model rarely produces a benchmark item. Constrained to
the benchmark's catalog every beam is a real item, but recall stays at a third or less of the
popularity baseline. At this size, pretraining alone gives no usable zero-shot retrieval.

### Fine-tuning against training from scratch

Test on every user, unconstrained, one seed each:

| benchmark | start | Recall@5 | Recall@10 | NDCG@10 | best validation step |
|---|---|---:|---:|---:|---:|
| Beauty | pretrained | 0.0395 | 0.0564 | 0.0325 | 10k |
| Beauty | random | 0.0370 | 0.0529 | 0.0308 | 10k |
| Toys | pretrained | 0.0292 | 0.0444 | 0.0245 | 10k |
| Toys | random | 0.0276 | 0.0403 | 0.0227 | 10k |
| Sports | pretrained | 0.0170 | 0.0274 | 0.0143 | 25k |
| Sports | random | 0.0168 | 0.0263 | 0.0141 | 15k |

The pretrained start is ahead on all three benchmarks and all three metrics: Recall@10 +0.0035
(+6.6%) on Beauty, +0.0041 (+10.2%) on Toys and +0.0011 (+4.2%) on Sports. Treating the two runs
as independent samples of users, the gaps are about 1.6, 2.0 and 0.9 standard errors of the
difference (both runs are tested on the same users, so the true error is smaller). Each arm is
one seed, so this is a consistent small gain, not an established one. Validation (2,000
users) disagreed on Beauty, where the random start had the higher best score, which shows how
noisy the 2,000-user checks are.

For reference, on the same IDs the Phase 2 T5 reaches 0.0513, 0.0409 and 0.0267, and the dropout
decoders on per-dataset IDs 0.0541, 0.0440 and 0.0311.

### What this says about the 100M run

- The pipeline works end to end: 111M ratings built in 94 seconds, 13.4 training steps/s at batch
  1,024 for the 5M model, checkpoints that load for fine-tuning.
- The 5M model stopped learning after a quarter of an epoch and ends near popularity in domain.
  That fits a model too small to hold 3.4M items in 5.2M weights; a larger model is the direct
  test.
- Zero-shot transfer is blocked mostly by the item IDs: benchmark items sit in code prefixes the
  pretraining catalog barely uses. More parameters will not fix that by themselves; constrained
  decoding is the fair test.
- Fine-tuning from the pretrained model helps a little on all three benchmarks. Seeds would show
  whether the gain is real at 5M; at 100M it should be larger if pretraining matters.
