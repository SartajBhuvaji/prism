# Fitting the tokenizer on all of Amazon

## Question

The universal tokenizer v0.1 (`a23-8-L4`) gives 21-33% lower test Recall@10 than semantic IDs fit
on each benchmark. The 2x2 test in v0.11.0 put most of that gap on what the tokenizer was fit on:
8 Amazon 2023 categories, chosen so that Beauty, Sports and Toys stay unseen. Two questions:

1. Does a much broader fit help a catalog whose domain is still unseen? (`a23-broad-L4`)
2. Does fitting on every product category, the benchmarks' domains included, close the gap?
   This is the tokenizer we would publish. (`a23-products-L4`)

## Tokenizers

All are 4 levels x 256 codes, PCA to 64 dimensions, seed 0, codebooks fit on a 300,000-item
sample, as `a23-8-L4` was. Only the training content changes.

| Name | Fit on | Benchmark domains |
| --- | --- | --- |
| `a23-8-L4` (exists) | 8 categories, at most 250,000 items each (1.66M) | unseen |
| `a23-broad-L4` | the 22 product categories outside the benchmarks' domains, every item | unseen |
| `a23-products-L4` | all 26 product categories, every item (about 27M) | seen |
| `a23-products-L4-s3M` | as `a23-products-L4`, codebooks fit on 3M items | seen |
| `a23-8-L4-check` | `a23-8-L4` refit on the new machine | unseen |

Product categories are `PRODUCT_CATEGORIES` in `src/prism/data/amazon2023.py`: everything except
books, film, music, gift cards, magazine subscriptions and `Unknown`. The broad set drops
`All_Beauty`, `Beauty_and_Personal_Care`, `Sports_and_Outdoors` and `Toys_and_Games`. It is not
perfectly disjoint from the benchmarks (clothing includes sportswear, health includes personal
care); it has no category named for them.

`a23-products-L4-s3M` checks whether 300,000 items are too few to fit 256 codes over 27M items.
`a23-8-L4-check` and `tiger-beauty-universal-check` show how much results move across hardware
(fp16 embeddings and training are not bit-identical across GPUs), which sets the noise floor for
comparing the new runs against the earlier ones.

## Runs

TIGER with the standard settings, the same configs as the universal runs except the IDs:

- `tiger-{beauty,toys}-broad`, `tiger-sports-broad-120k`
- `tiger-{beauty,toys}-products`, `tiger-sports-products-120k`
- `tiger-beauty-universal-check`

Compare against `tiger-{beauty,toys}`, `tiger-sports-120k` (per-dataset IDs) and
`tiger-{beauty,toys}-universal`, `tiger-sports-universal-120k` (`a23-8-L4`).

## Steps

Disk: the 26 raw files are 77 GB. items.jsonl is roughly a third of that and the embeddings
about 41 GB (27M x 768 x 2 bytes). With 250 GB free, keep the raw files; otherwise pass
`--drop-raw` to the full read. The capped read goes first because it needs 8 of the same raw
files.

```bash
# 1. The 2014 benchmarks (checked against TIGER's statistics).
python tools/prepare_amazon.py

# 2. Read the capped 8-category sample for the check, then every product category (CPU only;
#    run 3-4 full reads at once on disjoint --category lists).
python tools/build_amazon2023_content.py --cap 250000 --stage read
python tools/build_amazon2023_content.py --products --cap 0 --stage read

# 3. Encode (GPU). Two processes on disjoint --category lists keep the GPU busier.
python tools/build_amazon2023_content.py --products --cap 0 --stage encode --batch-size 256
python tools/build_amazon2023_content.py --cap 250000 --stage encode --batch-size 256

# 4. Fit the tokenizers.
python tools/train_tokenizer.py --name a23-broad-L4 --train amazon2023-full/broad --fit-sample 300000
python tools/train_tokenizer.py --name a23-products-L4 --train amazon2023-full/products --fit-sample 300000
python tools/train_tokenizer.py --name a23-8-L4-check --train amazon2023/all --fit-sample 300000
python tools/train_tokenizer.py --name a23-products-L4-s3M --train amazon2023-full/products --fit-sample 3000000

# 5. Which benchmark items the 2023 content contains.
python tools/check_asin_overlap.py

# 6. TIGER, all seven at once.
for c in tiger-beauty-broad tiger-toys-broad tiger-sports-broad-120k \
         tiger-beauty-products tiger-toys-products tiger-sports-products-120k \
         tiger-beauty-universal-check; do
  nohup python -u tools/train_tiger.py --config configs/$c.yaml > runs/$c.log 2>&1 &
done

# 7. The tables.
python tools/compare_runs.py --tokenizers a23-8-L4 a23-8-L4-check a23-broad-L4 a23-products-L4 a23-products-L4-s3M
python tools/compare_runs.py --runs \
  tiger-beauty tiger-beauty-universal tiger-beauty-universal-check tiger-beauty-broad tiger-beauty-products \
  tiger-toys tiger-toys-universal tiger-toys-broad tiger-toys-products \
  tiger-sports-120k tiger-sports-universal-120k tiger-sports-broad-120k tiger-sports-products-120k
```

## What gets committed

- `results/data/amazon2023_full.json`, `results/data/amazon2014_in_2023.json`
- `results/tokenizer/{a23-broad-L4,a23-products-L4,a23-products-L4-s3M,a23-8-L4-check}.json`
- `results/baselines/` for the seven runs
- the tokenizer directories under `handoff/tokenizers/` (under 1 MB each), so the numbers can be
  checked on another machine. They are removed before the branch is merged.

Nothing under `data/`, `models/` or `runs/`.

## Results

Run on an H100 80GB on 2026-11-29: 27,436,639 titled items across the 26 product categories,
encoded in about 90 minutes; 4.9 hours wall-clock in all, 3.9 of them on the GPU. The collision
rates were recomputed from the tokenizer files on embeddings computed on a different GPU and
agree to within 0.0007.

Test Recall@10, and the change against per-dataset IDs:

| Dataset | Per-dataset IDs | `a23-8-L4` (v0.1) | `a23-broad-L4` | `a23-products-L4` |
| --- | --- | --- | --- | --- |
| Beauty | 0.0541 | 0.0428 (-21%) | 0.0420 (-22%) | 0.0513 (-5%) |
| Toys | 0.0482 | 0.0336 (-30%) | 0.0271 (-44%) | 0.0409 (-15%) |
| Sports (120k steps) | 0.0321 | 0.0216 (-33%) | 0.0270 (-16%) | 0.0267 (-17%) |

- Fitting on every product category raises Recall@10 over v0.1 by 20-24% on all three
  benchmarks and leaves a gap of 5-17% to per-dataset IDs.
- Breadth alone does not reliably help an unseen domain: the broad tokenizer matches v0.1 on
  Beauty, is worse on Toys and better on Sports, where it matches the products tokenizer.
- The noise floor is about 5%: `tiger-beauty-universal-check` (v0.1 refit and retrained on the
  H100) gave 0.0405 against 0.0428. Every run is a single seed.
- The 2023 content contains at least 51% (Beauty), 57% (Sports) and 60% (Toys) of the
  benchmark items (`results/data/amazon2014_in_2023.json`). The products tokenizer has seen
  their text, as a per-dataset tokenizer sees all of it, but not their interactions.
- Codebooks fit on 3M items instead of 300,000 give similar collision rates
  (`a23-products-L4-s3M`); 300,000 is enough at this size.
