# prism

An open toolkit for generative ad retrieval. Each ad gets a short code, a semantic ID, built
from its content. A small transformer generates the codes of the best ads for a user, and beam
search returns a few hundred candidates within an ads latency budget.

Prism will ship:

1. A universal ad tokenizer that turns an ad's title and description into a semantic ID, with no
   training on the user's side.
2. A pretrained generator in BF16, FP8 and INT4, for fine-tuning on a company's own logs.
3. The `prism` package and command-line tool: tokenize a catalog, fine-tune, and serve with
   constrained, quantized beam search.
4. An open benchmark of serving techniques (KV sharing, LazyAR-style decoding, speculative
   decoding, FP8/INT4/NVFP4) that measures recall against latency at beam widths from 128 to
   1024.

Prism covers the retrieval stage only. It does not run auctions, bidding or final ranking. The
public datasets it uses are not ad logs, so any revenue metric uses synthetic bids.

## Status

The tokenizer, a baseline generator and the benchmark harness are done:

- Tokenizer v0.2, fit on all 26 Amazon 2023 product categories (27.4M items), is on Hugging
  Face as [`sartajbhuvaji/prism-ads-semantic-id-tokenizer`](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-tokenizer).
- TIGER-style generators (a 4.85M-parameter T5) on the Amazon 2014 Beauty, Sports and Toys
  benchmarks. On Beauty and Toys they match an independent reproduction of TIGER
  (`results/baselines/`). The checkpoints are on Hugging Face, private for now:
  `sartajbhuvaji/prism-tiger-{beauty,sports,toys}`.
- `prism bench` measures recall, overlap with exact retrieval, P50/P99 latency, throughput and
  memory for any engine behind one interface. The first engine is Hugging Face `generate`.

Phase 3 is under way: a decoder-only generator, a shared history KV cache, CUDA graphs and
constrained decoding on the GPU are done (`docs/design/`). On an H100 the decoder serves one
request in about 9 ms, against 33-39 ms under `generate`, at the same recall
(`results/bench/phase3.json`). Constrained to real items, every beam it returns is an item, at no
measurable cost (`results/bench/phase3-constrained.json`).

Phase 6 has started. A 104M-parameter decoder pretrained on 111M purchases across 17 Amazon
categories beats per-category best sellers in domain (mean Recall@10 0.0274 against 0.0159)
(`results/pretrain/decoder-100m.json`, `docs/experiments/pretrain-100m.md`). Fine-tuned on Beauty,
Toys and Sports, with each start given its best recipe and three seeds, it beats the same model
trained from scratch by 14-28% test Recall@10 (`results/finetune/recipe.json`). The model to
publish, pretrained on all 21 categories with 5-core data (125M ratings), scores mean in-domain
Recall@10 0.0257 against 0.0135 for best sellers (`results/pretrain/decoder-100m-release.json`,
`docs/experiments/finetune-and-release.md`). It is public on the Hugging Face Hub as
[`sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m`](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m).

### Try the generator

`spaces/generator_demo` is a demo for people new to recommendation: pick products someone
bought, see what the generator suggests next by name, and read how it got there (the product codes
it reads, how beam search ranks its guesses, and how a code narrows 3.9M products down to one).
It needs the catalog's titles, about 75 GB of metadata streamed once (`build/titles`, ~2 hours):

```bash
python tools/build_item_titles.py --release <staged release> --out build/titles
pip install gradio==6.33.0
TITLES_DIR=build/titles python spaces/generator_demo/app.py
```

It runs on CPU in about 3 GB of memory. `tools/hf_upload_space.py` uploads it as a Hugging Face
Space; it is not hosted yet.

## Fine-tune on your own logs

`prism tokenize` gives each catalog item a semantic ID; `prism finetune` adapts a pretrained
generator to your interaction logs.

```bash
# catalog.csv: id plus any of title, brand, category, description
prism tokenize catalog.csv --tokenizer sartajbhuvaji/prism-ads-semantic-id-tokenizer \
  --out semantic_ids.csv

# logs.csv (or .parquet): user_id, item_id, timestamp, and optionally event_type
prism finetune logs.csv --semantic-ids semantic_ids.csv --model <pretrained checkpoint> \
  --out my-model
```

Each user's interactions in time order form one sequence; the last item is held out for test and
the one before it for validation, and users with fewer than three catalog items are dropped.
Training keeps the checkpoint with the best validation Recall@10. `my-model/` holds the model,
the catalog it serves (`items.txt`, `semantic_ids.npy`), the recipe (`prism_config.yaml`) and
`metrics.json`, which reports validation and test recall next to recommending your most popular
items, so you can see what fine-tuning bought. The recipe's defaults (`prism finetune --help`:
learning rate 1e-4, dropout 0.2) are the ones the 100M fine-tuning sweep picked on validation
(`docs/experiments/finetune-and-release.md`). The pretrained checkpoint is not public yet.

## Baseline benchmark

Hugging Face `generate` in float16 on one H100 80GB, for the three per-dataset generators
(`results/bench/baseline.json`; how to rerun it: `docs/experiments/baseline-benchmark.md`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/bench/recall_throughput_dark.png">
  <img alt="Recall over all returned candidates against requests per second at 128, 256, 512 and 1024 beams, for Beauty, Sports and Toys. Recall more than doubles from 128 to 1024 beams while throughput falls about tenfold." src="results/bench/recall_throughput_light.png" width="520">
</picture>

| Model | Recall@10 | Recall@all, 128 → 1024 beams | Requests/s at the largest batch, 128 → 1024 | P50 at batch 1, 128 → 1024 |
| --- | --- | --- | --- | --- |
| Beauty | 0.0542 | 0.22 → 0.48 | 658 → 69 | 33.7 → 38.3 ms |
| Sports | 0.0334 | 0.16 → 0.43 | 707 → 69 | 33.9 → 38.5 ms |
| Toys | 0.0483 | 0.20 → 0.45 | 707 → 69 | 34.0 → 38.1 ms |

Recall@10 does not change with the beam: 128 beams already return the exact top 10. What a wider
beam buys is a larger candidate set for ranking, at the cost of throughput. Latency at batch 1
barely moves: for a model this small it is mostly work on the host, not on the GPU.

## Layout

| Path | Contents |
| --- | --- |
| `src/prism/` | package: `data`, `tokenizer`, `models`, `train`, `decode`, `quant`, `serve`, `bench`, `cli.py` |
| `configs/` | one YAML per experiment |
| `results/` | benchmark outputs and plots |
| `model_cards/` | Hugging Face model card templates |
| `tests/` | pytest suite |
| `notebooks/` | notebooks, committed with outputs |
| `tools/` | scripts that are not part of the package |
| `docs/research/` | reading list and notes on papers, blogs, docs and datasets |
| `docs/latex/` | the paper |

## Development

```bash
make install    # editable install and pre-commit hooks
make check      # lint, types, tests, notebook check
make paper      # build the paper (latexmk, or tectonic if missing)
prism --help    # the command-line tool
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branches, PR labels and releases.

## License

MIT
