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

Early. The package layout, CLI entry point, paper outline and reading list are in place. No
models or results yet.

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
