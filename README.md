# prism

Ads ML research: models, serving and evaluation. The exact scope is still being
decided.

## Status

Early. The repo has the scaffold only: package skeleton, tests, CI, release
workflow and a paper template.

## Layout

| Path | Contents |
| --- | --- |
| `src/prism/` | package |
| `tests/` | pytest suite |
| `notebooks/` | notebooks, committed with outputs |
| `tools/` | scripts that are not part of the package |
| `docs/research/` | reading notes and reference papers |
| `docs/latex/` | the paper |

## Development

```bash
make install    # editable install and pre-commit hooks
make check      # lint, types, tests, notebook check
make paper      # build the paper (latexmk, or tectonic if missing)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branches, PR labels and releases.

## License

MIT
