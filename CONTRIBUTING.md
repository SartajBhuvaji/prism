# Contributing

## Setup

```bash
make install
```

## Before pushing

```bash
make check
```

`make check` runs `tox -e lint,type,py,notebooks`, which is what CI runs.
`make fmt` fixes formatting and the autofixable lint findings.

## Commits and branches

Branch off `main`. Make one commit per unit of work, with a short message that
says what changed. Open a PR when the branch is ready.

## Notebooks

If your change adds a notebook under `notebooks/`, read
[notebooks/README.md](notebooks/README.md) first. Logic goes in `src/prism/`,
the notebook calls it. Commit the notebook with its outputs; `tox -e notebooks`
fails if they were stripped.

## Pull requests

Every PR needs exactly one version label:

| Label | Version bump | Use for |
| --- | --- | --- |
| `patch` | 0.1.0 to 0.1.1 | bug fixes, docs, internal changes |
| `minor` | 0.1.0 to 0.2.0 | new functionality, backwards compatible |
| `major` | 0.1.0 to 1.0.0 | breaking changes to the public API |

The `PR label` check fails until one is set. It also fails on two or more, so
remove the old label when changing your mind.

Add any of these as well, as many as apply. They do not affect the release.

| Label | Use for |
| --- | --- |
| `bug` | something broken |
| `enhancement` | new feature or improvement |
| `documentation` | docs and READMEs |
| `refactor` | restructuring with no behaviour change |
| `tests` | test coverage and test tooling |
| `performance` | latency, throughput or memory |
| `security` | security and safety |
| `experiment` | a training run, ablation or sweep |
| `eval` | benchmarks, metrics and eval code |
| `data` | dataset generation, labelling, loading |
| `training` | training code and recipes |
| `calibration` | ECE, Brier, temperature fitting |
| `paper` | paper text, figures, bibliography |
| `dependencies` | dependency changes |
| `github_actions` | workflow changes |
| `blocked` | waiting on something else |
| `needs-discussion` | design choice to settle first |

When the PR merges, the release workflow bumps the version in `pyproject.toml`,
moves the `Unreleased` changelog entries under the new version, tags `vX.Y.Z`
and publishes a GitHub release.

Put user-visible changes under `## [Unreleased]` in `CHANGELOG.md` as part of
your PR.

Python dependencies are `>=` floors with no lockfile. Bump the actions in
`.github/workflows/` by hand when a runner image or action version is retired.

## Paper

The paper lives in `docs/latex/` and holds only what belongs in a paper. Rebuild `main.pdf` with
`make paper` before committing a change to it.
