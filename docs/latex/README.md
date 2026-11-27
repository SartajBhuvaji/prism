# LaTeX sources

`main.tex` is the paper, with one file per section in `sections/`. `references.bib` is the
bibliography and `main.pdf` the compiled paper. The ICML 2025 style files are included so it
builds without a TeX Live install that has them. Switching templates should only touch
`main.tex`.

```bash
make -C docs/latex    # or `make paper` from the repo root
```

That runs latexmk if it is installed and tectonic otherwise. `main.pdf` is committed so it can be
read without building. Rebuild it before committing a change to the paper. CI also builds the
paper on every PR and attaches the PDF to the run.

The paper holds only paper content. Sections not written yet carry their outline as LaTeX
comments, so only the headings show in the PDF.

## Figures and tables

`figures/` (PDF) and `tables/` (`.tex`) are generated from `results/` by scripts in `tools/`.
Rerunning an experiment and its script updates the paper. Nothing in them is drawn or typed by
hand.

## Citations

Cite a source only once it has a notes file in `docs/research/` and a row in the reading list
there. To add an arXiv entry:

```bash
python tools/arxiv_bib.py 2602.22732 >> docs/latex/references.bib
```

Check the entry by hand, then cite it with `\cite{key}`. Put acronyms in the title in braces
(`{LLM}`) so the style does not lowercase them. Entries for sources that are not on arXiv are
written by hand from the paper's own title page; give a DOI rather than page numbers you have not
checked.
