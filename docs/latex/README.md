# LaTeX sources

`main.tex` is the paper, `references.bib` the bibliography, and `main.pdf` the compiled paper.
The ICML 2025 style files are included so it builds without a TeX Live install that has them.

```bash
make paper
```

That runs latexmk if it is installed and tectonic otherwise. `main.pdf` is committed so it can be
read without building. Rebuild it before committing a change to the paper. CI also builds the
paper on every PR and attaches the PDF to the run.

The paper holds only paper content.

To add a citation from arXiv:

```bash
python tools/arxiv_bib.py 2602.22732 >> docs/latex/references.bib
```

Check the entry by hand, then cite it with `\cite{key}`. Put acronyms in the title in braces
(`{LLM}`) so the style does not lowercase them.

Figures go in `figures/` as PDF.
