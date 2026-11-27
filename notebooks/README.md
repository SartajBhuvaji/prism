# Notebooks

Notebooks are for looking at things: a dataset, a latency curve, a
result table. They are numbered in the order the work happened, for example
`00_baseline.ipynb`.

## Notebook or package

Logic lives in `src/prism/` and notebooks call it. A code cell should look
like

```python
from prism.eval import recall_at_k

recall = recall_at_k(predicted, relevant, k=10)
```

and not contain the implementation. The same code has to be callable from
training and eval scripts later. Markdown, plots and one-off inspection can
stay in the notebook.

## Committed outputs

Commit notebooks with their outputs. The outputs show that the notebook ran and
produced what its text says, and some runs need a rented GPU that CI does not
have. `tox -e notebooks` fails a notebook that has no outputs, has cells that
never ran, recorded an error, or does not parse.

## Running

```bash
make install
jupyter lab
```
