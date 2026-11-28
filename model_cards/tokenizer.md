---
{{license_line}}tags:
- tokenizer
- semantic-id
- semantic-ids
- sid
- ads
- advertising
- generative-retrieval
- recommendation
- recommender-system
---

# {{repo}}

A semantic-ID tokenizer for generative ad retrieval, from
[Prism](https://github.com/SartajBhuvaji/prism). It maps an item's title, brand, category and
description to a short tuple of codes, so that a sequence model can generate items code by code.
Similar items share their leading codes. A new item gets an ID from its text alone.

{{status}}

## Use

```bash
pip install "prism[embed,hub] @ git+https://github.com/SartajBhuvaji/prism"
prism tokenize catalog.csv --tokenizer {{repo}} --out semantic_ids.csv
```

`catalog.csv` needs an `id` column and any of `title`, `brand`, `category`, `description`.
From Python:

```python
from prism.tokenizer.tokenizer import SemanticIDTokenizer

tokenizer = SemanticIDTokenizer.from_pretrained("{{repo}}")
ids = tokenizer.tokenize([{"title": "Vitamin C face serum", "brand": "Glowly"}])
```

## How it works

1. Text: `Title: ...; Brand: ...; Category: ...; Description: ...`, skipping missing fields.
   Price is left out.
2. Embedding: `{{encoder_model}}` at revision `{{encoder_revision}}`, [CLS] vector,
   L2-normalised, at most {{encoder_max_length}} tokens.
3. Projection: centred and projected onto {{projection}}.
4. Codes: residual k-means, {{levels}} levels of {{codebook_size}} codes.
5. Uniqueness: one more code, 0, 1, 2, ... for items in the same catalog that share all
   {{levels}} codes.

## Training data

{{training_data}}

## Licence and use

{{use_terms}}

Neither Amazon review release (2014 or 2023) states a licence for its data; the dataset pages
ask users to cite the papers. This tokenizer stores only codebooks and a projection fitted to
embeddings of item text. It contains no item text and no embeddings. Details:
[data/LICENSES.md](https://github.com/SartajBhuvaji/prism/blob/main/data/LICENSES.md).

## Results

Collision rate is the share of items whose {{levels}} codes are shared with another item before
the uniqueness code is added. Lower is better. It is a proxy: retrieval recall with this
tokenizer has not been measured yet.

| Catalog | In training data | Items | Collision rate | Largest group | Codes used per level |
| --- | --- | --- | --- | --- | --- |
{{results}}

Numbers come from `{{report_path}}` in the Prism repository.

## Limits

- Trained on English Amazon product text. Other languages and non-product ads are untested.
- Not tested in a production ad system.
- Collision rate is not retrieval quality.

## Files

- `config.json`: encoder, projection and codebook settings, and the training sources
- `projection.npz`: mean, components and scale of the projection
- `codebooks.npy`: {{levels}} x {{codebook_size}} x {{out_dim}} codebooks
