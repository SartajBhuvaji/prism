---
{{license_line}}library_name: prism
base_model: {{encoder_model}}
datasets:
- McAuley-Lab/Amazon-Reviews-2023
tags:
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

A semantic-ID tokenizer for generative ad retrieval, from the Prism project. It maps an item's
title, brand, category and description to a short tuple of codes (a semantic ID), so that a
sequence model can generate items code by code instead of searching an index. Similar items share
their leading codes, and a new item gets an ID from its text alone, with no interaction history.

This is version {{version}}. It was fit once, on item text from {{training_items}} Amazon products, and
is meant to be applied to any catalog without further training.

A generator built on these codes (version 0.2), pretrained on Amazon purchases to recommend items
by generating their semantic IDs, is at
[`sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m`](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m).

## Quick start

The arrays are in `tokenizer.safetensors` and the settings in `config.json`, so the tokenizer
runs with standard libraries:

```python
# pip install numpy torch transformers safetensors huggingface_hub
import json

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from transformers import AutoModel, AutoTokenizer

repo = "{{repo}}"
config = json.load(open(hf_hub_download(repo, "config.json")))
arrays = load_file(hf_hub_download(repo, "tokenizer.safetensors"))
text_tokenizer = AutoTokenizer.from_pretrained(
    config["encoder_model"], revision=config["encoder_revision"]
)
encoder = AutoModel.from_pretrained(
    config["encoder_model"], revision=config["encoder_revision"]
).eval()

text = "Title: DHS Clear Shampoo 8 Fl Oz; Brand: Person & Covey; Category: Beauty > Hair Care > Shampoos"
with torch.no_grad():
    batch = text_tokenizer(
        [text], truncation=True, max_length=config["encoder_max_length"], return_tensors="pt"
    )
    embedding = torch.nn.functional.normalize(
        encoder(**batch).last_hidden_state[:, 0], dim=-1
    ).numpy()

residual = (embedding[0] - arrays["mean"]) @ arrays["components"] / arrays["scale"]
codes = []
for codebook in arrays["codebooks"]:
    nearest = int(((codebook - residual) ** 2).sum(axis=1).argmin())
    codes.append(nearest)
    residual = residual - codebook[nearest]
print(codes)  # {{levels}} codes, one per level
```

Build the text as `Title: ...; Brand: ...; Category: ...; Description: ...`, skipping missing
fields. When a whole catalog is tokenized, items that share all {{levels}} codes get one more code,
0, 1, 2, ..., so every item's ID is unique.

The tokenizer was fit on embeddings computed in half precision on a GPU. Encoding in full precision
on a CPU, as above, gives the same codes for almost every item; an item that sits almost exactly
between two codewords can land on a different one.

## How it works

1. Text: title, brand, category path and description in one string. Price is left out, so the
   same item at a different price gets the same codes.
2. Embedding: [`{{encoder_model}}`](https://huggingface.co/{{encoder_model}}) at revision
   `{{encoder_revision}}`, [CLS] vector, L2-normalised, at most {{encoder_max_length}} tokens. The
   encoder is used as is; it is not fine-tuned.
3. Projection: centred and projected onto {{projection}}.
4. Codes: residual k-means, {{levels}} levels of {{codebook_size}} codewords. Level 1 clusters the
   projected embeddings; each further level clusters what the levels before it left over.
5. Uniqueness: the extra code described above.

The approach follows TIGER ([arXiv:2305.05065](https://arxiv.org/abs/2305.05065)), with residual
k-means in place of RQ-VAE as in GRID ([arXiv:2507.22224](https://arxiv.org/abs/2507.22224)).

## Results

{{retrieval}}

**Collisions.** The share of items whose {{levels}} codes are shared with another item, before the
uniqueness code is added. Lower is better, but a low collision rate does not by itself mean good
retrieval, as the table above shows.

| Catalog | In training data | Items | Collision rate | Largest group | Codes used per level |
| --- | --- | --- | --- | --- | --- |
{{results}}

Numbers come from {{report_path}} in the Prism repository.

## Intended use and limits

- Intended for research and education on generative retrieval: tokenizing product or ad
  catalogs, and as a shared starting point to compare against per-catalog tokenizers.
- On the catalogs measured so far, a tokenizer fit on the catalog itself gives better retrieval
  than this one. Use this one when a single shared code space matters more than the last few
  points of recall, or when the catalog is too small to fit a tokenizer of its own.
- Collisions grow with catalog size: the first row of the collision table is the rate on the
  whole training content. On a catalog of millions of items the uniqueness code runs long, and
  more levels may be needed.
- Trained on English Amazon product text. Other languages and non-product ads are untested.
- Not tested in a production ad system.

## Training data

{{training_data}}

Item text from the Amazon Reviews 2023 release
([arXiv:2403.03952](https://arxiv.org/abs/2403.03952)), {{sampling}}. Only item text is
used: no reviews, ratings or user data.

## Licence and use

{{use_terms}}

Neither Amazon review release (2014 or 2023) states a licence for its data; the dataset pages ask
users to cite the papers. This tokenizer stores only codebooks and a projection fitted to
embeddings of item text. It contains no item text and no embeddings.

## Files

- `config.json`: encoder, projection and codebook settings, and the training sources
- `tokenizer.safetensors`: `mean`, `components` and `scale` of the projection, and the
  `codebooks` ({{levels}} x {{codebook_size}} x {{out_dim}})
- `projection.npz`, `codebooks.npy`: the same arrays in the format of version 0, kept so older
  code still loads

## Versions

{{versions}}

## Citation

```bibtex
@misc{bhuvaji2026prismtokenizer,
  title = {Prism Ads Semantic-ID Tokenizer},
  author = {Sartaj Bhuvaji},
  year = {2026},
  howpublished = {\url{https://huggingface.co/{{repo}}}},
}
```
