---
{{license_line}}library_name: transformers
tags:
- generative-retrieval
- semantic-ids
- sequential-recommendation
- recommender-system
- tiger
- t5
model-index:
- name: {{repo_name}}
  results:
  - task:
      type: text2text-generation
      name: Sequential recommendation by generative retrieval
    dataset:
      name: Amazon 2014 {{Dataset}} (leave-one-out test split)
      type: amazon-2014-{{dataset}}
    metrics:
    - type: recall@5
      value: {{recall5}}
      name: Recall@5
    - type: recall@10
      value: {{recall10}}
      name: Recall@10
    - type: ndcg@5
      value: {{ndcg5}}
      name: NDCG@5
    - type: ndcg@10
      value: {{ndcg10}}
      name: NDCG@10
---

# {{repo_name}}

A TIGER-style generative retriever for the Amazon 2014 {{Dataset}} benchmark. Given a user's
recent purchases, it writes the semantic IDs of the items the user is likely to buy next, one
code at a time, with beam search. It is the Phase 2 baseline of Prism, a toolkit and benchmark
for serving semantic-ID retrieval, and the reference the serving techniques in later phases are
measured against.

{{use_terms}}

Version {{version}}.

## What it is

[TIGER](https://arxiv.org/abs/2305.05065) (Rajput et al., 2023) gives every item a short tuple of
discrete codes, its semantic ID, and trains a sequence-to-sequence transformer to generate the
next item's codes from the codes of the items before it. Retrieval is beam search: each finished
beam is one candidate item.

This checkpoint:

- **Model:** Hugging Face `T5ForConditionalGeneration`, trained from scratch in TIGER's shape:
  4 encoder and 4 decoder layers, d_model 128, 6 heads of 64, MLP 1024, ReLU, dropout 0.1.
  {{parameters}} parameters, float32, vocabulary of {{vocab_size}} tokens.
- **Semantic IDs:** residual k-means over item text embeddings, fit on this catalog alone, 3
  levels of 256 codes plus a fourth code that separates items with the same first three. Every
  item has 4 codes. `semantic_ids.npy` holds them, one row per item.
- **Vocabulary:** token 0 is padding (and the decoder start), 1 is end of sequence, tokens
  2-2001 are user buckets (the user ID hashed with BLAKE2b into 2,000 buckets), and from 2002 on
  one block of 256 tokens per code level, so the same code at different levels is a different
  token.
- **Input:** the user's bucket token, then the codes of up to 20 past items, oldest first, then
  the end token. The model generates 4 code tokens and the end token.

## Files

| File | Contents |
| --- | --- |
| `model.safetensors`, `config.json`, `generation_config.json` | the T5 checkpoint |
| `semantic_ids.npy` | int64 array of shape [{{items}}, 4]: each item's codes, row = item index |
| `item_asins.txt` | one Amazon ASIN per line; line i is item i |
| `prism_config.yaml` | the training configuration |

Item text, reviews and user IDs are not included.

## Use

Needs `torch`, `transformers`, `huggingface_hub` and `numpy`.

```python
import hashlib

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import T5ForConditionalGeneration

path = snapshot_download("{{repo}}")
model = T5ForConditionalGeneration.from_pretrained(path).eval()
sids = np.load(f"{path}/semantic_ids.npy")  # [items, 4]
asins = open(f"{path}/item_asins.txt").read().split()

USERS, LEVELS, SIZE = 2000, 4, 256
CODE = 2 + USERS  # first code token


def user_token(user_id: str) -> int:
    digest = hashlib.blake2b(user_id.encode(), digest_size=8).digest()
    return 2 + int.from_bytes(digest, "big") % USERS


def item_tokens(item: int) -> list[int]:
    return [CODE + level * SIZE + int(code) for level, code in enumerate(sids[item])]


history = [{{example_history}}]  # item indices, oldest first; the last 20 are used
ids = [user_token("some-user")] + [t for i in history[-20:] for t in item_tokens(i)] + [1]
with torch.no_grad():
    out = model.generate(
        torch.tensor([ids]),
        num_beams=20,
        num_return_sequences=10,
        max_new_tokens=LEVELS + 1,
        decoder_start_token_id=0,
        pad_token_id=0,
        eos_token_id=1,
        early_stopping=True,
    )
item_of = {tuple(row): i for i, row in enumerate(sids.tolist())}
for seq in out.tolist():  # best first
    codes = tuple(t - CODE - level * SIZE for level, t in enumerate(seq[1 : 1 + LEVELS]))
    item = item_of.get(codes)  # None if the codes are no item's
    print(asins[item] if item is not None else "(no item)")
```

Beam search is not constrained to real items, so a few beams can end on codes that no item has;
drop them, as above. The evaluation below counts them as misses.

## Results

**Recall.** Test split, leave-one-out (each user's last item), all {{users}} users, beam search
with 20 beams, top 10 returned, one seed. From `{{results_file}}`.

| | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
| --- | --- | --- | --- | --- |
| This checkpoint | {{recall5}} | {{recall10}} | {{ndcg5}} | {{ndcg10}} |
| TIGER paper (Table 1) | {{tiger_recall5}} | {{tiger_recall10}} | {{tiger_ndcg5}} | {{tiger_ndcg10}} |
| GenRec reproduction of TIGER (3 seeds) | {{genrec_recall5}} | {{genrec_recall10}} | not reported | {{genrec_ndcg10}} |

{{comparison}} Validity, the share of returned beams that are real items, is {{validity}}.
[GenRec](https://github.com/phonism/genrec) is an independent open reproduction; its numbers are
from its published results.

**Wider beams and serving speed.** The same checkpoint under Hugging Face `generate` in float16
on an NVIDIA H100 80GB, all test users for recall and 2,000 timed requests per batch size for
speed. From `{{bench_file}}`. Recall@all counts the target as found if it is anywhere in the
returned beams.

| Beams | Recall@10 | Recall@all | Validity | Batch-1 P50 latency | Best throughput |
| --- | --- | --- | --- | --- | --- |
{{bench_rows}}

Recall@10 does not change from 128 beams up: 128 beams already return the exact top 10. Wider
beams return more candidates, so Recall@all rises, and throughput falls about tenfold from 128
to 1024 beams.

## Training

{{train_examples}} training examples from the train split (every prefix of each user's history
except the last two items), AdamW at learning rate 1e-3 with weight decay 0.01, 1,000 warm-up
steps, batch size 256, float16 mixed precision, up to {{max_steps}} steps on one NVIDIA A100 40GB
({{train_hours}} hours). Recall@10 on 2,000 validation users every 5,000 steps picks the
checkpoint: this is step {{best_step}}.{{best_note}}

## Intended use and limits

- A research baseline for generative retrieval and its serving cost, on a public benchmark. It
  is not an ad or product recommender for production use: it knows only this catalog's items
  and the users' purchase order, and it is trained on review data, not on logs.
- It recommends only items in `item_asins.txt`. New items need new semantic IDs and retraining.
- Users are hashed into 2,000 buckets, so the user token carries little information; most of the
  signal is the item history.
- The numbers are one seed. Recall is below the TIGER paper's; see the table.

## Training data

The Amazon 2014 review dataset ({{Dataset}} category, 5-core), with the split TIGER uses
([McAuley et al., 2015](https://arxiv.org/abs/1506.04757); [He and McAuley, 2016](https://arxiv.org/abs/1602.01585)). The data states no licence. Semantic IDs come from
the item titles, descriptions, brands, categories and prices; the model itself saw only code
sequences.

## Citation

```bibtex
@misc{rajput2023tiger,
  title = {Recommender Systems with Generative Retrieval},
  author = {Shashank Rajput and Nikhil Mehta and Anima Singh and Raghunandan H. Keshavan and Trung Vu and Lukasz Heldt and Lichan Hong and Yi Tay and Vinh Q. Tran and Jonah Samost and Maciej Kula and Ed H. Chi and Maheswaran Sathiamoorthy},
  year = {2023},
  eprint = {2305.05065},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR}
}

@misc{mcauley2015image,
  title = {Image-based Recommendations on Styles and Substitutes},
  author = {Julian McAuley and Christopher Targett and Qinfeng Shi and Anton van den Hengel},
  year = {2015},
  eprint = {1506.04757},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV}
}

@misc{he2016ups,
  title = {Ups and Downs: Modeling the Visual Evolution of Fashion Trends with One-Class Collaborative Filtering},
  author = {Ruining He and Julian McAuley},
  year = {2016},
  eprint = {1602.01585},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI}
}
```

Semantic-ID tokenizer for other catalogs:
[sartajbhuvaji/prism-ads-semantic-id-tokenizer](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-tokenizer).
