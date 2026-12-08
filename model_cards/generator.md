---
{{license_line}}library_name: transformers
datasets:
- McAuley-Lab/Amazon-Reviews-2023
tags:
- prism
- ads
- advertising
- ad-retrieval
- generative-retrieval
- semantic-id
- semantic-ids
- recommendation
- sequential-recommendation
- recommender-system
- tiger
- qwen3
model-index:
- name: {{repo_name}}
  results:
  - task:
      type: sequential-recommendation
      name: Next-item retrieval by generative retrieval
    dataset:
      name: Amazon Reviews 2023, 5-core leave-last-out, {{categories}} categories (mean over categories)
      type: McAuley-Lab/Amazon-Reviews-2023
    metrics:
    - type: recall@10
      value: {{mean_recall10}}
      name: Recall@10
    - type: ndcg@10
      value: {{mean_ndcg10}}
      name: NDCG@10
---

# {{repo_name}}

A pretrained generative retriever for product recommendation. Given what a user bought, in
order, it writes the semantic IDs of the items they are likely to buy next, one code at a time,
with beam search. It was pretrained on {{ratings}} million purchases across {{categories}}
Amazon product categories and searches a catalog of {{items}} million items. It is meant as a starting
point: fine-tune it on your own interaction logs, with your own catalog's semantic IDs from the
[Prism tokenizer](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-tokenizer), and it
reaches a better model than the same network trained from scratch.

It is part of Prism, a toolkit and benchmark for serving semantic-ID retrieval in ads and
recommendation.

{{use_terms}}

Version {{version}}.

## What it is

[TIGER](https://arxiv.org/abs/2305.05065) (Rajput et al., 2023) gives every item a short tuple of
discrete codes, its semantic ID, and trains a transformer to generate the next item's codes from
the codes of the items before it. Retrieval is beam search: each finished beam is one candidate
item. This model applies that to many catalogs at once, as a language model is pretrained on
broad text before it is fine-tuned on a task.

- **Model:** a decoder-only transformer in the Qwen3 architecture
  ([Yang et al., 2025](https://arxiv.org/abs/2505.09388);
  [code](https://github.com/QwenLM/Qwen3)), loaded with Hugging Face
  `AutoModelForCausalLM` and trained from random weights: 16 layers of width 768, 12 query heads
  and 4 key-value heads of width 64, feed-forward width 2,048. {{parameters}} parameters, stored in
  float32, vocabulary of {{vocab_size}} tokens. Nothing of the Qwen3 language models is used.
- **Semantic IDs:** each item's 4 codes from the Prism tokenizer v0.2 (residual k-means over item
  text embeddings, 4 levels of 256 codes), plus a fifth code that separates items sharing all
  four, numbered in catalog order. {{collision}}% of items share their four codes with another
  item; the largest such group holds {{largest_group}}, so the fifth code runs to
  {{largest_group_minus_one}}.
- **Vocabulary:** token 0 is padding, 1 is the end token, tokens 2-2001 are user buckets (the user
  ID hashed with BLAKE2b into 2,000 buckets), and from 2002 on one block of 512 tokens per code
  level, so the same code at different levels is a different token.
- **Input:** the user's bucket token, the codes of up to 20 past items, oldest first, then the end
  token. The model generates 5 code tokens and the end token.

## Files

| File | Contents |
| --- | --- |
| `model.safetensors`, `config.json`, `generation_config.json` | the checkpoint |
| `semantic_ids.npy` | int16 array of shape [{{items_exact}}, 5]: each item's codes, row = item index |
| `item_asins.txt.gz` | one Amazon parent ASIN per line, gzip; line i is item i |
| `item_categories.npy`, `categories.txt` | each item's category, as an index into `categories.txt` |
| `prism_config.yaml` | the training configuration |

Item text, reviews and user IDs are not included.

## Use

Needs `torch`, `transformers`, `huggingface_hub` and `numpy`:

```bash
pip install torch transformers huggingface_hub numpy
```

This recommends the next items for a short purchase history given as ASINs.

```python
import gzip
import hashlib

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

path = snapshot_download("{{repo}}")
model = AutoModelForCausalLM.from_pretrained(path).eval()
sids = np.load(f"{path}/semantic_ids.npy").astype(np.int64)  # [items, 5]
asins = gzip.open(f"{path}/item_asins.txt.gz", "rt").read().split()

USERS, LEVELS, SIZE = 2000, 5, 512
CODE = 2 + USERS  # first code token


def user_token(user_id: str) -> int:
    digest = hashlib.blake2b(user_id.encode(), digest_size=8).digest()
    return 2 + int.from_bytes(digest, "big") % USERS


def item_tokens(item: int) -> list[int]:
    return [CODE + level * SIZE + int(code) for level, code in enumerate(sids[item])]


def key(codes: np.ndarray) -> np.ndarray:  # one integer per item, to look items up by codes
    return codes @ (SIZE ** np.arange(LEVELS - 1, -1, -1))


keys = key(sids)
order = np.argsort(keys)

history = [{{example_history}}]  # oldest first; the last 20 are used
items = [asins.index(a) for a in history]
ids = [user_token("some-user")] + [t for i in items[-20:] for t in item_tokens(i)] + [1]
with torch.no_grad():
    out = model.generate(
        torch.tensor([ids]),
        attention_mask=torch.ones(1, len(ids), dtype=torch.long),
        num_beams=20,
        num_return_sequences=10,
        max_new_tokens=LEVELS + 1,
        do_sample=False,
        pad_token_id=0,
        eos_token_id=1,
    )
for seq in out[:, len(ids) :].tolist():  # best first
    codes = np.array([t - CODE - level * SIZE for level, t in enumerate(seq[:LEVELS])])
    j = np.searchsorted(keys[order], key(codes))
    found = j < len(order) and keys[order[j]] == key(codes)
    print(asins[order[j]] if found else "(no item)")
```

Beam search here is not constrained to real items, so a beam can end on codes no item has; drop
those, as above. In testing, {{validity_pct}}% of beams were items.

**Only one category.** To keep to one category, as an ad slot often does, search wider and keep
the items in it. This continues the example above. It works for categories the history already
points to: beams rarely leave them, and for this all-Video-Games history, 100 beams held no
Electronics items.

```python
categories = open(f"{path}/categories.txt").read().split()
item_category = np.load(f"{path}/item_categories.npy")
wanted = categories.index("Video_Games")

with torch.no_grad():
    out = model.generate(
        torch.tensor([ids]),
        attention_mask=torch.ones(1, len(ids), dtype=torch.long),
        num_beams=100,
        num_return_sequences=100,
        max_new_tokens=LEVELS + 1,
        do_sample=False,
        pad_token_id=0,
        eos_token_id=1,
    )
picked = []
for seq in out[:, len(ids) :].tolist():  # best first
    codes = np.array([t - CODE - level * SIZE for level, t in enumerate(seq[:LEVELS])])
    j = np.searchsorted(keys[order], key(codes))
    if j < len(order) and keys[order[j]] == key(codes) and item_category[order[j]] == wanted:
        picked.append(asins[order[j]])
print(picked[:10])
```

**Fine-tuning on your catalog.** Give your items their four codes with the Prism tokenizer, add
the fifth code that numbers items sharing all four, then fine-tune on your users' sequences in
the same format. The recipe that worked best in our sweep:
learning rate 1e-4 with dropout 0.2, batch size 256, 1,000 warm-up steps, then inverse square
root decay, AdamW with weight decay 0.01, Recall@10 on held-out users every 1,000 steps, keeping
the best checkpoint and stopping 8 checks after it. The model stores codes up to 512 per level,
so a catalog whose items share all four tokenizer codes in groups of up to 512 fits without
resizing the vocabulary. The Prism toolkit's `prism finetune` command does all of this from a
log file; the toolkit is not public yet.

## Results

**In domain.** Test split, leave-last-out (each user's last purchase in a category), {{users_per_category}} users
per category (all {{all_beauty_users}} in All Beauty), beam search with 20 beams over the whole
{{items}}-million-item catalog, top 10 returned. The baseline recommends the category's most
popular training items, so unlike the model it knows the user's category. From
`{{results_file}}`.

| Category | Recall@10 | NDCG@10 | Most popular, Recall@10 |
| --- | --- | --- | --- |
{{category_rows}}
| **Mean** | **{{mean_recall10}}** | **{{mean_ndcg10}}** | **{{popular_recall10}}** |

The model is above the baseline in {{wins}} of {{categories}} categories, at {{ratio}} times its
mean Recall@10. The exception is All Beauty, the smallest category, where it gets none of
{{all_beauty_users}} test users right and the baseline gets {{all_beauty_pop_hits}} right.

**As a starting point.** Fine-tuning gains were measured with a sibling of this model, the same
network and recipe pretrained without the four categories the benchmarks come from, because this
model has seen those categories and would leak into the test. On the Amazon 2014 benchmarks
TIGER uses, test Recall@10 on every user, mean and standard deviation over three seeds, each
start with the recipe chosen on validation. From `{{recipe_file}}`.

| Benchmark | Fine-tuned from pretrained | Same model from scratch | Gain | TIGER paper | GenRec's TIGER |
| --- | --- | --- | --- | --- | --- |
{{finetune_rows}}

[GenRec](https://github.com/phonism/genrec) is an independent open reproduction of TIGER; its
column is the mean of its three seeds, from its published results.

## Training

{{examples}} million training examples (every item of each user-category sequence after the
first, with up to 20 items of history) from {{sequences}} million sequences in the 5-core
leave-last-out split of {{categories}} categories. Batch size 1,024, AdamW at learning rate 3e-4
with weight decay 0.01, 4,000 warm-up steps then inverse square root decay, no dropout, bfloat16
mixed precision, on one NVIDIA B300. Recall@10 on 5,000 validation sequences every 5,000 steps
picks the checkpoint; training stops after 8 checks without improvement. It stopped at step
{{steps}} of a {{budget}}-step budget ({{epochs}} epochs, {{hours}} hours), and this is step
{{best_step}}.

## Intended use and limits

- A research starting point for generative retrieval and its serving cost. It is not a
  production ad or product recommender: it learnt from review data, not from logs of what users
  saw and clicked, and it knows only purchase order.
- It recommends only items in `item_asins.txt.gz`. Another catalog needs its own semantic IDs and
  fine-tuning.
- Users are hashed into 2,000 buckets, so the user token carries little information; most of the
  signal is the item history.
- The pretraining result is one run, tested in domain only. Zero-shot use on a catalog it was not
  trained on does not work: with the sibling model, recall on unseen benchmarks, decoding constrained to
  their catalogs, stayed at {{zs_min}}-{{zs_max}}% of popularity.

## Training data

The Amazon Reviews 2023 release ([Hou et al., 2024](https://arxiv.org/abs/2403.03952);
[on the Hub](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023);
[scripts](https://github.com/hyp1231/AmazonReviews2023)), the 5-core leave-last-out benchmark files of every category that has them: {{category_list}}. It
holds {{ratings}} million ratings over {{items}} million items. The data states no licence. The
semantic IDs come from the items' text; the model itself saw only code sequences.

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

@misc{hou2024bridging,
  title = {Bridging Language and Items for Retrieval and Recommendation},
  author = {Yupeng Hou and Jiacheng Li and Zhankui He and An Yan and Xiusi Chen and Julian McAuley},
  year = {2024},
  eprint = {2403.03952},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR}
}

@misc{yang2025qwen3,
  title = {Qwen3 Technical Report},
  author = {An Yang and others},
  year = {2025},
  eprint = {2505.09388},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}
```

Semantic-ID tokenizer:
[sartajbhuvaji/prism-ads-semantic-id-tokenizer](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-tokenizer).
