---
title: What Will They Buy Next?
emoji: 🔎
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Pick purchases, see what an AI model suggests next
models:
- sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m
- sartajbhuvaji/prism-ads-semantic-id-tokenizer
datasets:
- McAuley-Lab/Amazon-Reviews-2023
tags:
- prism
- ads
- advertising
- ad-retrieval
- generative-retrieval
- semantic-id
- recommendation
- sequential-recommendation
---

# What will they buy next?

Pick a few products someone bought on Amazon, and a small AI model suggests what they are likely
to buy next, out of 3.9 million products. Under the suggestions, the page explains step by step
how the model got there: the product codes it reads, how it writes the next code one number at a
time with beam search, and how that code narrows millions of products down to one.

The model is
[prism-ads-semantic-id-generative-retrieval-100m](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m)
(104M parameters, trained on 125 million purchases in 21 categories). Its product codes, called
semantic IDs, come from the
[Prism tokenizer](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-tokenizer). The app
runs on CPU.

Product titles and rating counts are from the
[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) metadata
(`item_titles.txt.gz`, `item_ratings.npy`, in the catalog's order). Search results are ranked by
rating count.

No licence. Published for educational use only, because the Amazon review data the model and the
titles come from states no licence.
