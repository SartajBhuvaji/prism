# Data licences

Every dataset or content source Prism downloads, with its licence and what it allows. Raw files
go in `data/raw/`, which is gitignored. Check this table before training anything that will be
released, and before every Hugging Face upload.

| Source | Used for | Licence | Allows releasing derived checkpoints | Notes |
| --- | --- | --- | --- | --- |
| Amazon 2014 reviews and metadata (Beauty, Sports and Outdoors, Toys and Games) | Phase 1 tokenizer, Phase 2 baselines | none stated; cite the data papers | unclear | [notes](../docs/research/datasets/amazon-2014.md) |
| Amazon Reviews 2023 item metadata | universal tokenizer (v0 to v0.2) | none stated | unclear | [notes](../docs/research/datasets/amazon-reviews-2023.md) |
| RecIF-Bench | candidate Phase 6 notebook data | in gated LICENSE file, not read | unknown | [notes](../docs/research/datasets/recif-bench.md) |

## Releases built from this data

| Release | Trained on | Licence | Terms stated on the card |
| --- | --- | --- | --- |
| [sartajbhuvaji/prism-ads-semantic-id-tokenizer](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-tokenizer) v0 (private, 2026-11-28) | Amazon Reviews 2023, eight categories, 1,662,865 items | none | Published for educational use only, because the Amazon data states no licence. Contains codebooks and a projection, no item text or embeddings. |
| [sartajbhuvaji/prism-ads-semantic-id-tokenizer](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-tokenizer) v0.1 (public, 2026-11-28) | same tokenizer as v0 | none | Same terms as v0. Adds `tokenizer.safetensors` and retrieval results to the card. |
| [sartajbhuvaji/prism-ads-semantic-id-tokenizer](https://huggingface.co/sartajbhuvaji/prism-ads-semantic-id-tokenizer) v0.2 (public, 2026-11-29) | Amazon Reviews 2023, every titled item of the 26 product categories, 27,436,639 items | none | Same terms as v0. Includes the categories the 2014 benchmarks come from. |
| [sartajbhuvaji/prism-tiger-beauty](https://huggingface.co/sartajbhuvaji/prism-tiger-beauty) v0 (private, 2026-12-01) | Amazon 2014 Beauty 5-core, train split; semantic IDs from item text | none | Published for educational use only, because the Amazon data states no licence. Contains the checkpoint, each item's semantic IDs and its ASIN; no item text, reviews or user IDs. |
| [sartajbhuvaji/prism-tiger-sports](https://huggingface.co/sartajbhuvaji/prism-tiger-sports) v0 (private, 2026-12-01) | Amazon 2014 Sports 5-core, train split; semantic IDs from item text | none | Published for educational use only, because the Amazon data states no licence. Contains the checkpoint, each item's semantic IDs and its ASIN; no item text, reviews or user IDs. |
| [sartajbhuvaji/prism-tiger-toys](https://huggingface.co/sartajbhuvaji/prism-tiger-toys) v0 (private, 2026-12-01) | Amazon 2014 Toys 5-core, train split; semantic IDs from item text | none | Published for educational use only, because the Amazon data states no licence. Contains the checkpoint, each item's semantic IDs and its ASIN; no item text, reviews or user IDs. |
