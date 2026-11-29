- **v0.2**: refit on every titled item of the 26 Amazon 2023 product categories (27,436,639
  items), including the categories the 2014 benchmarks come from. Same settings and file format
  as v0.1. Test Recall@10 is 20-24% higher than v0.1 on Beauty, Sports and Toys.
- **v0.1**: same tokenizer as v0 (identical codebooks and projection). Adds `tokenizer.safetensors`,
  a quick start that needs only standard libraries, and retrieval results.
- **v0**: first release, 4 levels of 256 codewords fit on 1,662,865 items of Amazon 2023 content.
