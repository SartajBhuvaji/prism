# GRID (snap-research/GRID)

- Link: https://github.com/snap-research/GRID
- Checked on: 2026-11-27
- Last push: 2025-10-15. No tagged releases.
- Licence: Snap Inc. sample code licence, **non-commercial research use only**. "No commercial
  license, whether implied or otherwise, is granted." Redistribution must keep the licence text.

## What it provides

- Item embeddings from any Hugging Face model (the example uses flan-t5-xl, dimension 2048).
- Semantic IDs from residual k-means, residual vector quantization or RQ-VAE. The example uses
  3 codebooks of 256 and appends a fourth digit to de-duplicate collisions.
- A TIGER generator, trained and run through Hydra configs and Lightning.
- Preprocessed Amazon Beauty, Sports and Toys data from the P5 paper, through a Google Drive
  link.

Pinned stack: torch 2.6.0 (cu124), lightning 2.5.0, hydra-core 1.3.2, transformers 4.47.0,
torchrec 1.2.0.

## What it means for Prism

The plan named GRID as the starting point for the tokenizers and the TIGER baseline. Its licence
does not allow commercial use, and Prism is MIT-licensed and meant to be fine-tuned by companies.
Copying or vendoring GRID code would carry the non-commercial terms into Prism.

Residual k-means, RQ-VAE and TIGER are published methods and small enough to implement from the
papers. GRID stays useful as a reference: its configs give the settings to match, and its
reported numbers are a reproduction target.

## Open questions

- Whether to use GRID as a reference only (implement our own) or accept a non-commercial
  dependency for the baselines.
