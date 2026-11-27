# OpenOneRec (Kuaishou-OneRec/OpenOneRec)

- Link: https://github.com/Kuaishou-OneRec/OpenOneRec
- Paper: arXiv 2512.24762 (`zhou2025openonerec`)
- Checked on: 2026-11-27
- Last push: 2026-05-18.
- Licence: the README says the code is Apache-2.0, but the repository has no LICENSE file. The
  README says model weights "are subject to their specific license agreements". The Hugging Face
  cards for OneRec-1.7B and OneRec-8B declare apache-2.0 and are not gated.

## What it provides

- Models: OneRec-1.7B and OneRec-8B on Qwen3 backbones, plus Pro versions trained on a larger
  Kuaishou corpus. Items are written as "itemic tokens" (three levels, for example
  `<s_a_340><s_b_6566><s_c_5603>`).
- RecIF-Bench: 8 tasks over short video, ads and product domains.
- Training code folders: `pretrain`, `verl_distillation`, `verl_rl`, `tokenizer`, `data`,
  `benchmarks`. The README's quick start still says "Code release and detailed usage instructions
  are coming soon", and its roadmap lists one-click reproduction as unfinished.

## What it means for Prism

- The 1.7B checkpoint is usable as the large-model case in Phase 5, under Apache-2.0 as declared
  on Hugging Face.
- RecIF-Bench's ads domain is a candidate for the Phase 6 notebook. See
  `../datasets/recif-bench.md`.
- Training code exists but is not documented as reproducible yet.

## Open questions

- Recheck the weights' licence on each model card before any Prism release that builds on them.
