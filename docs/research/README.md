# Research

Reference material for Prism: papers, engineering blog posts, library docs and datasets.

- `papers/`: one notes file per paper, named by its BibTeX key (`xue2026gr4ad.md`). Start from
  [papers/TEMPLATE.md](papers/TEMPLATE.md). PDFs go in `papers/pdf/`, which is gitignored,
  because most papers do not allow redistribution.
- `blogs/`: notes on engineering blog posts, same template.
- `docs/`: notes on library docs (GRID, vLLM, SGLang, modelopt): versions checked, the APIs we
  rely on, and anything that differs from what the plan assumed.
- `datasets/`: one file per dataset, from [datasets/TEMPLATE.md](datasets/TEMPLATE.md).

A source is cited in the paper only once it has a notes file here, a row below, and an entry in
`../latex/references.bib`. Add the row in the same commit as the notes or the citation.

## Reading list

Status is `to read`, `read` (notes written) or `cited` (used in the paper).

| Title | Link | Type | Why it matters to Prism | BibTeX key | Status |
| --- | --- | --- | --- | --- | --- |
| Generative Recommendation for Large-Scale Advertising (GR4AD) | [arXiv 2602.22732](https://arxiv.org/abs/2602.22732) | paper | Deployed generative ads retrieval: beam width against revenue, beam-shared KV, LazyAR, FP8 | `xue2026gr4ad` | cited |
| Recommender Systems with Generative Retrieval (TIGER) | [arXiv 2305.05065](https://arxiv.org/abs/2305.05065) | paper | The semantic-ID generative retrieval setup and the Amazon splits the baselines use | `rajput2023tiger` | cited |
| Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU) | [arXiv 2402.17152](https://arxiv.org/abs/2402.17152) | paper | Generative recommender architecture behind MLPerf DLRMv3 and NVIDIA's recsys stack | `zhai2024hstu` | cited |
| Generative Recommendation with Semantic IDs: A Practitioner's Handbook (GRID) | [arXiv 2507.22224](https://arxiv.org/abs/2507.22224) | paper | Snap's open library; the starting point for our tokenizers and TIGER baselines | `ju2025grid` | cited |
| OpenOneRec Technical Report | [arXiv 2512.24762](https://arxiv.org/abs/2512.24762) | paper | Open checkpoints for the large-model case, and RecIF-Bench with an ads domain | `zhou2025openonerec` | to read |
| NEZHA: A Zero-sacrifice and Hyperspeed Decoding Architecture for Generative Recommendations | [arXiv 2511.18793](https://arxiv.org/abs/2511.18793) | paper | Speculative decoding in production ads search, verified against a hash set of valid items | `wang2025nezha` | cited |
| GRACE: Generative Recommender Acceleration Engine for Real-Time Ads Retrieval | [arXiv 2608.00938](https://arxiv.org/abs/2608.00938) | paper | Custom kernels and paged KV for many-beam, short-sequence decoding | `fang2026grace` | cited |
| Generative End-to-end Ad Retrieval at Douyin (GEAR) | [arXiv 2609.39327](https://arxiv.org/abs/2609.39327) | paper | Semantic-ID codebook collisions in ads retrieval | `zeng2026gear` | cited |
| Meta's Generative Ads Model (GEM): The Central Brain Accelerating Ads Recommendation AI Innovation | [Engineering at Meta](https://engineering.fb.com/2025/11/10/ml-applications/metas-generative-ads-model-gem-the-central-brain-accelerating-ads-recommendation-ai-innovation/) | blog | How Meta trains and serves its ads foundation model | `meta2025gem` | cited |
| Meta's Generative Ads Model (GEM): Scaling the Central Model and Compute Engine for Frontier Ads AI | [Engineering at Meta](https://engineering.fb.com/2026/10/13/ml-applications/generative-ads-model-gem-scaling-frontier-ads-ai/) | blog | Scaling with model size and sequence length; speculative precomputation for serving | `meta2026gemscaling` | to read |
| Meta Andromeda: Powering the Next Generation of Ads Retrieval Through Model-System Co-Design | [Engineering at Meta](https://engineering.fb.com/2026/10/28/ml-applications/meta-andromeda-next-gen-ads-retrieval-gpu-co-design/) | blog | GPU co-designed ads retrieval, including INT8 | `meta2026andromeda` | cited |
| How Generative Recommenders Are Redefining RecSys at Scale | [NVIDIA Technical Blog](https://developer.nvidia.com/blog/how-generative-recommenders-are-redefining-recsys-at-scale/) | blog | NVIDIA's semantic-ID inference path, a baseline engine, compared with SGLang beam search | `nvidia2026genrec` | to read |
| Deploying an HSTU Generative Recommender with NVIDIA Dynamo-Triton | [NVIDIA Technical Blog](https://developer.nvidia.com/blog/deploying-an-hstu-generative-recommender-with-nvidia-dynamo-triton/) | blog | NVIDIA's reference deployment and its precision settings | `nvidia2026hstutriton` | to read |
| MLPerf Inference reference implementation for DLRMv3 | [mlcommons/inference](https://github.com/mlcommons/inference/tree/master/recommendation/dlrm_v3) | docs | The industry benchmark for generative ranking; its latency target and measurement rules | `mlcommons2026dlrmv3` | to read |
| GPR: Towards a Generative Pre-trained One-Model Paradigm for Large-Scale Advertising Recommendation | [arXiv 2511.10138](https://arxiv.org/abs/2511.10138) | paper | Deployed one-model generative ads system at Tencent; describes the ads cascade | `zhang2025gpr` | cited |
| RankMixer: Scaling Up Ranking Models in Industrial Recommenders | [arXiv 2507.15551](https://arxiv.org/abs/2507.15551) | paper | Ranking stage at ByteDance; serving cost and MFU as the limit | `zhu2025rankmixer` | cited |
| Deep Learning Recommendation Model for Personalization and Recommendation Systems (DLRM) | [arXiv 1906.00091](https://arxiv.org/abs/1906.00091) | paper | Reference ranking model | `naumov2019dlrm` | cited |
| Deep Neural Networks for YouTube Recommendations | [DOI](https://doi.org/10.1145/2959100.2959190) | paper | Classic two-stage candidate generation and ranking | `covington2016youtube` | cited |
| Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations | [DOI](https://doi.org/10.1145/3298689.3346996) | paper | Two-tower retrieval model | `yi2019sampling` | cited |
| Internet Advertising and the Generalized Second Price Auction | [NBER w11765](https://www.nber.org/papers/w11765) | paper | How ad auctions use predicted click rates to set order and price | `edelman2005gsp` | cited |
| Position Auctions | [DOI](https://doi.org/10.1016/j.ijindorg.2006.10.002) | paper | Ad auctions ranked by quality times bid | `varian2007position` | cited |
| Image-based Recommendations on Styles and Substitutes | [arXiv 1506.04757](https://arxiv.org/abs/1506.04757) | paper | Source of the Amazon review data | `mcauley2015image` | cited |
| Ups and Downs: Modeling the Visual Evolution of Fashion Trends with One-Class Collaborative Filtering | [arXiv 1602.01585](https://arxiv.org/abs/1602.01585) | paper | Second data paper the SNAP page asks to cite | `he2016ups` | cited |
| Qwen3 Technical Report | [arXiv 2505.09388](https://arxiv.org/abs/2505.09388) | paper | The architecture of the Phase 3 decoder-only generator | `yang2025qwen3` | cited |
| Bridging Language and Items for Retrieval and Recommendation (BLaIR) | [arXiv 2403.03952](https://arxiv.org/abs/2403.03952) | paper | Source of the Amazon Reviews 2023 data used as tokenizer content | `hou2024blair` | cited |
| GRID: snap-research/GRID repository | [GitHub](https://github.com/snap-research/GRID) | docs | Reference settings and numbers for the tokenizers and TIGER; non-commercial licence | `ju2025grid` | read |
| NVIDIA recsys-examples (`sid-gr-inference`) | [GitHub](https://github.com/NVIDIA/recsys-examples) | docs | Semantic-ID serving baseline; notes on what vLLM and SGLang support | `nvidia2026genrec` | read |
| OpenOneRec repository and checkpoints | [GitHub](https://github.com/Kuaishou-OneRec/OpenOneRec) | docs | Large-model case and RecIF-Bench; licence and code status | `zhou2025openonerec` | read |
| Amazon product reviews 2014 | [SNAP](https://snap.stanford.edu/data/amazon/productGraph/) | dataset | Beauty, Sports and Toys, the standard evaluation sets | | read |
| Amazon Reviews 2023 | [Hugging Face](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) | dataset | Candidate extra tokenizer content | | read |
| RecIF-Bench | [Hugging Face](https://huggingface.co/datasets/OpenOneRec/OpenOneRec-RecIF) | dataset | Candidate ads data for the Phase 6 notebook; gated | | to read |
| RQ-VAE Recommender | [GitHub](https://github.com/EdoardoBotta/RQ-VAE-Recommender) | docs | MIT RQ-VAE and TIGER with Amazon preprocessing; replacement for GRID's path | | read |
| MiniOneRec | [GitHub](https://github.com/AkaliKong/MiniOneRec) | docs | Apache-2.0 RQ-Kmeans variants, decoder-only SID model, constrained decoding | | read |
| GenRec | [GitHub](https://github.com/phonism/genrec) | docs | MIT benchmark tables with seeds for TIGER and others on Beauty, Sports, Toys | | read |
| FORGE: Forming Semantic Identifiers for Generative Retrieval in Industrial Datasets | [GitHub](https://github.com/selous123/al_sid) | paper | Large-scale Taobao SID data (embeddings only); possible later scale test | | to read |
