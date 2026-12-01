"""Run a Prism decoder checkpoint in NVIDIA's sid-gr-inference and compare its beams with ours.

    python tools/check_sid_gr.py --model decoder-beauty --sid-gr ~/recsys-examples

sid-gr-inference (recsys-examples/examples/sid-gr-inference, Apache-2.0) keeps the request
context's KV cache once and only the decoded tokens per beam. Its decode attention kernel,
gr-decode-attention, is a git submodule that is not public, so decode attention here is a plain
PyTorch version of the kernel's contract: each beam attends to the shared context plus its own
ancestors' decode tokens. That makes this a check of the runtime's correctness on our model, not
of its speed; no timings are reported.

Two comparisons, both against Hugging Face beam search on the same checkpoint in float32:

- items: Prism's ``generate`` (the benchmark's engine), against the runtime's beams mapped to items;
- paths: the same search on both sides (every beam runs to full length, ranked by summed
  log-probability), comparing raw token paths. In float32 these should be identical.

Needs a separate environment with sid-gr-inference installed (``pip install -e`` its directory)
and Prism installed without dependencies. Writes results/serving/sid_gr_check.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def decode_attention(inputs: Any) -> Any:  # noqa: ANN401 (sid-gr-inference types)
    """The gr-decode-attention contract in PyTorch: query beams [B, W, Hq, D] attend to the
    request's ContextKV and to the BeamKV slots of their ancestors at each decode step."""
    import torch

    q = inputs.q
    _, width, heads, dim = q.shape
    layer = inputs.layer_idx
    k_ctx, v_ctx = inputs.context_kv.key[layer], inputs.context_kv.value[layer]  # [B, S, Hkv, D]
    k_beam, v_beam = inputs.beam_kv.key[layer], inputs.beam_kv.value[layer]  # [B, T, W, Hkv, D]
    n = inputs.step + 1 if inputs.decode_nums is None else inputs.decode_nums
    # Ancestor slot of every query beam at each step, walking parents back from the last step.
    slots = torch.empty(n, width, dtype=torch.long, device=q.device)
    current = torch.arange(width, device=q.device)
    for step in range(n - 1, -1, -1):
        slots[step] = current
        parents = inputs.beam_path.entries[step].parent_beams
        current = torch.tensor(parents, device=q.device)[current]
    steps = torch.arange(n, device=q.device).view(n, 1).expand(n, width)
    k_hist = k_beam[:, steps, slots].transpose(1, 2)  # [B, W, n, Hkv, D]
    v_hist = v_beam[:, steps, slots].transpose(1, 2)
    group = heads // k_ctx.shape[-2]
    k_ctx, v_ctx = k_ctx.repeat_interleave(group, -2), v_ctx.repeat_interleave(group, -2)
    k_hist, v_hist = k_hist.repeat_interleave(group, -2), v_hist.repeat_interleave(group, -2)
    qf = q.float() * dim**-0.5
    scores = torch.cat(
        [
            torch.einsum("bwhd,bshd->bwhs", qf, k_ctx.float()),
            torch.einsum("bwhd,bwnhd->bwhn", qf, k_hist.float()),
        ],
        -1,
    )
    p = torch.softmax(scores, -1)
    s = k_ctx.shape[1]
    out = torch.einsum("bwhs,bshd->bwhd", p[..., :s], v_ctx.float())
    out = out + torch.einsum("bwhn,bwnhd->bwhd", p[..., s:], v_hist.float())
    return out.to(q.dtype)


def beam_paths(entries: Any) -> list[tuple[int, ...]]:  # noqa: ANN401
    """Token paths of the final beams, best first, from each step's tokens and parents."""
    last = entries[-1]
    paths = []
    for w in sorted(range(last.width), key=lambda w: -last.scores[w]):
        tokens, beam = [], w
        for k in range(len(entries) - 1, -1, -1):
            tokens.append(entries[k].token_ids[beam])
            beam = entries[k].parent_beams[beam] if k else beam
        paths.append(tuple(tokens[::-1]))
    return paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="decoder-beauty")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models/decoder")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/amazon2014")
    parser.add_argument("--sid-gr", type=Path, required=True, help="recsys-examples checkout")
    parser.add_argument("--users", type=int, default=500)
    parser.add_argument("--beams", type=int, nargs="+", default=[128, 1024])
    parser.add_argument("--dtypes", nargs="+", default=["float32", "bfloat16"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/serving/sid_gr_check.json")
    args = parser.parse_args()

    import torch
    from gr_inference import (  # type: ignore[import-not-found]
        PrefillAttention,
        Qwen3GRModel,
        TorchSDPAPrefillBackend,
    )
    from gr_inference.gr_kernels.attention import (  # type: ignore[import-not-found]
        GRDecodeAttention,
    )
    from gr_inference.gr_models import HFCheckpointLoader  # type: ignore[import-not-found]
    from gr_inference.gr_models.qwen3 import (  # type: ignore[import-not-found]
        Qwen3GRConfig,
        materialize_qwen3_checkpoint,
    )
    from gr_inference.gr_runtime import (  # type: ignore[import-not-found]
        GRDecodeEngine,
        GRGenerationState,
    )
    from transformers import AutoModelForCausalLM

    from prism.bench.metrics import recall_at_k, topk_overlap
    from prism.data import amazon
    from prism.decode.beam import Catalog, generate
    from prism.env import environment
    from prism.models.vocab import SIDVocab
    from prism.train.examples import encode, evaluation_examples

    checkpoint = args.models_dir / args.model
    cfg = yaml.safe_load((checkpoint / "prism_config.yaml").read_text())
    sids = np.load(checkpoint / "semantic_ids.npy")
    hf = AutoModelForCausalLM.from_pretrained(checkpoint).cuda().eval()
    users, levels = cfg["model"]["user_buckets"], sids.shape[1]
    codebook_size = (hf.config.vocab_size - 2 - users) // levels
    vocab = SIDVocab(levels=levels, codebook_size=codebook_size, user_buckets=users)
    catalog = Catalog(sids, vocab)
    test = evaluation_examples(amazon.load_sequences(args.data_dir / cfg["dataset"]), "test")
    order = np.random.default_rng(0).permutation(len(test))[: args.users]
    sources = [encode(test[i], sids, vocab)[0] for i in order]
    targets = [test[i].target for i in order]

    hf_config = HFCheckpointLoader(str(checkpoint)).manifest().config
    if "rope_theta" not in hf_config:
        raise SystemExit(
            f"{checkpoint}/config.json has no top-level rope_theta; sid-gr-inference would use "
            "1e6. Run prism.models.decoder.add_rope_theta on it first."
        )

    def items_of(paths: list[tuple[int, ...]]) -> tuple[list[int], int]:
        items: list[int] = []
        valid = 0
        for path in paths:
            item = catalog.lookup(list(path[:levels]))
            if item is not None:
                valid += 1
                if item not in items:
                    items.append(item)
        return items, valid

    sid_gr_commit = subprocess.run(
        ["git", "-C", str(args.sid_gr), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    report: dict[str, Any] = {
        "model": args.model,
        "users": len(sources),
        "sid_gr_inference_commit": sid_gr_commit,
        "decode_attention": "PyTorch implementation of the gr-decode-attention contract",
        "environment": environment(ROOT),
        "runs": [],
    }
    for beams in args.beams:
        # Hugging Face, float32: Prism's engine (items) and the full-length search (paths).
        hf_items, hf_valid, hf_paths = [], 0, []
        with torch.inference_mode():
            for src in sources:
                ids = torch.tensor([src], device="cuda")
                got, valid, _ = generate(
                    hf, ids, torch.ones_like(ids), catalog, beams, beams, half=False
                )
                hf_items += got
                hf_valid += valid
                out = hf.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    num_beams=beams,
                    num_return_sequences=beams,
                    max_new_tokens=levels + 1,
                    min_new_tokens=levels + 1,
                    length_penalty=0.0,
                    early_stopping=False,
                    do_sample=False,
                    eos_token_id=None,
                    pad_token_id=0,
                )
                hf_paths.append([tuple(r[len(src) :]) for r in out.tolist()])

        for dtype_name in args.dtypes:
            gr_config = Qwen3GRConfig.from_hf_config(
                hf_config,
                max_context_len=max(len(s) for s in sources),
                max_seq_len=max(len(s) for s in sources) + levels + 1,
                max_decode_steps=levels,
                max_beam_width=beams,
            )
            model = Qwen3GRModel(
                gr_config,
                prefill_attention=PrefillAttention(TorchSDPAPrefillBackend()),
                dtype=getattr(torch, dtype_name),
            ).cuda()
            model.load_logical_weights(materialize_qwen3_checkpoint(str(checkpoint)))
            model.eval()
            engine = GRDecodeEngine(
                attention=GRDecodeAttention(backend=decode_attention), fixed_beam_width=beams
            )
            gr_items, gr_valid, same_paths, same_top = [], 0, [], []
            with torch.no_grad():
                for i, src in enumerate(sources):
                    prefill = model.forward_prefill(
                        torch.tensor([src], device="cuda"), return_result=True
                    )
                    state = GRGenerationState.from_prefill(
                        request_id=f"u{i}",
                        prefill=prefill,
                        max_decode_steps=levels,
                        max_beam_width=beams,
                        fixed_beam_width=beams,
                        beam_score_mode="logprob",
                    )
                    # The first token comes from the prefill; ``levels`` decode steps add the rest.
                    model.generate_fixed_beam(state, engine, max_steps=levels)
                    paths = beam_paths(state.beam_path.entries)
                    items, valid = items_of(paths)
                    gr_items.append(items)
                    gr_valid += valid
                    same_paths.append(len(set(paths) & set(hf_paths[i])) / beams)
                    same_top.append(paths[0] == hf_paths[i][0])
            run = {
                "beams": beams,
                "sid_gr_dtype": dtype_name,
                "paths_shared": round(float(np.mean(same_paths)), 4),
                "paths_shared_min": round(float(np.min(same_paths)), 4),
                "top_path_equal": round(float(np.mean(same_top)), 4),
                "items_overlap@10": round(topk_overlap(gr_items, hf_items, 10), 4),
                "items_overlap@all": round(topk_overlap(gr_items, hf_items, beams), 4),
                "recall@10_sid_gr": round(recall_at_k(gr_items, targets, 10), 4),
                "recall@10_hf": round(recall_at_k(hf_items, targets, 10), 4),
                "recall@all_sid_gr": round(recall_at_k(gr_items, targets, beams), 4),
                "recall@all_hf": round(recall_at_k(hf_items, targets, beams), 4),
                "validity_sid_gr": round(gr_valid / (len(sources) * beams), 4),
                "validity_hf": round(hf_valid / (len(sources) * beams), 4),
            }
            print(json.dumps(run), flush=True)
            report["runs"].append(run)
            del model, engine
            torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
