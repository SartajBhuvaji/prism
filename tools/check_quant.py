"""Check that torchao's FP8 and INT4 kernels run here and agree with Prism's simulation.

    python tools/check_quant.py --checkpoint models/decoder/ft-100m-beauty-pre-lr1e-4-d20

For each weight format the GPU supports, quantizes the checkpoint with torchao
(``prism.quant.kernels``) and with the simulation (``prism.quant.simulate``, on a bfloat16
copy), runs both on the same random histories, and compares the next-code log-probabilities: the
two should differ by the kernels' accumulation order only, so their top choices should almost
always match. Then runs one graphed search with the real kernels, so a kernel that cannot be
captured in a CUDA graph fails here. Fails with the real error; takes a minute. Needs no data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from prism.quant.kernels import MIN_CAPABILITY


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", default=list(MIN_CAPABILITY))
    parser.add_argument("--users", type=int, default=64)
    parser.add_argument("--min-top1", type=float, default=0.95)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM

    from prism.decode.shared import GraphedSearch
    from prism.quant import kernels
    from prism.quant.simulate import simulate

    if not torch.cuda.is_available():
        print("no CUDA GPU visible to torch", file=sys.stderr)
        return 1
    capability = torch.cuda.get_device_capability()
    print(f"{torch.cuda.get_device_name()} (compute capability {capability})")
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint).cuda().eval()
    torch.manual_seed(0)
    vocab = model.config.vocab_size
    ids = torch.randint(2, vocab, (args.users, 32), device="cuda")
    ids[:, -1] = 1  # every prompt ends with the end token, as a history does
    failed = False
    for fmt in args.formats:
        if capability < MIN_CAPABILITY[fmt]:
            print(f"{fmt}: skipped, needs compute capability {MIN_CAPABILITY[fmt]}")
            continue
        real = kernels.quantize(model, fmt)
        simulated = simulate(kernels.bf16_copy(model), fmt)
        with torch.inference_mode():
            a = torch.log_softmax(real(ids).logits[:, -1].float(), -1)
            b = torch.log_softmax(simulated(ids).logits[:, -1].float(), -1)
        top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        diff = (a - b).abs().max().item()
        print(
            f"{fmt}: top choice agrees on {top1:.1%} of histories, largest log-prob gap {diff:.3f}"
        )
        if top1 < args.min_top1 or not torch.isfinite(a).all():
            print(f"{fmt}: the kernels disagree with the simulation", file=sys.stderr)
            failed = True
            continue
        search = GraphedSearch(real, levels=5, half=False)
        codes, scores = search(ids[:4], torch.ones_like(ids[:4]), 128)
        torch.cuda.synchronize()
        if not torch.isfinite(scores[:, 0]).all():
            print(f"{fmt}: the graphed search returned no finite score", file=sys.stderr)
            failed = True
            continue
        print(f"{fmt}: graphed search at 128 beams ran, codes {tuple(codes.shape)}")
        del real, simulated, search
        torch.cuda.empty_cache()
    if failed:
        return 1
    print("quantization check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
