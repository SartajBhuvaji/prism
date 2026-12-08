"""Check that this machine can train the 100M generator fast, before any long job starts.

    python tools/check_gpu.py [--config configs/pretrain/decoder-100m-release.yaml]

Builds the config's model on the GPU and runs a few training steps on random tokens exactly as
the training loop does: the compiled loss (torch.compile, dynamic=False), bfloat16 autocast and
fused AdamW. It fails with the real error if the torch build has no kernels for this GPU, if
there is no C compiler for torch.compile, if compiling fails, or if the compiled loss disagrees
with the eager one. Prints the compile time, the step rate and the peak memory. Needs no data.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import yaml

from prism.models.decoder import build
from prism.models.vocab import SIDVocab
from prism.train.tiger import loss

ROOT = Path(__file__).resolve().parent.parent
LEVELS, CODEBOOK = 5, 512  # the 100M generator's semantic IDs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/pretrain/decoder-100m-release.yaml"
    )
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        print("no CUDA GPU visible to torch", file=sys.stderr)
        return 1
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    print(
        f"{torch.cuda.get_device_name()} ({arch}), torch {torch.__version__}, "
        f"CUDA {torch.version.cuda}, builds for {' '.join(torch.cuda.get_arch_list())}"
    )
    if arch not in torch.cuda.get_arch_list():
        # The arch list can omit a GPU whose family's cubins still run on it: the B300
        # reports sm_103 while the CUDA 13.0 build lists sm_100, and those kernels work.
        # Probe with a real op and only fail when the kernels truly cannot execute.
        try:
            probe = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
            probe = probe @ probe
            torch.cuda.synchronize()
            del probe
        except RuntimeError as exc:
            print(
                f"this torch build has no kernels for {arch}: install the build for the GPU "
                f"(cu130 for Blackwell GPUs, see step 0 of the runbook): {exc}",
                file=sys.stderr,
            )
            return 1
        print(f"note: {arch} is not in the arch list, but the build's kernels run on it")
    if not (shutil.which("cc") or shutil.which("gcc")):
        print(
            "no C compiler: torch.compile needs one (apt install build-essential)", file=sys.stderr
        )
        return 1

    cfg = yaml.safe_load(args.config.read_text())
    vocab = SIDVocab(
        levels=LEVELS, codebook_size=CODEBOOK, user_buckets=cfg["model"]["user_buckets"]
    )
    device = torch.device("cuda")
    model = build(vocab, cfg["model"]).to(device)
    # A full-length row: a user token, 20 items of 5 codes and EOS, then the 5 target codes and
    # EOS (108 tokens), padded to a multiple of 16 as the training loop pads it.
    width = 1 + cfg.get("max_history", 20) * LEVELS + 1 + LEVELS + 1
    width += -width % 16
    generator = torch.Generator(device=device).manual_seed(0)
    ids = torch.randint(2, vocab.size, (args.batch, width), device=device, generator=generator)
    labels = torch.full_like(ids, -100)
    labels[:, -(LEVELS + 1) :] = ids[:, -(LEVELS + 1) :]
    mask = torch.ones_like(ids)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    compiled = torch.compile(loss, dynamic=False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.eval()
        eager_value = float(loss(model, ids, mask, labels))
        start = time.time()
        compiled_value = float(compiled(model, ids, mask, labels))
    model.train()
    print(f"compiled the loss in {time.time() - start:.0f} s")
    if abs(compiled_value - eager_value) > 0.05 * abs(eager_value):
        print(f"compiled loss {compiled_value:.4f} != eager {eager_value:.4f}", file=sys.stderr)
        return 1

    def step() -> float:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = compiled(model, ids, mask, labels)
        value.backward()  # type: ignore[no-untyped-call,unused-ignore]
        optimizer.step()
        return float(value)

    start = time.time()
    step()  # compiles the training graph
    print(f"compiled the training step in {time.time() - start:.0f} s")
    torch.cuda.synchronize()
    start = time.time()
    values = [step() for _ in range(args.steps)]
    rate = args.steps / (time.time() - start)
    if not all(v == v and v < 1e4 for v in values):
        print(f"training loss is not finite: {values}", file=sys.stderr)
        return 1
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"{rate:.1f} steps/s at batch {args.batch} x {width} tokens, peak {peak:.1f} GB; "
        f"loss {values[0]:.3f} -> {values[-1]:.3f}"
    )
    print("GPU check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
