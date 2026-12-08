"""Training and evaluation loop for the generators: the TIGER-style T5 and the decoder-only model.

Needs the ``embed`` extra (torch, transformers). The learning rate warms up linearly and then
decays with the inverse square root of the step, the shape of TIGER's schedule. Validation
Recall@10 is checked every ``eval_every`` steps on a fixed sample of validation users, and the
best checkpoint is kept.
"""

from __future__ import annotations

import copy
import itertools
import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from prism.bench.metrics import ndcg_at_k, recall_at_k
from prism.decode.beam import Catalog, generate
from prism.models.decoder import is_decoder_only
from prism.models.vocab import PAD, SIDVocab
from prism.train.examples import Example, encode

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel

Batch = tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 50_000
    eval_every: int = 2_000
    eval_users: int = 4_000
    patience: int = 5  # evaluations without improvement before stopping
    eval_beams: int = 20
    # Users decoded at once in validation. Each brings eval_beams sequences and their KV cache,
    # so on a CPU this needs to be far smaller than on a GPU.
    eval_batch_size: int = 256
    log_every: int = 200
    amp: bool = True
    seed: int = 0
    # Micro-batches per optimizer step: each holds batch_size / accumulate examples and their
    # gradients are summed, so a step sees batch_size examples with a fraction of the memory.
    accumulate: int = 1
    # float16 with loss scaling, or bfloat16 (no scaling; for GPUs that support it, such as A100
    # and H100).
    amp_dtype: str = "float16"
    # torch.compile the training step: fuses the many small operations (norms, activations,
    # rotary embeddings) into fewer kernels. Batch widths are padded to a multiple of 16 so it
    # compiles a handful of shapes instead of one per width.
    compile: bool = False

    def micro_batch_size(self) -> int:
        if self.batch_size % self.accumulate:
            raise ValueError(f"batch_size {self.batch_size} is not a multiple of {self.accumulate}")
        return self.batch_size // self.accumulate


def _pad(rows: Sequence[Sequence[int]], value: int) -> list[list[int]]:
    width = max(len(r) for r in rows)
    return [list(r) + [value] * (width - len(r)) for r in rows]


def _batch(
    pairs: Sequence[tuple[list[int], list[int]]], device: torch.device, decoder_only: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Input IDs, attention mask and labels. For T5 the input is the source and the labels the
    target. For a decoder-only model the input is the source followed by the target, and only
    the target is labelled; the model shifts the labels by one itself."""
    import torch

    if decoder_only:
        rows = [s + t for s, t in pairs]
        ids = torch.tensor(_pad(rows, PAD), device=device)
        mask = torch.tensor(_pad([[1] * len(r) for r in rows], 0), device=device)
        labels = torch.tensor(_pad([[-100] * len(s) + t for s, t in pairs], -100), device=device)
        return ids, mask, labels
    sources = torch.tensor(_pad([s for s, _ in pairs], PAD), device=device)
    labels = torch.tensor(_pad([t for _, t in pairs], -100), device=device)
    return sources, (sources != PAD).long(), labels


def pad_width(
    ids: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor, multiple: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a batch on the right to a width that is a multiple of ``multiple``."""
    import torch

    extra = -ids.shape[1] % multiple
    if not extra:
        return ids, mask, labels
    pad = torch.nn.functional.pad
    return (
        pad(ids, (0, extra), value=PAD),
        pad(mask, (0, extra)),
        pad(labels, (0, extra), value=-100),
    )


def loss(
    model: PreTrainedModel, ids: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """The model's training loss. For a decoder-only model the vocabulary projection runs only
    at the positions that predict a label (six per example, not every position of the padded
    row), which gives the same mean cross-entropy as the model's own loss with far less work.

    Decoder-only batches are padded on the right, so under the causal mask no real token can
    attend to padding and the padding mask changes nothing at the positions the loss reads. It is
    left out, which lets scaled-dot-product attention use its causal FlashAttention kernel."""
    import torch

    if not is_decoder_only(model):
        out: torch.Tensor = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        return out
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    targets = labels[:, 1:]
    keep = targets != -100
    logits = model.lm_head(hidden[:, :-1][keep])
    return torch.nn.functional.cross_entropy(logits.float(), targets[keep])


def evaluate(
    model: PreTrainedModel,
    examples: Sequence[Example],
    sids: NDArray[np.int64],
    vocab: SIDVocab,
    catalog: Catalog,
    beams: int,
    ks: Sequence[int] = (5, 10),
    batch_size: int = 256,
    constrained: bool = False,
) -> dict[str, float]:
    prompts = [encode(e, sids, vocab)[0] for e in examples]
    targets = [e.target for e in examples]
    return evaluate_prompts(model, prompts, targets, catalog, beams, ks, batch_size, constrained)


def evaluate_prompts(
    model: PreTrainedModel,
    prompts: Sequence[Sequence[int]],
    targets: Sequence[int],
    catalog: Catalog,
    beams: int,
    ks: Sequence[int] = (5, 10),
    batch_size: int = 256,
    constrained: bool = False,
) -> dict[str, float]:
    """Recall, NDCG and validity of beam search from tokenized prompts."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    ranked: list[list[int]] = []
    valid = total = 0
    start = time.time()
    for i in range(0, len(prompts), batch_size):
        input_ids = torch.tensor(_pad(prompts[i : i + batch_size], PAD), device=device)
        got, v, n = generate(
            model, input_ids, (input_ids != PAD).long(), catalog, beams, max(ks), constrained
        )
        ranked.extend(got)
        valid += v
        total += n
    metrics = {f"recall@{k}": recall_at_k(ranked, list(targets), k) for k in ks}
    metrics |= {f"ndcg@{k}": ndcg_at_k(ranked, list(targets), k) for k in ks}
    metrics["validity"] = valid / total
    metrics["users"] = len(prompts)
    metrics["seconds"] = round(time.time() - start, 1)
    return metrics


def train(
    model: PreTrainedModel,
    train_examples: Sequence[Example],
    valid_examples: Sequence[Example],
    sids: NDArray[np.int64],
    vocab: SIDVocab,
    catalog: Catalog,
    config: TrainConfig,
    log: Callable[[str], None] = print,
) -> tuple[PreTrainedModel, list[dict[str, float]], list[dict[str, float]]]:
    """Train on a list of examples; return the best model by validation Recall@10, the
    evaluation history and the training curve (mean loss, learning rate and speed over each
    ``log_every`` window)."""
    device = next(model.parameters()).device
    rng = np.random.default_rng(config.seed)
    pairs = [encode(e, sids, vocab) for e in train_examples]
    decoder_only = is_decoder_only(model)
    sample = rng.choice(
        len(valid_examples), min(config.eval_users, len(valid_examples)), replace=False
    )
    valid_sample = [valid_examples[i] for i in sorted(sample)]
    prompts = [encode(e, sids, vocab)[0] for e in valid_sample]
    targets = [e.target for e in valid_sample]

    def batches() -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        while True:
            order = rng.permutation(len(pairs))
            size = config.micro_batch_size()
            for i in range(0, len(order) - size + 1, size):
                yield _batch([pairs[j] for j in order[i : i + size]], device, decoder_only)

    return train_batches(model, batches(), prompts, targets, catalog, config, log)


def train_batches(
    model: PreTrainedModel,
    batches: Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | Batch],
    valid_prompts: Sequence[Sequence[int]],
    valid_targets: Sequence[int],
    catalog: Catalog,
    config: TrainConfig,
    log: Callable[[str], None] = print,
) -> tuple[PreTrainedModel, list[dict[str, float]], list[dict[str, float]]]:
    """The training loop over any source of (input IDs, attention mask, labels) batches, as
    tensors or numpy arrays. Validation Recall@10 on the given prompts picks the checkpoint."""
    import torch

    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    torch.manual_seed(config.seed)
    if cuda:
        # TF32 for whatever matrix products run outside autocast (the loss's float32 parts).
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay, fused=cuda
    )
    loss_fn = torch.compile(loss, dynamic=False) if config.compile and cuda else loss

    def lr_scale(step: int) -> float:
        step = max(step, 1)
        return min(step / config.warmup_steps, math.sqrt(config.warmup_steps / step))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    if config.amp_dtype not in ("float16", "bfloat16"):
        raise ValueError(f"amp_dtype must be float16 or bfloat16, not {config.amp_dtype}")
    use_amp = config.amp and cuda
    amp_dtype = torch.bfloat16 if config.amp_dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    def to_device(x: torch.Tensor | NDArray[np.int64]) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(device, non_blocking=True)
        return torch.from_numpy(x).to(device, non_blocking=True)

    history: list[dict[str, float]] = []
    curve: list[dict[str, float]] = []
    window_loss, window_steps = torch.zeros((), device=device), 0
    best_recall, best_state, stale = -1.0, copy.deepcopy(model.state_dict()), 0
    start, train_seconds = time.time(), 0.0

    def steps() -> Iterator[list[tuple[Any, Any, Any]]]:
        source = iter(batches)
        while len(group := list(itertools.islice(source, config.accumulate))) == config.accumulate:
            yield group

    for step, group in enumerate(steps(), start=1):
        model.train()
        step_start = time.time()
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=device)
        for micro in group:
            sources, mask, labels = (to_device(x) for x in micro)
            if config.compile:
                sources, mask, labels = pad_width(sources, mask, labels, 16)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                # Every example has the same number of labelled tokens, so the mean over the
                # micro-batches is the mean over the whole batch.
                micro_loss = loss_fn(model, sources, mask, labels) / config.accumulate
            scaler.scale(micro_loss).backward()  # type: ignore[no-untyped-call,unused-ignore]
            step_loss += micro_loss.detach().float()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        train_seconds += time.time() - step_start
        window_loss += step_loss.detach().float()
        window_steps += 1
        if step % config.log_every == 0:
            mean_loss = float(window_loss) / window_steps
            point = {
                "step": step,
                "loss": round(mean_loss, 4),
                "lr": float(scheduler.get_last_lr()[0]),
                "steps_per_second": round(step / train_seconds, 2),
            }
            peak = ""
            if device.type == "cuda":
                point["peak_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
                peak = f", peak {point['peak_memory_gb']} GB"
            curve.append(point)
            window_loss, window_steps = torch.zeros((), device=device), 0
            log(
                f"step {step} loss {mean_loss:.4f} "
                f"({step / train_seconds:.1f} training steps/s{peak})"
            )

        if step % config.eval_every == 0 or step == config.max_steps:
            metrics = evaluate_prompts(
                model,
                valid_prompts,
                valid_targets,
                catalog,
                config.eval_beams,
                batch_size=config.eval_batch_size,
            )
            metrics |= {
                "step": step,
                "loss": round(float(step_loss.detach()), 4),
                "elapsed": round(time.time() - start),
            }
            history.append(metrics)
            log(
                f"step {step} loss {metrics['loss']} valid recall@10 {metrics['recall@10']:.4f} "
                f"ndcg@10 {metrics['ndcg@10']:.4f} validity {metrics['validity']:.3f} "
                f"({metrics['elapsed']}s)"
            )
            if metrics["recall@10"] > best_recall:
                best_recall, best_state, stale = (
                    metrics["recall@10"],
                    copy.deepcopy(model.state_dict()),
                    0,
                )
            else:
                stale += 1
                if stale >= config.patience:
                    log(f"stopping: no improvement in {config.patience} evaluations")
                    break
        if step >= config.max_steps:
            break
    model.load_state_dict(best_state)
    return model, history, curve
