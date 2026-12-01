"""Constrained decoding on the GPU: every beam step may only extend a prefix of a real item.

The catalog's trie is stored as tensors, one table per depth: the sorted packed prefixes of that
length, and for each a mask of the codes that can follow it. A step looks every beam's prefix up
with one ``searchsorted`` and masks the next-token log-probabilities, so there is no Python loop
and no transfer to the host, and the step can run inside a CUDA graph. After the last code only
the end token is allowed.

Masking happens after the log-softmax, without renormalising, as Hugging Face applies logits
processors: a beam's score stays the model's log-probability of its tokens, the score exact
retrieval ranks items by. See docs/design/constrained-decoding.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from prism.models.vocab import EOS

if TYPE_CHECKING:
    import torch

    from prism.decode.beam import Catalog


class PrefixMask:
    """The catalog's trie as per-depth tensors on one device."""

    def __init__(self, catalog: Catalog, device: torch.device | str) -> None:
        import torch

        vocab = catalog.vocab
        self.levels, self.size = vocab.levels, vocab.codebook_size
        self.code_offset = vocab.code_offset
        self.vocab_size = vocab.size
        codes = torch.tensor(
            [
                [t - self.code_offset - level * self.size for level, t in enumerate(tokens)]
                for tokens in catalog.item_of
            ],
            dtype=torch.long,
        )  # [items, levels], code values 0..size-1
        self.keys: list[torch.Tensor] = []  # per depth: sorted packed prefixes
        self.allowed: list[torch.Tensor] = []  # per depth: [prefixes, size] bool
        for depth in range(self.levels):
            packed = _pack(codes[:, :depth], self.size)
            keys, index = torch.unique(packed, sorted=True, return_inverse=True)
            allowed = torch.zeros(len(keys), self.size, dtype=torch.bool)
            allowed[index, codes[:, depth]] = True
            self.keys.append(keys.to(device))
            self.allowed.append(allowed.to(device))

    def apply(self, logp: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        """Mask ``logp`` ``[..., V]`` to the tokens that can follow ``prefix`` ``[..., depth]``
        (generated tokens, codes so far). Disallowed tokens get -inf; allowed ones keep their
        value."""
        import torch

        depth = prefix.shape[-1]
        out = torch.full_like(logp, float("-inf"))
        if depth >= self.levels:
            out[..., EOS] = logp[..., EOS]
            return out
        offsets = self.code_offset + self.size * torch.arange(depth, device=prefix.device)
        codes = prefix.long() - offsets
        known = ((codes >= 0) & (codes < self.size)).all(-1)
        packed = _pack(codes.clamp(0, self.size - 1), self.size)
        keys = self.keys[depth]
        at = torch.searchsorted(keys, packed).clamp(max=len(keys) - 1)
        rows = self.allowed[depth][at] & (known & (keys[at] == packed))[..., None]  # [..., size]
        start = self.code_offset + depth * self.size
        block = logp[..., start : start + self.size]
        out[..., start : start + self.size] = block.masked_fill(~rows, float("-inf"))
        return out


def _pack(codes: torch.Tensor, size: int) -> torch.Tensor:
    """One integer per prefix of codes ``[..., depth]``: the codes as digits in base ``size``.
    The empty prefix packs to 0."""
    import torch

    depth = codes.shape[-1]
    if depth == 0:
        return torch.zeros(codes.shape[:-1], dtype=torch.long, device=codes.device)
    weights = size ** torch.arange(depth - 1, -1, -1, device=codes.device)
    return (codes * weights).sum(-1)


class ConstrainedLogitsProcessor:
    """``PrefixMask`` as a Hugging Face logits processor for ``generate``: no host transfer per
    step, unlike ``prefix_allowed_tokens_fn``, which returns Python lists for every beam.

    ``skip`` is the number of tokens before the first code in each row ``generate`` passes: the
    prompt width for a decoder-only model, the decoder start token for T5."""

    def __init__(self, mask: PrefixMask, skip: int) -> None:
        self.mask = mask
        self.skip = skip

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        return self.mask.apply(scores, input_ids[:, self.skip :])
