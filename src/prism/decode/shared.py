"""Beam search for the decoder-only generator with the history's KV cache stored once per request.

Hugging Face ``generate`` copies the prompt (the user's history) to every beam before the first
forward pass. Here the history is run once per request; its keys and values are shared by all of
the request's beams and never copied or reordered. Each beam keeps only the keys and values of
the few codes it has decoded, and those are gathered by parent beam after each pruning step.

Beams are ranked by the summed log-probability of the item's codes and the end token, the score
exact retrieval ranks every item by. Every beam has the same length, so no length penalty applies.
See docs/design/shared-history-kv.md.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from prism.decode.beam import left_align
from prism.models.vocab import EOS, PAD
from prism.train.examples import MAX_HISTORY

if TYPE_CHECKING:
    import torch
    from torch.cuda import _POOL_HANDLE
    from transformers import PreTrainedModel

    from prism.decode.constrain import PrefixMask

# Rounds stored keys and values to a cache format (``prism.quant.formats.KV_FORMATS``); it acts on
# the last dimension, one vector per token and head.
KVRound = Callable[["torch.Tensor"], "torch.Tensor"]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def shared_beam_search(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    levels: int,
    beams: int,
    half: bool = True,
    constraint: PrefixMask | None = None,
    kv: KVRound | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Beam search over ``levels`` codes, then the end token. With ``constraint``, every step
    only extends prefixes of real items; beams that found no valid continuation score -inf.
    With ``kv``, every key and value is rounded by it when stored, as a lower-precision cache
    would hold it.

    Returns the codes of every beam, ``[B, beams, levels]``, and their scores, ``[B, beams]``,
    best first.
    """
    import torch

    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.float16, enabled=half and input_ids.is_cuda),
    ):
        return _search(
            model, input_ids, attention_mask, levels, beams, constraint=constraint, kv=kv
        )


def _search(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    levels: int,
    beams: int,
    own_prefill: bool = False,
    constraint: PrefixMask | None = None,
    kv: KVRound | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    core = model.model
    # Attention runs in this dtype; projections and MLPs follow autocast as in ``generate``.
    # Without autocast, everything runs in the model's own dtype (float32, or bfloat16 for the
    # engines whose linear layers are quantized kernels).
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
    else:
        dtype = core.embed_tokens.weight.dtype
    ids, mask = left_align(input_ids, attention_mask)
    batch = ids.shape[0]
    if own_prefill:
        history, last = _prefill(model, ids, mask, dtype)
    else:
        # Positions count from each row's first real token, as in ``generate``.
        out = core(
            input_ids=ids,
            attention_mask=mask,
            position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
            use_cache=True,
        )
        # [B, kv, P, d] per layer. Under autocast the cache comes out in float32: cast it once
        # here, not in every layer at every step.
        history = [(layer.keys.to(dtype), layer.values.to(dtype)) for layer in out.cache.layers]
        last = out.last_hidden_state[:, -1]
    if kv is not None:
        # The history's own attention used full-precision keys and values, as a prefill kernel
        # does; what is stored, and read by every decode step, is rounded.
        history = [(kv(k), kv(v)) for k, v in history]
    # Padding of the history as an additive bias, [B, 1, 1, P]: broadcasts over kv heads and rows.
    bias = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
    bias = bias.masked_fill(mask == 0, float("-inf"))[:, None, None, :]
    lengths = mask.sum(-1)

    logp = torch.log_softmax(model.lm_head(last), -1, dtype=torch.float32)
    vocab_size = logp.shape[-1]
    if constraint is not None:
        logp = constraint.apply(logp, ids[:, :0])  # the first code of any item
    scores, first = logp.topk(min(beams, vocab_size), dim=-1)  # [B, W]
    codes = first[:, :, None]
    own: list[tuple[torch.Tensor, torch.Tensor]] = []  # each beam's decoded keys and values

    head_dim = core.layers[0].self_attn.head_dim
    kv_heads = model.config.num_key_value_heads
    groups = model.config.num_attention_heads // kv_heads
    for step in range(1, levels + 1):
        width = codes.shape[1]
        hidden = core.embed_tokens(codes[:, :, -1])  # [B, W, hidden]
        position = (lengths + step - 1)[:, None]  # [B, 1], the same for every beam of a row
        cos, sin = core.rotary_emb(hidden, position)
        cos, sin = cos.to(dtype)[:, :, None, :], sin.to(dtype)[:, :, None, :]  # [B, 1, 1, d]
        for i, layer in enumerate(core.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            q = attn.q_norm(attn.q_proj(x).view(batch, width, -1, head_dim)).to(dtype)
            k = attn.k_norm(attn.k_proj(x).view(batch, width, kv_heads, head_dim)).to(dtype)
            v = attn.v_proj(x).view(batch, width, kv_heads, head_dim).to(dtype)
            q = (q * cos + _rotate_half(q) * sin) * attn.scaling
            k = k * cos + _rotate_half(k) * sin
            if kv is not None:
                k, v = kv(k), kv(v)
            if len(own) <= i:
                own.append((k[:, :, None], v[:, :, None]))  # [B, W, t, kv, d]
            else:
                own[i] = (
                    torch.cat([own[i][0], k[:, :, None]], 2),
                    torch.cat([own[i][1], v[:, :, None]], 2),
                )
            o = _attend(q, history[i], own[i], bias, kv_heads, groups)
            hidden = hidden + attn.o_proj(o.reshape(batch, width, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        logits = model.lm_head(core.norm(hidden))  # [B, W, V]
        # One kernel from half-precision logits to float32 log-probabilities.
        logp = torch.log_softmax(logits, -1, dtype=torch.float32)
        if step == levels:
            scores = scores + logp[..., EOS]
            break
        if constraint is not None:
            logp = constraint.apply(logp, codes)
        logp += scores[:, :, None]
        top = logp.view(batch, -1).topk(min(beams, width * vocab_size))
        parent, token = top.indices // vocab_size, top.indices % vocab_size
        scores = top.values
        codes = torch.cat([_take(codes, parent), token[:, :, None]], 2)
        own = [(_take(k, parent), _take(v, parent)) for k, v in own]

    order = scores.argsort(dim=-1, descending=True)
    return _take(codes, order), scores.gather(1, order)


def _prefill(
    model: PreTrainedModel, ids: torch.Tensor, mask: torch.Tensor, dtype: torch.dtype
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """The history's forward pass from the model's own weights, the same computation as
    Hugging Face's but without its mask building, which can synchronise with the host and so
    cannot be captured in a CUDA graph. Returns each layer's keys and values ``[B, kv, P, d]``
    and the last position's final hidden state."""
    import torch

    core = model.model
    batch, length = ids.shape
    head_dim = core.layers[0].self_attn.head_dim
    kv_heads = model.config.num_key_value_heads
    hidden = core.embed_tokens(ids)
    cos, sin = core.rotary_emb(hidden, (mask.cumsum(-1) - 1).clamp(min=0))
    cos, sin = cos.to(dtype)[:, :, None, :], sin.to(dtype)[:, :, None, :]  # [B, P, 1, d]
    # Causal attention over real tokens. A padding position attends to itself only, so no row
    # is empty; padding is masked out of every later use of the cache.
    eye = torch.eye(length, dtype=torch.bool, device=ids.device)
    allowed = (eye.cumsum(0).bool() & mask.bool()[:, None, :]) | eye  # [B, P, P]
    history = []
    for layer in core.layers:
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        q = attn.q_norm(attn.q_proj(x).view(batch, length, -1, head_dim)).to(dtype)
        k = attn.k_norm(attn.k_proj(x).view(batch, length, kv_heads, head_dim)).to(dtype)
        v = attn.v_proj(x).view(batch, length, kv_heads, head_dim).to(dtype)
        q = (q * cos + _rotate_half(q) * sin).transpose(1, 2)  # [B, heads, P, d]
        k = (k * cos + _rotate_half(k) * sin).transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        history.append((k, v))
        with torch.autocast("cuda", enabled=False):
            o = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed[:, None], scale=attn.scaling, enable_gqa=True
            )
        hidden = hidden + attn.o_proj(o.transpose(1, 2).reshape(batch, length, -1))
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return history, core.norm(hidden[:, -1])


def _attend(
    q: torch.Tensor,
    history: tuple[torch.Tensor, torch.Tensor],
    own: tuple[torch.Tensor, torch.Tensor],
    bias: torch.Tensor,
    kv_heads: int,
    groups: int,
) -> torch.Tensor:
    """Attention of every beam's new query over the shared history and its own decoded tokens,
    with one softmax over both. ``q`` is ``[B, W, heads, d]``, scaled; returns the same shape.

    The history part is one batched product per request and kv head: the ``W x groups`` query
    rows of a request read the history's keys once, with no copy per beam.
    """
    import torch

    keys, values = history  # [B, kv, P, d]
    own_k, own_v = own  # [B, W, t, kv, d]
    batch, width, _, dim = q.shape
    steps = own_k.shape[2]
    with torch.autocast("cuda", enabled=False):
        rows = q.view(batch, width, kv_heads, groups, dim).transpose(1, 2)  # [B, kv, W, g, d]
        shared = torch.matmul(rows.reshape(batch, kv_heads, width * groups, dim), keys.mT)
        shared += bias  # [B, kv, W*g, P]
        mine = torch.einsum("bhwgd,bwthd->bhwgt", rows, own_k)
        mine = mine.reshape(batch, kv_heads, width * groups, steps)
        # Half-precision softmax accumulates in float32, as attention kernels do.
        probs = torch.softmax(torch.cat([mine, shared], -1), -1)
        out = torch.matmul(probs[..., steps:], values)  # [B, kv, W*g, d]
        out = out.view(batch, kv_heads, width, groups, dim)
        out = out + torch.einsum(
            "bhwgt,bwthd->bhwgd",
            probs[..., :steps].view(batch, kv_heads, width, groups, steps),
            own_v,
        )
    return out.permute(0, 2, 1, 3, 4).reshape(batch, width, kv_heads * groups, dim)


def _take(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Rows of ``x`` along dim 1 (beams) picked by ``index`` ``[B, W]``."""
    shape = (*index.shape, *x.shape[2:])
    return x.gather(1, index.view(*index.shape, *[1] * (x.dim() - 2)).expand(shape))


class GraphedSearch:
    """The whole search (prefill, every decode step and pruning) captured as one CUDA graph per
    batch size and beam width, and replayed.

    Without graphs, a search launches about a thousand small kernels from Python, and at small
    batches that launch time, not the GPU, sets the latency. Every prompt is padded on the right
    to one length, ``prompt`` (by default the longest history rounded up to a multiple of 16), so
    a request's length never selects a graph and no capture happens while serving; ``left_align``
    moves the padding to the left as before. The padding costs little: a request's decode steps
    process ``beams`` tokens each, far more than its prompt. A longer prompt is rounded up to a
    multiple of 16 and gets its own graph. On a CPU the same search runs without a graph.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        levels: int,
        half: bool = True,
        prompt: int | None = None,
        constraint: PrefixMask | None = None,
        kv: KVRound | None = None,
    ) -> None:
        self.model = model
        self.kv = kv
        self.levels = levels
        self.half = half
        self.constraint = constraint  # its tables must already be on the model's device
        # The user token, MAX_HISTORY items of ``levels`` codes, and the end token.
        longest = 2 + MAX_HISTORY * levels
        self.prompt = prompt if prompt is not None else -(-longest // 16) * 16
        self.graphs: dict[tuple[int, int, int], _Graph] = {}
        self.pool: _POOL_HANDLE | None = None  # one memory pool shared by all graphs

    def __call__(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, beams: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import torch

        batch, length = input_ids.shape
        padded = self.prompt if length <= self.prompt else -(-length // 16) * 16
        ids = torch.nn.functional.pad(input_ids, (0, padded - length), value=PAD)
        mask = torch.nn.functional.pad(attention_mask, (0, padded - length), value=0)
        if not ids.is_cuda:
            with torch.inference_mode():
                return _search(
                    self.model, ids, mask, self.levels, beams, True, self.constraint, self.kv
                )
        key = (batch, padded, beams)
        graph = self.graphs.get(key) or self._capture(key, ids.device)
        with torch.inference_mode():
            graph.ids.copy_(ids)
            graph.mask.copy_(mask)
            graph.graph.replay()
            return graph.codes.clone(), graph.scores.clone()

    def _capture(self, key: tuple[int, int, int], device: torch.device) -> _Graph:
        import torch

        batch, length, beams = key
        with torch.inference_mode():
            ids = torch.full((batch, length), EOS, dtype=torch.long, device=device)
            mask = torch.ones((batch, length), dtype=torch.long, device=device)

            def run() -> tuple[torch.Tensor, torch.Tensor]:
                # The autocast weight cache must be off while capturing.
                with torch.autocast(
                    "cuda", dtype=torch.float16, enabled=self.half, cache_enabled=False
                ):
                    return _search(
                        self.model, ids, mask, self.levels, beams, True, self.constraint, self.kv
                    )

            # Warm up on a side stream (library handles and workspaces), then capture.
            stream = torch.cuda.Stream(device)  # type: ignore[no-untyped-call, unused-ignore]
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    run()
            torch.cuda.current_stream(device).wait_stream(stream)
            # The graph's pool cannot reuse blocks the eager warm-up left in the cache: free them,
            # so a batch that ran eagerly also fits in the capture.
            torch.cuda.empty_cache()
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                codes, scores = run()
        self.graphs[key] = _Graph(graph, ids, mask, codes, scores)
        return self.graphs[key]


class _Graph:
    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        ids: torch.Tensor,
        mask: torch.Tensor,
        codes: torch.Tensor,
        scores: torch.Tensor,
    ) -> None:
        self.graph, self.ids, self.mask, self.codes, self.scores = graph, ids, mask, codes, scores
