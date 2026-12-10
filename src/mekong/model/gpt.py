"""A small modern decoder-only transformer, written from scratch.

Block layout (pre-norm):  x -> x + Attn(RMSNorm(x)) -> x + MLP(RMSNorm(x))
- RMSNorm: rescales each vector by its root-mean-square; cheaper than LayerNorm,
  and normalizing *before* each sublayer keeps deep stacks stable.
- RoPE: position is injected by rotating query/key pairs by an angle that grows
  with position, so attention scores depend on relative distance.
- Causal attention via PyTorch's fused scaled_dot_product_attention.
- SwiGLU MLP: silu(x W1) * (x W3), then W2. A gated MLP that trains better than ReLU.
- No biases; the output head shares weights with the token embedding (saves
  vocab * d_model parameters, which matters a lot at 10M parameters).

Optional switches (all off by default, so the default model is unchanged):
- qk_norm: RMS-normalize queries and keys per head before RoPE; keeps attention
  logits bounded and tolerates higher learning rates.
- attn_gate: per-head sigmoid gate on the attention output, computed from the
  block input (Qwen "Gated Attention", 2025). Lets a head output ~nothing instead
  of dumping attention on the first token.
- value_residual: every layer mixes its values with the first layer's values
  through a learned weight (ResFormer); counters value-stream collapse in depth.
- canon: causal depthwise conv before attention and before the MLP (see extras).
- ngram_buckets > 0: hashed bigram/trigram memory read before block ``ngram_layer``.
- mlp="relu2": W2 relu(W1 x)^2 with two matrices instead of SwiGLU's three; use
  ffn_hidden = 1.5x the SwiGLU width for an equal parameter count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from mekong.model.extras import Canon, NgramMemory


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 8192
    seq_len: int = 512
    d_model: int = 320
    n_layer: int = 6
    n_head: int = 5
    ffn_hidden: int = 864  # ~8/3 * d_model, rounded to a multiple of 32
    rope_base: float = 10_000.0
    norm_eps: float = 1e-6
    qk_norm: bool = False
    attn_gate: bool = False
    value_residual: bool = False
    canon: bool = False
    ngram_buckets: int = 0
    ngram_dim: int = 64
    ngram_layer: int = 1
    mlp: str = "swiglu"  # swiglu | relu2

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


def rope_tables(seq_len: int, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape [seq_len, head_dim // 2]."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (first half, second half) of the head dimension. x: [B, H, T, D]."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos, sin = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_head:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head, self.head_dim, self.eps = cfg.n_head, cfg.head_dim, cfg.norm_eps
        self.qk_norm = cfg.qk_norm
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gate = nn.Linear(cfg.d_model, cfg.n_head, bias=False) if cfg.attn_gate else None
        # Weight on this layer's own values vs the first layer's (1.0 = plain attention).
        self.v_mix = nn.Parameter(torch.tensor(0.5)) if cfg.value_residual else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v_first: torch.Tensor | None = None,
        cache: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (output, values); the first layer's values feed value_residual.

        ``cache`` is this layer's [keys, values] from earlier positions (rotated keys),
        extended in place. With a non-empty cache only one new position is allowed.
        """
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,), eps=self.eps)
            k = F.rms_norm(k, (self.head_dim,), eps=self.eps)
        if self.v_mix is not None and v_first is not None:
            v = self.v_mix * v + (1 - self.v_mix) * v_first
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        v_out = v
        if cache is not None and cache:
            if t != 1:
                raise ValueError("a filled KV cache takes one new position at a time")
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        if cache is not None:
            cache[:] = [k, v]
        # A single query attends to every cached key, so it needs no causal mask.
        causal = cache is None or k.shape[2] == t
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)  # [B, H, T, D]
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)
        return self.proj(y.transpose(1, 2).reshape(b, t, c)), v_out


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ReLU2(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.relu(self.w1(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        if cfg.mlp not in ("swiglu", "relu2"):
            raise ValueError(f"unknown mlp {cfg.mlp!r}")
        self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else ReLU2(cfg)
        self.canon_a = Canon(cfg.d_model) if cfg.canon else nn.Identity()
        self.canon_c = Canon(cfg.d_model) if cfg.canon else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v_first: torch.Tensor | None = None,
        cache: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a, v = self.attn(self.canon_a(self.norm1(x)), cos, sin, v_first, cache)
        x = x + a
        return x + self.mlp(self.canon_c(self.norm2(x))), v


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ngram = (
            NgramMemory(cfg.d_model, cfg.ngram_buckets, cfg.ngram_dim, cfg.norm_eps)
            if cfg.ngram_buckets
            else None
        )
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_tables(cfg.seq_len, cfg.head_dim, cfg.rope_base)
        self.rope_cos: torch.Tensor
        self.rope_sin: torch.Tensor
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        # GPT-2 style: shrink residual output projections so the stream's variance
        # does not grow with depth.
        for name, p in self.named_parameters():
            if name.endswith(("attn.proj.weight", "mlp.w2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: list[list] | None = None,
    ) -> torch.Tensor:
        """Return logits [B, T, V], or the mean cross-entropy if ``targets`` is given.

        ``cache`` (one list per layer, from ``new_cache``) makes ``idx`` the positions
        after those already cached: the prompt first, then one token per call.
        """
        t = idx.shape[1]
        pos = cache[0][0].shape[2] if cache and cache[0] else 0
        if pos + t > self.cfg.seq_len:
            raise ValueError(f"sequence length {pos + t} > model limit {self.cfg.seq_len}")
        cos, sin = self.rope_cos[pos : pos + t], self.rope_sin[pos : pos + t]
        x = self.embed(idx)
        v_first = None
        for i, block in enumerate(self.blocks):
            if self.ngram is not None and i == self.cfg.ngram_layer:
                x = self.ngram(x, idx)
            x, v = block(x, cos, sin, v_first, None if cache is None else cache[i])
            v_first = v if v_first is None else v_first
        logits = F.linear(self.norm(x), self.embed.weight)  # tied output head
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))

    def new_cache(self) -> list[list]:
        """Empty per-layer KV cache for ``forward(..., cache=...)``."""
        if self.cfg.canon or self.ngram is not None:
            raise NotImplementedError("KV cache does not cover canon or n-gram memory")
        return [[] for _ in self.blocks]

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample ``max_new`` tokens after ``idx`` ([B, T]).

        Uses a KV cache when prompt + new tokens fit the context and the architecture
        allows it; otherwise re-runs the (sliding) window for every token.
        """
        cache = None
        if idx.shape[1] + max_new <= self.cfg.seq_len and not self.cfg.canon and self.ngram is None:
            cache = self.new_cache()
        nxt = None
        for _ in range(max_new):
            if cache is None:
                logits = self(idx[:, -self.cfg.seq_len :])[:, -1, :].float()
            else:
                step = idx if nxt is None else nxt
                logits = self(step, cache=cache)[:, -1, :].float()
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
