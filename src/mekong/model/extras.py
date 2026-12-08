"""Optional architecture pieces, each switched on by a GPTConfig flag (all off by default).

- Canon layer (Allen-Zhu, "Physics of Language Models" part 4.1/4.2): a causal
  depthwise convolution over the last few positions, added residually. It lets
  every token mix with its immediate neighbours before attention / MLP.
- Hashed n-gram memory (DeepSeek "Conditional Memory via Scalable Lookup", 2026):
  embeddings looked up by a hash of the last 2 and 3 token ids, projected to the
  model width and added to the residual stream through a context-dependent gate.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Canon(nn.Module):
    """x + causal depthwise conv(x) over ``kernel`` positions. Zero-init: starts as identity."""

    def __init__(self, dim: int, kernel: int = 4) -> None:
        super().__init__()
        self.kernel = kernel
        self.weight = nn.Parameter(torch.zeros(dim, 1, kernel))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, C]
        h = F.pad(x.transpose(1, 2), (self.kernel - 1, 0))  # left pad only, so it stays causal
        return x + F.conv1d(h, self.weight.to(x.dtype), groups=x.shape[-1]).transpose(1, 2)


# Fixed multipliers and a Mersenne prime for hashing token-id tuples into a table, so a
# checkpoint always maps the same n-gram to the same row. Reducing mod P after every step
# keeps the products far below the int64 limit.
_MULT = (1_000_003, 998_244_353)
_P = (1 << 31) - 1


def ngram_ids(idx: torch.Tensor, n: int, buckets: int) -> torch.Tensor:
    """Hash of the n tokens ending at each position; positions with < n tokens get row 0."""
    h = idx.long()
    for j in range(1, n):
        prev = F.pad(idx.long(), (j, 0))[:, : idx.shape[1]]
        h = (h * _MULT[j - 1] + prev) % _P
    h = h % (buckets - 1) + 1
    h[:, : n - 1] = 0
    return h


class NgramMemory(nn.Module):
    """Gated read of hashed bigram + trigram embeddings into the residual stream."""

    def __init__(self, d_model: int, buckets: int, dim: int, eps: float) -> None:
        super().__init__()
        self.buckets = buckets
        self.tables = nn.ModuleList(nn.Embedding(buckets, dim) for _ in (2, 3))
        self.key = nn.Linear(2 * dim, d_model, bias=False)
        self.value = nn.Linear(2 * dim, d_model, bias=False)
        self.eps = eps
        self.scale = d_model**-0.5

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        e = torch.cat(
            [t(ngram_ids(idx, n, self.buckets)) for t, n in zip(self.tables, (2, 3), strict=True)],
            dim=-1,
        ).to(x.dtype)
        k = F.rms_norm(self.key(e), (x.shape[-1],), eps=self.eps)
        q = F.rms_norm(x, (x.shape[-1],), eps=self.eps)
        gate = torch.sigmoid((q * k).sum(-1, keepdim=True) * self.scale)  # does this n-gram fit?
        return x + gate * self.value(e)
