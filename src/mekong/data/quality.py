"""A cheap quality scorer: hashed word n-grams -> linear regression onto judge scores.

Each document becomes a bag of hashed word unigrams and bigrams (2^20 buckets), weighted
1/sqrt(count of features) so long documents do not get larger scores just for length.
A single weight per bucket plus a bias is fit with Adam on mean squared error.
This is the same family as the fastText filters used for DCLM, small enough to score
millions of documents on CPU.

Usage:
    python -m mekong.data.quality --labels data/quality/labels.jsonl --out data/quality/scorer.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import zlib
from pathlib import Path

import regex
import torch
from torch import nn

BUCKETS = 1 << 20
_WORD = regex.compile(r"[\p{L}\p{M}\p{N}]+")


def features(text: str) -> list[int]:
    words = _WORD.findall(text.lower())
    grams = words + [f"{a} {b}" for a, b in itertools.pairwise(words)]
    return [zlib.crc32(g.encode("utf-8")) % BUCKETS for g in grams]


class Scorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weights = nn.EmbeddingBag(BUCKETS, 1, mode="sum")
        nn.init.zeros_(self.weights.weight)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, feats: list[list[int]]) -> torch.Tensor:
        flat = torch.tensor([f for fs in feats for f in fs] or [0], dtype=torch.long)
        offsets = torch.tensor([0] + [len(fs) for fs in feats[:-1]], dtype=torch.long).cumsum(0)
        per = torch.tensor(
            [1 / math.sqrt(max(1, len(fs))) for fs in feats for _ in fs] or [0.0],
            dtype=torch.float32,
        )
        return self.weights(flat, offsets, per_sample_weights=per).squeeze(-1) + self.bias

    @torch.no_grad()
    def score(self, texts: list[str]) -> list[float]:
        return self([features(t) for t in texts]).tolist()


def fit(
    texts: list[str], targets: list[float], epochs: int = 10, lr: float = 0.005, seed: int = 0
) -> Scorer:
    """Mean-squared-error fit with Adam.

    lr matters a lot: Adam gives every feature a similar step size, so at lr 0.05 rare
    n-grams get large, noisy weights. On 3,000 held-out judge labels, Spearman was 0.64 at
    lr 0.05 / 30 epochs and 0.74 at lr 0.005 / 10 epochs (0.57 vs 0.76 with 27,000 training
    labels).
    """
    torch.manual_seed(seed)
    model = Scorer()
    model.bias.data.fill_(sum(targets) / len(targets))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    feats = [features(t) for t in texts]
    y = torch.tensor(targets, dtype=torch.float32)
    order = list(range(len(texts)))
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(order)
        for i in range(0, len(order), 64):
            idx = order[i : i + 64]
            loss = (model([feats[j] for j in idx]) - y[idx]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def _ranks(x: list[float]) -> torch.Tensor:
    """Ranks with ties sharing their average rank."""
    t = torch.tensor(x, dtype=torch.float64)
    sorted_vals, order = t.sort()
    r = torch.empty_like(t)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        r[order[i : j + 1]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _ranks(a), _ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, default=Path("data/quality/labels.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/quality/scorer.pt"))
    ap.add_argument("--holdout", type=float, default=0.2)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.labels.open(encoding="utf-8")]
    cut = int(len(rows) * (1 - args.holdout))
    train, test = rows[:cut], rows[cut:]  # rows are already in hash order (random)
    model = fit([r["text"] for r in train], [r["score"] for r in train])
    pred = model.score([r["text"] for r in test])
    gold = [r["score"] for r in test]
    report = {
        "train": len(train),
        "test": len(test),
        "spearman": round(spearman(pred, gold), 4),
        "acc_ge3": round(
            sum((p >= 3) == (g >= 3) for p, g in zip(pred, gold, strict=True)) / len(gold), 4
        ),
        "share_ge3_gold": round(sum(g >= 3 for g in gold) / len(gold), 4),
    }
    torch.save(model.state_dict(), args.out)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
