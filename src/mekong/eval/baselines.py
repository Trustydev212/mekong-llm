"""Count-based baselines: how good is "predict from token frequencies" alone?

A trained transformer must beat these on the same validation tokens, otherwise it
has learned nothing beyond counting. Both use add-alpha smoothing so unseen
tokens and pairs get a small probability instead of zero.

Usage:
    python -m mekong.eval.baselines --data data/tokens --tokenizer tokenizer/mekong-bpe-8k.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from mekong.tokenizer.bpe import BPETokenizer

CHUNK = 1 << 24


def unigram_counts(tokens: np.ndarray, vocab: int) -> np.ndarray:
    counts = np.zeros(vocab, dtype=np.int64)
    for s in range(0, len(tokens), CHUNK):
        counts += np.bincount(tokens[s : s + CHUNK], minlength=vocab)
    return counts


def bigram_counts(tokens: np.ndarray, vocab: int) -> np.ndarray:
    """counts[prev * vocab + next]; chunks overlap by one token so no pair is lost."""
    counts = np.zeros(vocab * vocab, dtype=np.int64)
    for s in range(0, len(tokens) - 1, CHUNK):
        a = tokens[s : s + CHUNK + 1].astype(np.int64)
        counts += np.bincount(a[:-1] * vocab + a[1:], minlength=vocab * vocab)
    return counts


def unigram_loss(train: np.ndarray, val: np.ndarray, vocab: int, alpha: float = 0.1) -> float:
    c = unigram_counts(train, vocab) + alpha
    logp = np.log(c / c.sum())
    return float(-logp[val[1:]].mean())


def bigram_loss(train: np.ndarray, val: np.ndarray, vocab: int, alpha: float = 0.1) -> float:
    pair = bigram_counts(train, vocab).reshape(vocab, vocab).astype(np.float64) + alpha
    prev, nxt = val[:-1].astype(np.int64), val[1:].astype(np.int64)
    p = pair[prev, nxt] / pair.sum(axis=1)[prev]
    return float(-np.log(p).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/tokens"))
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    train = np.memmap(args.data / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(args.data / "val.bin", dtype=np.uint16, mode="r")
    lengths = np.array([len(tok.token_bytes(i)) for i in range(tok.vocab_size)])
    bpt = float(lengths[val].mean())
    out = {}
    for name, fn in (("unigram", unigram_loss), ("bigram", bigram_loss)):
        loss = fn(train, val, tok.vocab_size)
        out[name] = {"val_loss": round(loss, 4), "val_bpb": round(loss / math.log(2) / bpt, 4)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
