"""Exact and near-duplicate removal (MinHash + LSH), written from scratch.

Idea in one paragraph: cut each document into overlapping 5-word shingles. Two
documents are near-duplicates when their shingle sets overlap a lot (Jaccard
similarity). Comparing every pair is too slow, so each document gets a short
"fingerprint" (MinHash signature): for 112 random hash functions keep the
smallest hash of any shingle. Two signatures agree at one position with
probability equal to the Jaccard similarity. LSH then splits the signature into
14 bands of 8 values; documents sharing any whole band land in the same bucket
and are treated as duplicates. With these settings a pair at ~75% similarity is
caught most of the time, while pairs below ~50% are almost never merged
(the same parameters as FineWeb).
"""

from __future__ import annotations

import hashlib
import re
import zlib
from collections.abc import Iterable

import numpy as np

_PRIME = (1 << 31) - 1  # Mersenne prime; keeps a*h+b inside uint64 without overflow
_SPACE = re.compile(r"\s+")


def exact_key(text: str) -> str:
    """Hash of the text after lowercasing and collapsing whitespace."""
    return hashlib.sha1(_SPACE.sub(" ", text.lower()).strip().encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 5) -> set[str]:
    words = text.lower().split()
    if len(words) <= n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


class MinHasher:
    def __init__(self, num_perm: int = 112, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _PRIME, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _PRIME, size=num_perm, dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        """MinHash signature (uint32, one value per permutation)."""
        h = np.fromiter(
            (zlib.crc32(s.encode("utf-8")) & 0x7FFFFFFF for s in shingles(text)),
            dtype=np.uint64,
        )
        perm = (h[:, None] * self.a[None, :] + self.b[None, :]) % _PRIME
        return perm.min(axis=0).astype(np.uint32)


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]  # path halving
        i = parent[i]
    return i


def lsh_duplicates(signatures: np.ndarray, bands: int = 14, rows: int = 8) -> list[bool]:
    """Mark documents whose signature shares a band with an earlier document.

    Returns ``is_dup[i]``: True when doc ``i`` belongs to a cluster whose first
    (lowest-index) member is another document. The first member is kept.
    """
    n, k = signatures.shape
    if bands * rows != k:
        raise ValueError(f"bands*rows must equal signature length ({bands}*{rows} != {k})")
    parent = list(range(n))
    for b in range(bands):
        seen: dict[bytes, int] = {}
        block = signatures[:, b * rows : (b + 1) * rows]
        for i in range(n):
            key = block[i].tobytes()
            j = seen.setdefault(key, i)
            if j != i:
                ri, rj = _find(parent, i), _find(parent, j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)  # root = smallest index
    return [_find(parent, i) != i for i in range(n)]


def near_duplicate_flags(texts: Iterable[str], seed: int = 0) -> list[bool]:
    hasher = MinHasher(seed=seed)
    rows = [hasher.signature(t) for t in texts]
    sigs = np.stack(rows) if rows else np.zeros((0, 112), np.uint32)
    return lsh_duplicates(sigs)
