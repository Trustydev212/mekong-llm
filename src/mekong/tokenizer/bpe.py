"""Byte-level BPE tokenizer, written from scratch.

How it works, in short:
- Pre-tokenize: a regex cuts text into pieces (a word with its leading space, one
  digit, a run of punctuation, whitespace). Merges never cross piece boundaries.
- Every piece starts as its UTF-8 bytes (ids 0-255), so any text can be encoded.
- Training repeatedly finds the most frequent adjacent pair of ids across all
  pieces and gives it a new id. 8,192 - 256 - 3 merges -> an 8,192-token vocabulary.
- Encoding replays the learned merges in the order they were learned.

Vietnamese details: text is NFC-normalized first, and combining marks (\\p{M}) count
as letters, so a syllable is never split at a diacritic even if NFD slips through.
Digits are split one by one, which helps small models with numbers.
"""

from __future__ import annotations

import heapq
import json
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path

import regex

PATTERN = (
    r"[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+"  # a word, optionally with one leading space/punct
    r"|\p{N}"  # one digit
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"  # punctuation run
    r"|\s*[\r\n]+"  # line breaks
    r"|\s+(?!\S)|\s+"  # other whitespace
)
_PAT = regex.compile(PATTERN)
SPECIALS = ("<|bos|>", "<|eos|>", "<|pad|>")
_CACHE_LIMIT = 500_000


def pretokenize(text: str) -> list[str]:
    return _PAT.findall(unicodedata.normalize("NFC", text))


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` in ``ids`` with ``new_id``."""
    out: list[int] = []
    i, n = 0, len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]], specials: Iterable[str] = SPECIALS) -> None:
        self.merges = [(int(a), int(b)) for a, b in merges]
        self.ranks: dict[tuple[int, int], int] = {p: i for i, p in enumerate(self.merges)}
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.special_ids = {s: len(self.vocab) + i for i, s in enumerate(specials)}
        self._special_by_id = {i: s for s, i in self.special_ids.items()}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_ids)

    def token_bytes(self, token_id: int) -> bytes:
        if token_id in self._special_by_id:
            return self._special_by_id[token_id].encode("utf-8")
        return self.vocab[token_id]

    def _encode_piece(self, piece: str) -> list[int]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            # The pair learned earliest (lowest rank) is merged first, as in training.
            rank, pair = min((self.ranks.get(p, 1 << 30), p) for p in pairwise(ids))
            if rank == 1 << 30:
                break
            ids = _merge(ids, pair, 256 + rank)
        if len(self._cache) < _CACHE_LIMIT:
            self._cache[piece] = ids
        return ids

    def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> list[int]:
        out = [self.special_ids["<|bos|>"]] if bos else []
        for piece in pretokenize(text):
            out.extend(self._encode_piece(piece))
        if eos:
            out.append(self.special_ids["<|eos|>"])
        return out

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        data = {
            "version": 1,
            "pattern": PATTERN,
            "specials": list(self.special_ids),
            "merges": [list(m) for m in self.merges],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["pattern"] != PATTERN:
            raise ValueError("tokenizer was trained with a different pre-tokenization pattern")
        return cls([(a, b) for a, b in data["merges"]], data["specials"])


def train_bpe(
    texts: Iterable[str], vocab_size: int, specials: Iterable[str] = SPECIALS
) -> BPETokenizer:
    """Learn merges until the vocabulary (bytes + merges + specials) reaches ``vocab_size``.

    Work is done once per unique piece (weighted by its count), and after each merge
    only the pieces that contain the merged pair are updated. A max-heap with lazy
    deletion finds the most frequent pair; ties go to the smallest pair, so training
    is deterministic.
    """
    specials = tuple(specials)
    n_merges = vocab_size - 256 - len(specials)
    if n_merges < 0:
        raise ValueError("vocab_size too small")

    piece_counts: Counter[str] = Counter()
    for text in texts:
        piece_counts.update(pretokenize(text))
    words = [list(p.encode("utf-8")) for p in piece_counts]
    freqs = list(piece_counts.values())

    pair_counts: Counter[tuple[int, int]] = Counter()
    where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, ids in enumerate(words):
        for p in pairwise(ids):
            pair_counts[p] += freqs[wi]
            where[p].add(wi)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    while len(merges) < n_merges and heap:
        neg, pair = heapq.heappop(heap)
        count = pair_counts.get(pair, 0)
        if count <= 0:
            continue
        if -neg != count:  # stale entry: count changed since it was pushed
            heapq.heappush(heap, (-count, pair))
            continue
        new_id = 256 + len(merges)
        merges.append(pair)
        touched: set[tuple[int, int]] = set()
        for wi in where.pop(pair):
            ids, f = words[wi], freqs[wi]
            for p in pairwise(ids):
                pair_counts[p] -= f
            new_ids = _merge(ids, pair, new_id)
            for p in pairwise(new_ids):
                pair_counts[p] += f
                where[p].add(wi)
                touched.add(p)
            words[wi] = new_ids
        pair_counts.pop(pair, None)
        for p in touched:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
    return BPETokenizer(merges, specials)
