"""Vietnamese minimal-pair test: does the model prefer a real sentence over a one-edit corruption?

Bits per byte rewards matching the validation distribution, so a data change that teaches a
narrower genre looks bad even if it teaches better Vietnamese. This test asks a different
question, in the style of BLiMP (Warstadt et al., 2020): take a held-out sentence, make one
small edit, and count how often the model gives the original a higher log-probability.

Edits (one per pair, same seed for every model):
- ``tone``: change the tone mark of one syllable (``mà`` -> ``má``). Vietnamese spelling is
  phonemic, so this is the cheapest way to make a near-identical but wrong sentence.
- ``swap``: swap two adjacent words. Tests word order (modifier after noun, etc.).
- ``drop``: strip every tone mark from one syllable *and* one neighbour; checks the model has
  not simply learnt that unmarked text is common.
- ``classifier``: replace a noun classifier with another (``con mèo`` -> ``chiếc mèo``). The
  hardest kind: both versions are made of frequent words, only the pairing is wrong.

Usage:
    python -m mekong.eval.minimal_pairs build --tokens data/tokens/val.bin --out pairs.jsonl
    python -m mekong.eval.minimal_pairs score --pairs pairs.jsonl --runs runs/abl/base-s0 ...
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

# Combining tone marks: huyền, sắc, ngã, hỏi, nặng.
TONES = tuple(chr(c) for c in (0x300, 0x301, 0x303, 0x309, 0x323))
_VOWEL = re.compile(r"[aăâeêioôơuưy]", re.IGNORECASE)
_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"^[^\W\d_]+$")
CLASSIFIERS = (
    "con",
    "cái",
    "chiếc",
    "quyển",
    "cuốn",
    "bức",
    "ngôi",
    "tờ",
    "tấm",
    "quả",
    "trái",
    "cây",
)
KINDS = ("tone", "swap", "drop", "classifier")


def tone_of(syllable: str) -> tuple[str, str]:
    """(syllable without its tone mark, the tone mark or '') in NFC."""
    nfd = unicodedata.normalize("NFD", syllable)
    tone = next((c for c in nfd if c in TONES), "")
    bare = "".join(c for c in nfd if c not in TONES)
    return unicodedata.normalize("NFC", bare), tone


def set_tone(syllable: str, tone: str) -> str:
    """Put ``tone`` on the syllable's main vowel: the last vowel with a hat/horn, else the vowel
    before a final consonant, else the second of two final vowels (modern placement)."""
    bare, _ = tone_of(syllable)
    if not tone:
        return bare
    nfd = unicodedata.normalize("NFD", bare)
    base = [c for c in nfd if not unicodedata.combining(c)]
    marks: list[list[str]] = [[] for _ in base]
    j = -1
    for c in nfd:
        if unicodedata.combining(c):
            marks[j].append(c)
        else:
            j += 1
    vowels = [i for i, c in enumerate(base) if _VOWEL.match(c)]
    # In "gi" and "qu" the i/u belongs to the consonant ("giá", "quá"), unless it is the only vowel.
    if len(vowels) >= 2 and vowels[0] == 1 and "".join(base[:2]).lower() in ("gi", "qu"):
        vowels = vowels[1:]
    if not vowels:
        return bare
    hatted = [i for i in vowels if marks[i]]
    if hatted:
        pos = hatted[-1]  # ă â ê ô ơ ư carry the tone ("người" -> on ơ)
    elif len(vowels) >= 2 and vowels[-1] == len(base) - 1:
        pos = vowels[-2]  # open syllable: "mái", "của"
    else:
        pos = vowels[-1]  # closed syllable: "toán"
    marks[pos].append(tone)
    return unicodedata.normalize(
        "NFC", "".join(b + "".join(m) for b, m in zip(base, marks, strict=True))
    )


def corrupt(sentence: str, kind: str, rng: random.Random) -> str | None:
    """One edit of ``kind``, or None if the sentence offers no place for it."""
    words = sentence.split(" ")
    idx = [i for i, w in enumerate(words) if _WORD.match(w) and _VOWEL.search(w)]
    if kind == "tone" and idx:
        i = rng.choice(idx)
        _, tone = tone_of(words[i])
        new = set_tone(words[i], rng.choice([t for t in ("", *TONES) if t != tone]))
        if new == words[i]:
            return None
        words[i] = new
    elif kind == "swap":
        cand = [
            i
            for i in range(len(words) - 1)
            if words[i] != words[i + 1] and _WORD.match(words[i]) and _WORD.match(words[i + 1])
        ]
        if not cand:
            return None
        i = rng.choice(cand)
        words[i], words[i + 1] = words[i + 1], words[i]
    elif kind == "drop":
        cand = [
            i
            for i in idx
            if i + 1 < len(words)
            and i + 1 in idx
            and (tone_of(words[i])[1] or tone_of(words[i + 1])[1])
        ]
        if not cand:
            return None
        i = rng.choice(cand)
        words[i], words[i + 1] = tone_of(words[i])[0], tone_of(words[i + 1])[0]
    elif kind == "classifier":
        cand = [
            i
            for i in range(len(words) - 1)
            if words[i].lower() in CLASSIFIERS and _WORD.match(words[i + 1])
        ]
        if not cand:
            return None
        i = rng.choice(cand)
        new = rng.choice([c for c in CLASSIFIERS if c != words[i].lower()])
        words[i] = new.capitalize() if words[i][0].isupper() else new
    else:
        return None
    out = " ".join(words)
    return out if out != sentence else None


def sentences(texts: Iterator[str], min_words: int = 8, max_words: int = 30) -> Iterator[str]:
    for text in texts:
        for line in text.split("\n"):
            for s in _SENT.split(line.strip()):
                n = len(s.split())
                if min_words <= n <= max_words and not re.search(r"https?://|@|\d{4,}", s):
                    yield s


def build(texts: Iterator[str], n_per_kind: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    pool = list(dict.fromkeys(sentences(texts)))
    rng.shuffle(pool)
    pairs: list[dict[str, str]] = []
    for kind in KINDS:
        got = 0
        for s in pool:
            bad = corrupt(s, kind, rng)
            if bad is not None:
                pairs.append({"kind": kind, "good": s, "bad": bad})
                got += 1
                if got == n_per_kind:
                    break
    return pairs


@torch.no_grad()
def logprob(model: torch.nn.Module, ids: list[list[int]], device: torch.device) -> list[float]:
    """Total log-probability of each sequence (first token is the context, not scored)."""
    out = []
    for seq in ids:
        x = torch.tensor([seq], device=device)
        logits = model(x[:, :-1]).float()
        lp = torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None]).sum()
        out.append(float(lp))
    return out


def accuracy(
    model: torch.nn.Module, tok, pairs: list[dict[str, str]], device: torch.device
) -> dict[str, float]:
    eos = tok.special_ids["<|eos|>"]
    good = logprob(model, [[eos, *tok.encode(p["good"])] for p in pairs], device)
    bad = logprob(model, [[eos, *tok.encode(p["bad"])] for p in pairs], device)
    # Accuracy saturates near 100% even for a 10M model, so also report the median margin in
    # bits (how much more likely the real sentence is), which keeps separating models.
    res: dict[str, list[float]] = {}
    for p, g, b in zip(pairs, good, bad, strict=True):
        res.setdefault(p["kind"], []).append((g - b) / math.log(2))
    acc: dict[str, float] = {}
    for k, v in res.items():
        acc[k] = round(sum(m > 0 for m in v) / len(v), 4)
        acc[f"{k}:bits"] = round(statistics.median(v), 3)
    acc["all"] = round(sum(m > 0 for v in res.values() for m in v) / len(pairs), 4)
    return acc


def _docs(tokens: Path, tok) -> Iterator[str]:
    arr = np.memmap(tokens, dtype=np.uint16, mode="r")
    ends = np.flatnonzero(arr == tok.special_ids["<|eos|>"])
    starts = np.concatenate([[0], ends[:-1] + 1])
    for s, e in zip(starts, ends, strict=True):
        yield tok.decode(arr[s:e].tolist())


def main() -> None:
    from mekong.eval.bpb import load_model
    from mekong.tokenizer.bpe import BPETokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tokens", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--n", type=int, default=1000, help="pairs per edit kind")
    b.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--pairs", type=Path, required=True)
    s.add_argument("--runs", type=Path, nargs="+", required=True)
    for p in (b, s):
        p.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    if args.cmd == "build":
        pairs = build(_docs(args.tokens, tok), args.n, args.seed)
        with args.out.open("w", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
        print(json.dumps({"pairs": len(pairs)}))
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = [json.loads(line) for line in args.pairs.open(encoding="utf-8")]
    for run in args.runs:
        model = load_model(run, device)
        print(json.dumps({"run": run.name, **accuracy(model, tok, pairs, device)}), flush=True)


if __name__ == "__main__":
    main()
