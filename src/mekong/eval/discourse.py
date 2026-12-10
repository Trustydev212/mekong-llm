"""Vietnamese discourse test: does the model use the previous sentences?

The minimal-pair test saturates (98%+ even at 10M): a one-word edit is a local spelling cue.
This test needs context. Items are built from held-out documents, with no labels:

- ``next``: given two sentences of context, the real next sentence vs one from another document.
- ``same``: as ``next``, but the distractor comes from the *same* document, at least 3 sentences
  later, so topic words cannot give the answer away (in the spirit of the story-cloze and
  sentence-ordering tasks: Mostafazadeh et al., 2016; Barzilay & Lapata, 2008).
- ``order``: two consecutive sentences in the right order vs swapped.

``next``/``same`` compare candidates by pointwise mutual information with the context,
log p(cand | ctx) - log p(cand), so a short or common sentence gets no free advantage.
``order`` compares the total log-probability of the same tokens in two orders.

Usage:
    python -m mekong.eval.discourse build --tokens data/tokens/val.bin --out discourse.jsonl
    python -m mekong.eval.discourse score --items discourse.jsonl --runs runs/abl/base-s0 ...
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections.abc import Iterable
from pathlib import Path

import torch

from mekong.eval.minimal_pairs import _docs

_SENT = re.compile(r"(?<=[.!?…])\s+")
KINDS = ("next", "same", "order")


def doc_sentences(text: str, min_words: int = 6, max_words: int = 40) -> list[str]:
    """Consecutive sentences of one document. A paragraph break or an unusable sentence ends a run,
    so every returned list is a stretch of truly adjacent sentences (the longest one is kept)."""
    runs: list[list[str]] = [[]]
    for para in text.split("\n"):
        for s in _SENT.split(para.strip()):
            n = len(s.split())
            if min_words <= n <= max_words and not re.search(r"https?://|@", s):
                runs[-1].append(s)
            elif runs[-1]:
                runs.append([])
        if runs[-1]:
            runs.append([])
    return max(runs, key=len)


def build(texts: Iterable[str], n_per_kind: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    docs = [s for s in (doc_sentences(t) for t in texts) if len(s) >= 3]
    rng.shuffle(docs)
    items: list[dict[str, object]] = []
    for kind in KINDS:
        pool = [d for d in docs if len(d) >= (6 if kind == "same" else 3)]
        for k, d in enumerate(pool[:n_per_kind]):
            i = rng.randrange(2, len(d) - 3) if kind == "same" else rng.randrange(2, len(d))
            if kind == "order":
                items.append({"kind": kind, "a": d[i - 1], "b": d[i]})
                continue
            if kind == "same":
                bad = d[rng.randrange(i + 3, len(d))]
            else:
                other = pool[(k + 1 + rng.randrange(len(pool) - 1)) % len(pool)]
                bad = rng.choice(other)
            items.append({"kind": kind, "ctx": " ".join(d[i - 2 : i]), "good": d[i], "bad": bad})
    return items


@torch.no_grad()
def cond_logprob(
    model: torch.nn.Module, prefix: list[int], cand: list[int], device: torch.device
) -> float:
    """Sum of log p over the ``cand`` tokens, given ``prefix`` (which must be non-empty)."""
    x = torch.tensor([prefix + cand], device=device)
    logp = torch.log_softmax(model(x[:, :-1]).float(), -1)
    tgt = x[:, 1:, None]
    return float(logp.gather(-1, tgt)[0, len(prefix) - 1 :].sum())


def score_item(model: torch.nn.Module, tok, item: dict, device: torch.device) -> float:
    """Margin in bits for the right answer (> 0 means the model got it right)."""
    eos = [tok.special_ids["<|eos|>"]]
    enc = tok.encode
    if item["kind"] == "order":
        ab = cond_logprob(model, eos, enc(item["a"]) + enc(" " + item["b"]), device)
        ba = cond_logprob(model, eos, enc(item["b"]) + enc(" " + item["a"]), device)
        return (ab - ba) / math.log(2)
    ctx = eos + enc(item["ctx"])
    pmi = []
    for c in (item["good"], item["bad"]):
        ids = enc(" " + c)
        pmi.append(cond_logprob(model, ctx, ids, device) - cond_logprob(model, eos, ids, device))
    return (pmi[0] - pmi[1]) / math.log(2)


def evaluate(
    model: torch.nn.Module, tok, items: list[dict], device: torch.device
) -> dict[str, float]:
    res: dict[str, list[float]] = {}
    for item in items:
        res.setdefault(str(item["kind"]), []).append(score_item(model, tok, item, device))
    out: dict[str, float] = {}
    for k, v in res.items():
        out[k] = round(sum(m > 0 for m in v) / len(v), 4)
        out[f"{k}:bits"] = round(statistics.median(v), 3)
    return out


def main() -> None:
    from mekong.eval.bpb import load_model
    from mekong.tokenizer.bpe import BPETokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tokens", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--n", type=int, default=1000, help="items per kind")
    b.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--runs", type=Path, nargs="+", required=True)
    for p in (b, s):
        p.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    if args.cmd == "build":
        items = build(_docs(args.tokens, tok), args.n, args.seed)
        with args.out.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(json.dumps({k: sum(i["kind"] == k for i in items) for k in KINDS}))
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = [json.loads(line) for line in args.items.open(encoding="utf-8")]
    for run in args.runs:
        model = load_model(run, device)
        print(json.dumps({"run": run.name, **evaluate(model, tok, items, device)}), flush=True)


if __name__ == "__main__":
    main()
