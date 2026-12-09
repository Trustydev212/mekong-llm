"""Zero-shot multiple-choice scoring by log-likelihood, for base models with our own tokenizer.

Each item is ``{"id", "ctx", "options": [...], "answer": i}``. The model reads ``ctx``, and each
option is scored by the log-probability of its tokens given ``ctx`` (lm-eval-harness, Gao et al.).
Loaders put the joining space at the start of each option (" Hà Nội"), as lm-eval does.

Two accuracies, as in lm-eval-harness:
- ``acc``: highest total log-probability. Biased toward short options.
- ``acc_norm``: highest log-probability per UTF-8 byte of the option. Removes the length bias.

Chance differs per benchmark (50% for 2 options, 25% for 4), so ``chance`` is reported too.
Benchmarks are converted to this item format by small loaders (see ``mekong.eval.benchmarks``).

Usage:
    python -m mekong.eval.multiple_choice --items data/eval/xcopa-vi.jsonl --runs runs/s1/m91 ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mekong.eval.discourse import cond_logprob


def option_scores(
    model: torch.nn.Module, tok, ctx: str, options: list[str], device: torch.device
) -> list[tuple[float, float]]:
    """(total log-prob, log-prob per byte) of each option given ``ctx``."""
    prefix = [tok.special_ids["<|eos|>"], *tok.encode(ctx)]
    out = []
    for opt in options:
        ids = tok.encode(opt)
        lp = cond_logprob(model, prefix, ids, device)
        out.append((lp, lp / max(1, len(opt.encode("utf-8")))))
    return out


def evaluate(
    model: torch.nn.Module, tok, items: list[dict], device: torch.device
) -> dict[str, float]:
    acc = acc_norm = chance = 0.0
    for it in items:
        scores = option_scores(model, tok, it["ctx"], it["options"], device)
        acc += max(range(len(scores)), key=lambda i: scores[i][0]) == it["answer"]
        acc_norm += max(range(len(scores)), key=lambda i: scores[i][1]) == it["answer"]
        chance += 1 / len(it["options"])
    n = len(items)
    return {
        "n": n,
        "acc": round(acc / n, 4),
        "acc_norm": round(acc_norm / n, 4),
        "chance": round(chance / n, 4),
    }


def main() -> None:
    from mekong.eval.bpb import load_model
    from mekong.tokenizer.bpe import BPETokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    ap.add_argument("--limit", type=int, default=0, help="first N items per benchmark (0 = all)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer.load(args.tokenizer)
    benches = {}
    for path in args.items:
        items = [json.loads(line) for line in path.open(encoding="utf-8")]
        benches[path.stem] = items[: args.limit] if args.limit else items
    for run in args.runs:
        model = load_model(run, device)
        for name, items in benches.items():
            print(
                json.dumps({"run": run.name, "bench": name, **evaluate(model, tok, items, device)}),
                flush=True,
            )


if __name__ == "__main__":
    main()
