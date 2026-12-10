"""Automatic error metrics for grounded answers: cheap, judge-free, run after every change.

For rows with ``passage``, ``reference`` and ``answer`` (as written by ``sft_answers``):
- num_halluc: the answer contains a number that does not occur in the passage
  (rate over answers that contain any number).
- name_halluc: the answer contains a capitalised name (not sentence-initial) that does
  not occur in the passage (rate over answers that contain any such name).
- loop: some 4-word sequence appears 3+ times in the answer.
- coverage: share of the reference's content syllables that also appear in the answer.
- words: mean answer length in words.

Usage:
    python -m mekong.eval.error_metrics runs/sft/judged-v1.jsonl [more.jsonl ...]
If rows carry a judge ``score``, the mean score with and without each error is printed,
which checks that the metric tracks what the judge cares about.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"\w+", re.UNICODE)
_EDGE = "\"'“”‘’()[]{}*,;:!?…–-"
# Function words that say nothing about whether the answer covers the reference.
_STOP = frozenset(
    {
        "và",
        "là",
        "của",
        "có",
        "cho",
        "các",
        "những",
        "được",
        "trong",
        "với",
        "một",
        "này",
        "đó",
        "không",
        "thì",
        "để",
        "từ",
        "khi",
        "đã",
        "cũng",
        "như",
        "theo",
        "về",
        "tại",
        "vào",
        "ra",
        "lại",
        "nên",
        "nhưng",
        "hay",
        "hoặc",
        "mà",
        "rằng",
        "do",
        "bởi",
        "đến",
        "trên",
        "dưới",
        "sau",
        "trước",
    }
)


def _norm_num(s: str) -> str:
    return s.replace(".", "").replace(",", "")


def numbers(text: str) -> set[str]:
    return {_norm_num(m) for m in _NUM.findall(text)}


def names(text: str) -> set[str]:
    """Runs of capitalised words (e.g. "Hán Cảnh Đế") that do not start a sentence/line."""
    out: set[str] = set()
    for line in text.splitlines():
        run: list[str] = []
        sentence_start = True
        for tok in line.split():
            word = tok.strip(_EDGE).rstrip(".")
            cap = bool(word) and word[0].isupper()
            if cap and not sentence_start:
                run.append(word)
            elif run:
                out.add(" ".join(run))
                run = []
            # Next word starts a sentence after . ! ? : or a bare list marker.
            sentence_start = tok.endswith((".", "!", "?", ":")) or not word
        if run:
            out.add(" ".join(run))
    return out


def has_loop(text: str, n: int = 4, times: int = 3) -> bool:
    w = text.lower().split()
    grams = Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return any(c >= times for c in grams.values())


def coverage(answer: str, reference: str) -> float:
    ref = {w for w in _WORD.findall(reference.lower()) if w not in _STOP and len(w) > 1}
    ans = set(_WORD.findall(answer.lower()))
    return len(ref & ans) / len(ref) if ref else 1.0


def row_errors(row: dict) -> dict:
    passage, answer = row["passage"], row["answer"]
    nums, ents = numbers(answer), names(answer)
    passage_nums, passage_low = numbers(passage), passage.lower()
    return {
        "has_num": bool(nums),
        "num_halluc": bool(nums - passage_nums),
        "has_name": bool(ents),
        "name_halluc": any(e.lower() not in passage_low for e in ents),
        "loop": has_loop(answer),
        "coverage": coverage(answer, row["reference"]),
        "words": len(answer.split()),
    }


def summarize(rows: list[dict]) -> dict:
    errs = [row_errors(r) for r in rows]
    with_num = [e for e in errs if e["has_num"]]
    with_name = [e for e in errs if e["has_name"]]
    n = len(errs)
    return {
        "n": n,
        "num_halluc": sum(e["num_halluc"] for e in with_num) / max(len(with_num), 1),
        "name_halluc": sum(e["name_halluc"] for e in with_name) / max(len(with_name), 1),
        "loop": sum(e["loop"] for e in errs) / n,
        "coverage": sum(e["coverage"] for e in errs) / n,
        "words": sum(e["words"] for e in errs) / n,
    }


def judge_link(rows: list[dict]) -> dict[str, tuple[float, float]]:
    """Mean judge score of answers with vs without each binary error."""
    out = {}
    scored = [(row_errors(r), r["score"]) for r in rows if r.get("score") is not None]
    for key in ("num_halluc", "name_halluc", "loop"):
        yes = [s for e, s in scored if e[key]]
        no = [s for e, s in scored if not e[key]]
        if yes and no:
            out[key] = (sum(yes) / len(yes), sum(no) / len(no))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    by_run: dict[str, list[dict]] = defaultdict(list)
    for f in args.files:
        for line in f.open(encoding="utf-8"):
            row = json.loads(line)
            by_run[row.get("run", f.stem)].append(row)
    print(f"{'run':<8}{'n':>5}{'bịa số':>9}{'bịa tên':>9}{'lặp':>7}{'phủ ý':>8}{'số từ':>8}")
    for run, rows in by_run.items():
        s = summarize(rows)
        print(
            f"{run:<8}{s['n']:>5}{s['num_halluc']:>9.0%}{s['name_halluc']:>9.0%}"
            f"{s['loop']:>7.0%}{s['coverage']:>8.0%}{s['words']:>8.0f}"
        )
        for key, (yes, no) in judge_link(rows).items():
            print(f"    điểm thầy khi {key}: có lỗi {yes:.2f} / không lỗi {no:.2f}")


if __name__ == "__main__":
    main()
