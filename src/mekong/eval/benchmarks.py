"""Download Vietnamese benchmarks and convert them to multiple-choice items for ``multiple_choice``.

Prompts are plain Vietnamese text, and every option is scored as text, not as a letter.
Base models below about 1B cannot map "A/B/C/D" to an answer, so letter scoring sits at chance
whatever the model knows.

Benchmarks (Hugging Face source, items, licence):
- belebele: facebook/belebele vie_Latn. Reading, human-translated. 900, CC-BY-SA-4.0.
- hellaswag: alexandrainst/m_hellaswag vi val. Commonsense, machine-translated. 9,162, CC-BY-NC-4.0.
- include: CohereLabs/include-base-44 Vietnamese test. Native exam questions. 550 items, Apache-2.0.
- xcopa: cambridgeltl/xcopa vi test. Cause and effect. 500 items, CC-BY-4.0.

Evaluation use only, never redistributed. Files go to ``data/eval/`` (ignored by git).

Usage:
    python -m mekong.eval.benchmarks --out data/eval
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from pathlib import Path

SOURCES = {
    "belebele": ("facebook/belebele", "data/vie_Latn.jsonl"),
    "hellaswag": ("alexandrainst/m_hellaswag", "data/vi/val.jsonl"),
    "include": ("CohereLabs/include-base-44", "Vietnamese/test-00000-of-00001.parquet"),
    "xcopa": ("cambridgeltl/xcopa", "vi/test-00000-of-00001.parquet"),
}


def _hs_clean(text: str) -> str:
    """WikiHow markup cleanup, as in lm-eval-harness's HellaSwag preprocessing."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ").strip()


def belebele(row: dict) -> dict:
    ctx = f"{row['flores_passage'].strip()}\nCâu hỏi: {row['question'].strip()}\nTrả lời:"
    opts = [" " + row[f"mc_answer{i}"].strip() for i in range(1, 5)]
    return {"ctx": ctx, "options": opts, "answer": int(row["correct_answer_num"]) - 1}


def hellaswag(row: dict) -> dict:
    ctx = row["ctx_a"] + " " + row["ctx_b"].capitalize()
    ctx = _hs_clean(row["activity_label"] + ": " + ctx)
    return {
        "ctx": ctx,
        "options": [" " + _hs_clean(e) for e in row["endings"]],
        "answer": int(row["label"]),
    }


def include(row: dict) -> dict:
    opts = [" " + str(row[f"option_{c}"]).strip() for c in "abcd"]
    return {
        "ctx": f"Câu hỏi: {row['question'].strip()}\nTrả lời:",
        "options": opts,
        "answer": int(row["answer"]),
    }


def xcopa(row: dict) -> dict:
    link = " bởi vì" if row["question"] == "cause" else " vì vậy"
    ctx = row["premise"].strip().rstrip(".") + link

    def lower_first(s: str) -> str:
        s = s.strip()
        return " " + s[:1].lower() + s[1:]

    return {
        "ctx": ctx,
        "options": [lower_first(row["choice1"]), lower_first(row["choice2"])],
        "answer": int(row["label"]),
    }


CONVERT = {"belebele": belebele, "hellaswag": hellaswag, "include": include, "xcopa": xcopa}


def _rows(path: Path) -> Iterator[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        yield from pq.read_table(path).to_pylist()
    else:
        with path.open(encoding="utf-8") as f:
            yield from (json.loads(line) for line in f if line.strip())


def main() -> None:
    from huggingface_hub import hf_hub_download

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/eval"))
    ap.add_argument("--only", nargs="*", default=list(SOURCES))
    args = ap.parse_args()
    raw = args.out / "raw"
    for name in args.only:
        repo, file = SOURCES[name]
        path = Path(hf_hub_download(repo, file, repo_type="dataset", local_dir=raw))
        items = [{"id": f"{name}-{i}", **CONVERT[name](r)} for i, r in enumerate(_rows(path))]
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(json.dumps({"bench": name, "items": len(items)}))


if __name__ == "__main__":
    main()
