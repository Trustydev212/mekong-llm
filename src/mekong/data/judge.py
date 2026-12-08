"""Label documents with an LLM judge: FineWeb-Edu 0-5 educational value, or the rubrics in
mekong.data.rubrics (writing quality, information, topic).

The score is the expected value of the judge's next-token distribution over the digits
0-5, read in one forward pass (no sampling), so labels are deterministic and graded.
Needs `transformers` (not a core dependency).

Usage:
    python -m mekong.data.judge --data data/clean/train --n 3000 --out data/quality/labels.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

import torch

from mekong.data.download import read_shards
from mekong.data.rubrics import EDU, RUBRICS

# transformers may fetch optimized kernels from the Hub; they need triton, which Windows lacks,
# and plain PyTorch attention is fast enough for scoring.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

JUDGE = "Qwen/Qwen3-4B-Instruct-2507"
MAX_CHARS = 2000

RUBRIC = EDU  # the FineWeb-Edu prompt, kept under its old name


def sample_docs(data: Path, n: int, seed: int) -> list[dict[str, object]]:
    """Deterministic sample: the n documents with the smallest sha1(seed:id)."""
    keyed = [(hashlib.sha1(f"{seed}:{d['id']}".encode()).hexdigest(), d) for d in read_shards(data)]
    keyed.sort(key=lambda kv: kv[0])
    return [d for _, d in keyed[:n]]


def sample_token_docs(tokens: Path, tok_path: Path, n: int, seed: int) -> list[dict[str, object]]:
    """Deterministic sample of n documents (EOS-separated spans) from a packed token file."""
    import numpy as np

    from mekong.data.pack import DTYPE
    from mekong.tokenizer.bpe import BPETokenizer

    tok = BPETokenizer.load(tok_path)
    arr = np.memmap(tokens, dtype=DTYPE, mode="r")
    ends = np.flatnonzero(arr == tok.special_ids["<|eos|>"])
    starts = np.concatenate([[0], ends[:-1] + 1])
    picks = np.sort(np.random.default_rng(seed).choice(len(ends), size=n, replace=False))
    return [
        {
            "id": f"doc:{i}",
            "source": "unknown",
            "text": tok.decode(arr[starts[i] : ends[i]].tolist()),
        }
        for i in picks
    ]


def batched(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def judge_scores(texts: list[str], batch_size: int = 8) -> list[float]:
    """Educational-value scores (0-5) for ``texts``."""
    return [float(r["edu"]) for part in iter_labels(texts, ["edu"], batch_size) for r in part]


def iter_labels(
    texts: list[str], rubrics: list[str], batch_size: int = 8
) -> Iterator[list[dict[str, float | str]]]:
    """Labels batch by batch (one dict per text), so long runs can save and report as they go.

    Numeric rubrics give the expected value of the answer digit; ``topic`` gives the most
    likely letter and its probability (``topic_p``).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(JUDGE)
    tok.padding_side = "left"  # last position = first answer token for every row
    model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map="cuda")
    ids = {r: [tok.convert_tokens_to_ids(c) for c in RUBRICS[r].choices] for r in rubrics}
    for batch in batched(texts, batch_size):
        rows: list[dict[str, float | str]] = [{} for _ in batch]
        for name in rubrics:
            rubric = RUBRICS[name]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": rubric.prompt.format(text=t[:MAX_CHARS])}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for t in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            # logits_to_keep=1: only the last position, not a [B, T, 151k] tensor
            with torch.inference_mode():  # inside the loop: a generator outlives a decorator
                out = model(**enc, use_cache=False, logits_to_keep=1)
            probs = out.logits[:, -1, ids[name]].float().softmax(-1).cpu()
            for row, p in zip(rows, probs, strict=True):
                if rubric.numeric:
                    row[name] = round(float(p @ torch.arange(len(p), dtype=torch.float32)), 4)
                else:
                    k = int(p.argmax())
                    row[name], row[f"{name}_p"] = rubric.choices[k], round(float(p[k]), 3)
        yield rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/clean/train"))
    ap.add_argument("--tokens", type=Path, default=None, help="sample from a packed train.bin")
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/quality/labels.jsonl"))
    ap.add_argument("--rubrics", nargs="+", choices=sorted(RUBRICS), default=["edu"])
    args = ap.parse_args()
    # A plain edu run keeps the original "score" field, which mekong.data.quality reads.
    key = {"edu": "score"} if args.rubrics == ["edu"] else {}
    if args.tokens:
        docs = sample_token_docs(args.tokens, args.tokenizer, args.n, args.seed)
    else:
        docs = sample_docs(args.data, args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():  # resume: keep what an interrupted run already labelled
        done = {json.loads(line)["id"] for line in args.out.open(encoding="utf-8")}
    todo = [d for d in docs if d["id"] not in done]
    print(f"{len(done)} already labelled, {len(todo)} to go", flush=True)
    start, n_done = time.time(), 0
    labels = iter_labels([str(d["text"]) for d in todo], args.rubrics)
    with args.out.open("a", encoding="utf-8") as f:
        for i, (batch, rows) in enumerate(zip(batched(todo, 8), labels, strict=True)):
            for d, lab in zip(batch, rows, strict=True):
                row = {"id": d["id"], "source": d["source"]}
                row |= {key.get(k, k): v for k, v in lab.items()}
                row["text"] = d["text"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n_done += len(batch)
            if i % 10 == 0:
                rate = n_done / (time.time() - start)
                eta = (len(todo) - n_done) / rate / 60
                shown = " ".join(f"{k}={v}" for k, v in rows[0].items() if not k.endswith("_p"))
                snippet = " ".join(str(batch[0]["text"]).split())[:60]
                print(
                    f"{len(done) + n_done:>6}/{len(docs)}  {rate:4.1f} docs/s  ETA {eta:5.0f} min"
                    f" | {shown} <- {snippet}",
                    flush=True,
                )
    print(f"labelled {len(done) + n_done} docs -> {args.out}")


if __name__ == "__main__":
    main()
