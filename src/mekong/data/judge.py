"""Label documents with an LLM judge on a 0-5 educational-value scale (FineWeb-Edu style).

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
from collections.abc import Iterator
from pathlib import Path

import torch

from mekong.data.download import read_shards

# transformers may fetch optimized kernels from the Hub; they need triton, which Windows lacks,
# and plain PyTorch attention is fast enough for scoring.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

JUDGE = "Qwen/Qwen3-4B-Instruct-2507"
MAX_CHARS = 2000

RUBRIC = """Below is an extract from a Vietnamese web page. Evaluate whether it has high \
educational value and could be useful in an educational setting, using this additive \
5-point scoring system. Points accumulate for each satisfied criterion:

- Add 1 point if the extract provides some basic information relevant to educational \
topics, even if it includes some irrelevant or non-academic content like advertisements.
- Add another point if it addresses certain elements pertinent to education but does not \
align closely with educational standards; it may mix educational content with \
non-educational material or present information in a disorganized way.
- Award a third point if it is appropriate for educational use and introduces key concepts \
relevant to school curricula; it is coherent, though it may not be comprehensive.
- Grant a fourth point if it is highly relevant and beneficial for educational purposes, \
with a clear and consistent writing style, similar to a chapter from a textbook or a tutorial.
- Bestow a fifth point if it is outstanding in its educational value, perfectly suited for \
teaching, with detailed reasoning and no non-educational content.

Score 0 if none of the criteria apply (spam, ads, navigation text, very short or broken text).

The extract:
<extract>
{text}
</extract>

Reply with a single digit from 0 to 5 and nothing else."""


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


@torch.no_grad()
def judge_scores(texts: list[str], batch_size: int = 8) -> list[float]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(JUDGE)
    tok.padding_side = "left"  # last position = first answer token for every row
    model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map="cuda")
    digit_ids = [tok.convert_tokens_to_ids(str(d)) for d in range(6)]
    values = torch.arange(6, dtype=torch.float32)
    scores: list[float] = []
    for batch in batched(texts, batch_size):
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": RUBRIC.format(text=t[:MAX_CHARS])}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for t in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        # logits_to_keep=1: only the last position, not a [B, T, 151k] tensor
        logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, digit_ids].float()
        probs = logits.softmax(-1).cpu()
        scores.extend((probs @ values).tolist())
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/clean/train"))
    ap.add_argument("--tokens", type=Path, default=None, help="sample from a packed train.bin")
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/quality/labels.jsonl"))
    args = ap.parse_args()
    if args.tokens:
        docs = sample_token_docs(args.tokens, args.tokenizer, args.n, args.seed)
    else:
        docs = sample_docs(args.data, args.n, args.seed)
    scores = judge_scores([str(d["text"]) for d in docs])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for d, s in zip(docs, scores, strict=True):
            row = {"id": d["id"], "source": d["source"], "score": round(s, 4), "text": d["text"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"labelled {len(docs)} docs -> {args.out}")


if __name__ == "__main__":
    main()
