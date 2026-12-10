"""Build DPO preference pairs: the model answers, a judge ranks, best vs worst become a pair.

For each training-split ``tasks`` request (held-out documents are never used), sample
``--k`` answers from the policy in one batch, ask the judge to score all of them in a
single call (the passage is read once), and keep (best, worst) when their scores differ
by at least ``--min-gap``. Two stages, so the policy and the judge never share the GPU;
sampling is resumable.

Usage:
    python -m mekong.train.dpo_pairs sample --n 1200   # GPU: policy answers
    python -m mekong.train.dpo_pairs judge             # judge server must be running
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from mekong.data.sft_examples import Example, is_heldout, load_examples
from mekong.data.teacher_rewrite import _chat
from mekong.eval.sft_answers import load_model
from mekong.tokenizer.bpe import BPETokenizer
from mekong.train.sft import REWRITES, SOURCES

_RANK = """Bạn là giám khảo chấm các câu trả lời tiếng Việt dựa trên một đoạn văn.

Đoạn văn:
<<<
{passage}
>>>

Yêu cầu: {request}

Đáp án tham khảo: {reference}

{answers}

Chấm từng câu trả lời theo thang 0-3:
3 = đúng, đáp ứng yêu cầu, chỉ dùng thông tin trong đoạn văn
2 = phần lớn đúng, thiếu sót nhỏ hoặc thêm chi tiết nhỏ
1 = có liên quan nhưng sai hoặc thiếu ở điểm quan trọng
0 = sai, lạc đề, bịa thông tin, hoặc không phải tiếng Việt đọc được

Chỉ trả lời đúng một dòng JSON: {{"scores": [<điểm câu 1>, <điểm câu 2>, ...]}}"""


@torch.no_grad()
def sample(model, tok: BPETokenizer, prompt: str, k: int, max_new: int, device, gen) -> list[str]:
    """Draw k answers for one prompt in a single batch (temperature 0.8, top_k 50)."""
    eos = tok.special_ids["<|eos|>"]
    ids = tok.encode(prompt, bos=True)[-(model.cfg.seq_len - max_new) :]
    out = model.generate(torch.tensor([ids] * k, device=device), max_new, 0.8, 50, gen)
    texts = []
    for row in out[:, len(ids) :].tolist():
        row = row[: row.index(eos)] if eos in row else row
        texts.append(tok.decode(row).split("\n### ")[0].strip())
    return texts


def rank(ex: Example, answers: list[str], url: str) -> list[int] | None:
    block = "\n\n".join(f"Câu trả lời {i + 1}:\n<<<\n{a}\n>>>" for i, a in enumerate(answers))
    msg = _RANK.format(passage=ex.passage, request=ex.request, reference=ex.answer, answers=block)
    resp = _chat(url, "teacher", [{"role": "user", "content": msg}], 60, seed=0, temperature=0.0)
    m = re.search(r'"scores"\s*:\s*\[([0-3,\s]+)\]', resp["choices"][0]["message"]["content"])
    scores = [int(s) for s in m.group(1).replace(" ", "").split(",") if s] if m else []
    return scores if len(scores) == len(answers) else None


def stage_sample(args) -> None:
    """GPU: draw k answers for each training-split request (resumable)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.policy, device)
    tok = BPETokenizer.load(Path(cfg["tokenizer"]))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    pool = [
        e
        for e in load_examples(REWRITES, SOURCES)
        if e.kind == "tasks" and not is_heldout(e.doc_id)
    ]
    random.Random(args.seed).shuffle(pool)
    done = set()
    if args.samples.exists():
        done = {json.loads(line)["key"] for line in args.samples.open(encoding="utf-8")}
    todo = [e for e in pool[: args.n] if f"{e.doc_id}|{e.request}" not in done]
    args.samples.parent.mkdir(parents=True, exist_ok=True)
    with args.samples.open("a", encoding="utf-8") as f:
        for i, ex in enumerate(todo):
            answers = sample(model, tok, ex.prompt(), args.k, args.max_new, device, gen)
            row = {
                "key": f"{ex.doc_id}|{ex.request}",
                "passage": ex.passage,
                "request": ex.request,
                "reference": ex.answer,
                "prompt": ex.prompt(),
                "answers": answers,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"sampled {i + 1}/{len(todo)}", flush=True)


def stage_judge(args) -> None:
    """Judge server: score each sample set, keep (best, worst) with a large enough gap."""
    rows = [json.loads(line) for line in args.samples.open(encoding="utf-8")]

    def score(r: dict) -> list[int] | None:
        ex = Example(r["key"], "tasks", r["passage"], r["request"], r["reference"])
        try:
            return rank(ex, r["answers"], args.url)
        except OSError:
            return None

    kept = 0
    with ThreadPoolExecutor(args.parallel) as pool, args.out.open("w", encoding="utf-8") as f:
        for i, (r, s) in enumerate(zip(rows, pool.map(score, rows), strict=True)):
            row = {"key": r["key"], "prompt": r["prompt"], "answers": r["answers"], "scores": s}
            if s and max(s) - min(s) >= args.min_gap:
                row["chosen"], row["rejected"] = (
                    r["answers"][s.index(max(s))],
                    r["answers"][s.index(min(s))],
                )
                kept += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"judged {i + 1}/{len(rows)}, {kept} pairs", flush=True)
    print(f"done: {len(rows)} questions, {kept} pairs", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("sample", "judge"))
    ap.add_argument("--policy", type=Path, default=Path("runs/sft/long-v1/checkpoint.pt"))
    ap.add_argument("--samples", type=Path, default=Path("runs/dpo/samples.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("runs/dpo/pairs.jsonl"))
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--min-gap", type=int, default=1)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    (stage_sample if args.stage == "sample" else stage_judge)(args)


if __name__ == "__main__":
    main()
