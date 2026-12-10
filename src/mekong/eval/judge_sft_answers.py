"""Score generated answers with a local judge model (OpenAI-compatible server).

Each answer is judged alone, without the run name, against the passage and the teacher's
reference answer on a 0-3 scale:
    3 = correct, answers the request, uses only the passage
    2 = mostly correct, small gaps or slight extra detail
    1 = partly relevant but wrong or incomplete in an important way
    0 = wrong, off-topic, invented facts, or not readable Vietnamese

Usage:
    python -m mekong.eval.judge_sft_answers --answers runs/sft/answers.jsonl \
        --out runs/sft/judged.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mekong.data.teacher_rewrite import _chat

_PROMPT = """Bạn là giám khảo chấm câu trả lời tiếng Việt dựa trên một đoạn văn.

Đoạn văn:
<<<
{passage}
>>>

Yêu cầu: {request}

Đáp án tham khảo: {reference}

Câu trả lời cần chấm:
<<<
{answer}
>>>

Chấm theo thang 0-3:
3 = đúng, đáp ứng yêu cầu, chỉ dùng thông tin trong đoạn văn
2 = phần lớn đúng, thiếu sót nhỏ hoặc thêm chi tiết nhỏ
1 = có liên quan nhưng sai hoặc thiếu ở điểm quan trọng
0 = sai, lạc đề, bịa thông tin, hoặc không phải tiếng Việt đọc được

Chỉ trả lời đúng một dòng JSON: {{"score": <0-3>}}"""


def judge(row: dict, url: str, model: str) -> int | None:
    msg = _PROMPT.format(**{k: row[k] for k in ("passage", "request", "reference", "answer")})
    resp = _chat(url, model, [{"role": "user", "content": msg}], 20, seed=0, temperature=0.0)
    m = re.search(r'"score"\s*:\s*([0-3])', resp["choices"][0]["message"]["content"])
    return int(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="teacher")
    ap.add_argument("--parallel", type=int, default=12)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.answers.open(encoding="utf-8")]
    with ThreadPoolExecutor(args.parallel) as pool:
        scores = list(pool.map(lambda r: judge(r, args.url, args.model), rows))
    by_run: dict[str, list[int]] = defaultdict(list)
    with args.out.open("w", encoding="utf-8") as f:
        for row, s in zip(rows, scores, strict=True):
            f.write(json.dumps({**row, "score": s}, ensure_ascii=False) + "\n")
            if s is not None:
                by_run[row["run"]].append(s)
    for run, vals in by_run.items():
        dist = [vals.count(k) for k in range(4)]
        print(f"{run}: mean {sum(vals) / len(vals):.2f}/3  n={len(vals)}  dist0-3={dist}")


if __name__ == "__main__":
    main()
