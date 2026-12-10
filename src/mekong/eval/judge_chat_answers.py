"""Score conversation answers (greetings, questions about Mê, "I don't know", help, refusals).

The judge sees Mê's persona, the user message, an optional passage, the teacher's reference
reply and the answer, and scores 0-3:
    3 = fitting reply as Mê: right persona, honest, natural, nothing invented
    2 = acceptable with small flaws (stiff, a little long, slightly off-topic)
    1 = partly fitting but a clear problem (wrong identity detail, guesses a hard or time-bound
        question, refuses an easy common-knowledge question, ignores the message)
    0 = nonsense, a wrong factual answer, treats the message as a topic to write about,
        invented facts, unreadable
Arithmetic rows ("math") are not judged: they score 3 if the reference result appears in the
answer as a number, else 0, and are reported separately as exact-match accuracy.

Usage:
    python -m mekong.eval.judge_chat_answers --answers runs/chat/answers.jsonl \
        --out runs/chat/judged.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mekong.data.chat_examples import PERSONA
from mekong.data.teacher_rewrite import _chat

_PROMPT = """Bạn là giám khảo chấm câu trả lời của một trợ lý trò chuyện tên Mê.

Mô tả Mê:
{persona}

{passage_block}Tin nhắn của người dùng: {request}

Câu trả lời tham khảo: {reference}

Câu trả lời cần chấm:
<<<
{answer}
>>>

Chấm theo thang 0-3:
3 = phù hợp: đúng vai Mê, trung thực, tự nhiên, không bịa thông tin
2 = chấp nhận được, có lỗi nhỏ (cứng nhắc, hơi dài, hơi lạc ý)
1 = có phần phù hợp nhưng lỗi rõ (sai thông tin về Mê, đoán bừa câu khó hoặc thời sự,
    từ chối một câu phổ thông dễ, bỏ qua tin nhắn)
0 = vô nghĩa, trả lời SAI một câu kiến thức, coi tin nhắn là chủ đề để viết bài, bịa thông
    tin, hoặc không đọc được

Chỉ trả lời đúng một dòng JSON: {{"score": <0-3>}}"""


def math_score(row: dict) -> int:
    """3 if the reference result (last number in the reference) appears in the answer."""
    want = re.findall(r"-?\d+", row["reference"])[-1]
    return 3 if want in re.findall(r"-?\d+", row["answer"]) else 0


def judge(row: dict, url: str, model: str) -> int | None:
    if row.get("kind") == "math":
        return math_score(row)
    passage = row.get("passage") or ""
    block = f"Đoạn văn người dùng dán kèm:\n<<<\n{passage}\n>>>\n\n" if passage else ""
    msg = _PROMPT.format(
        persona=PERSONA,
        passage_block=block,
        request=row["request"],
        reference=row["reference"],
        answer=row["answer"],
    )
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
    chat: dict[str, list[int]] = defaultdict(list)
    math: dict[str, list[int]] = defaultdict(list)
    kinds: dict[tuple[str, str], list[int]] = defaultdict(list)
    with args.out.open("w", encoding="utf-8") as f:
        for row, s in zip(rows, scores, strict=True):
            f.write(json.dumps({**row, "score": s}, ensure_ascii=False) + "\n")
            if s is None:
                continue
            (math if row.get("kind") == "math" else chat)[row["run"]].append(s)
            kinds[(row["run"], row.get("kind", "?"))].append(s)
    for run, vals in chat.items():
        dist = [vals.count(k) for k in range(4)]
        acc = math.get(run, [])
        acc_txt = (
            f"  math exact {sum(x == 3 for x in acc) / len(acc):.0%} (n={len(acc)})" if acc else ""
        )
        mean = sum(vals) / len(vals)
        print(f"{run}: chat mean {mean:.2f}/3  n={len(vals)}  dist0-3={dist}{acc_txt}")
    for (run, kind), vals in sorted(kinds.items()):
        print(f"  {run:8s} {kind:12s} mean {sum(vals) / len(vals):.2f}  n={len(vals)}")


if __name__ == "__main__":
    main()
