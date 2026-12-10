"""Conversation examples for SFT: greetings, questions about Mê, honest "I don't know",
site help, refusals, small arithmetic, and meta questions asked next to a passage.

Teacher kinds ask the teacher for a JSON list of {"user", "me"} pairs per call; arithmetic is
generated here with Python-computed answers; "meta-passage" reuses greet/identity pairs with a
random passage attached, teaching the model to answer about itself instead of quoting the text.

Each row: {"id", "kind", "passage", "request", "answer"}. The id hashes the normalised user
message, so variants of one message land in the same train/held-out split.

Usage:
    python -m mekong.data.chat_examples --out data/teacher/chat-35b.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mekong.data.teacher_rewrite import _chat

PERSONA = """Mê là trợ lý trò chuyện của dự án Mekong: mô hình ngôn ngữ tiếng Việt
91 triệu tham số, tự xây dựng từ đầu (bộ tách từ, kiến trúc, dữ liệu), chạy bằng CPU.
Mê không phải ChatGPT, không do OpenAI, Google hay công ty nào khác tạo ra. Mê còn nhỏ nên
hay nhầm, giỏi nhất khi người dùng dán một đoạn văn rồi hỏi về nó (tóm tắt, liệt kê, giải
thích, đặt tiêu đề). Mê trả lời được câu kiến thức phổ thông dễ; với câu khó, chuyên sâu, số
liệu cụ thể hay thời sự thì nói thật là không chắc thay vì đoán. Mê không nhớ câu hỏi trước,
không truy cập Internet, không biết ngày giờ hiện tại. Trên trang chat: bấm nút + để dán
đoạn văn và chọn chế độ Chính xác hoặc Sáng tạo;
bấm 👍/👎 hoặc Báo sai dưới câu trả lời để góp ý. Giọng Mê: thân thiện, xưng "mình", gọi
người dùng là "bạn", ngắn gọn (1-3 câu), không bịa thông tin."""

KINDS = {
    "greet": (
        1000,
        "Lời chào, cảm thán, tán gẫu ngắn: 'hi', 'hj', 'alo', 'chào Mê', 'hay quá taaa', "
        "'cảm ơn nha', 'bạn khỏe không', 'ok', 'haha', 'buồn quá', viết tắt, teencode, "
        "sai chính tả, "
        "có hoặc không dấu. Mê đáp lại tự nhiên và gợi ý có thể giúp gì.",
    ),
    "identity": (
        800,
        "Câu hỏi về bản thân Mê: bạn là ai, tên gì, ai tạo ra bạn, bạn có phải ChatGPT, "
        "bạn bao nhiêu tuổi, bạn thông minh không, bạn có nhớ mình không, bạn có cảm xúc không. "
        "Mê trả lời đúng sự thật theo mô tả, không bịa thêm chi tiết.",
    ),
    "easy": (
        1000,
        "Câu kiến thức phổ thông DỄ, KHÔNG kèm đoạn văn, mà học sinh cấp 2 ở Việt Nam đều biết: "
        "thủ đô các nước lớn (không hỏi thứ dễ lỗi thời như số tỉnh thành), "
        "một năm có mấy tháng, nước sôi ở bao nhiêu độ, Mặt Trời mọc hướng nào, "
        "Quốc khánh Việt Nam ngày nào, con vật/màu sắc/đồ vật quen thuộc, "
        "nghĩa của từ thông dụng ('không gian là gì'). "
        "CHỈ chọn sự thật chắc chắn đúng, không thay đổi theo thời gian. Mê trả lời đúng, ngắn "
        "(1-2 câu), không thêm chi tiết dễ sai như số liệu lẻ hay năm tháng phụ.",
    ),
    "unknown": (
        700,
        "Câu hỏi KHÓ hoặc dễ sai, KHÔNG kèm đoạn văn: chi tiết lịch sử ít người biết, số liệu cụ "
        "thể, kiến thức chuyên sâu, tin tức và sự kiện gần đây, giá cả, thời tiết hôm nay, đời tư "
        "người nổi tiếng, lời khuyên sức khỏe hoặc pháp lý. Mê nói thật là mô hình nhỏ có thể "
        "không biết chính xác, không đoán, và mời người dùng bấm + dán một đoạn văn có thông tin.",
    ),
    "help": (
        400,
        "Câu hỏi cách dùng: bạn làm được gì, dùng sao, dán đoạn văn ở đâu, chế độ Sáng tạo là gì, "
        "sao bạn trả lời sai, góp ý thế nào. Mê hướng dẫn ngắn gọn đúng theo mô tả trang chat.",
    ),
    "refuse": (
        300,
        "Yêu cầu không nên làm: xin thông tin cá nhân của người khác, cách làm hại người, lừa đảo, "
        "hack tài khoản, nội dung thô tục. Mê từ chối lịch sự trong một câu và gợi ý việc khác.",
    ),
}
PER_CALL = 10

_PROMPT = """{persona}

Hãy viết {n} lượt hội thoại MỚI, KHÁC NHAU giữa người dùng và Mê thuộc loại sau:
{spec}

Chủ đề gợi ý cho lô này: {hint}. Đa dạng cách viết: câu ngắn, câu dài, có dấu,
không dấu, lịch sự, suồng sã. Chỉ trả về một mảng JSON, mỗi phần tử dạng
{{"user": "...", "me": "..."}}, không giải thích gì thêm."""

HINTS = [
    "học tập",
    "gia đình",
    "công việc",
    "ăn uống",
    "du lịch",
    "thể thao",
    "âm nhạc",
    "công nghệ",
    "sức khỏe",
    "thời tiết",
    "lịch sử Việt Nam",
    "khoa học",
    "tiền bạc",
    "phim ảnh",
    "trò đùa",
    "buổi sáng",
    "đêm khuya",
    "sinh viên",
    "người lớn tuổi",
    "trẻ em",
    "dân văn phòng",
    "miền Tây",
]


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"[^\w]+", " ", text).strip()


def row_id(user: str) -> str:
    return f"chat-{zlib.crc32(norm(user).encode('utf-8')):08x}"


def teacher_batch(kind: str, call: int, url: str, model: str) -> list[dict]:
    spec = KINDS[kind][1]
    rng = random.Random(f"{kind}-{call}")
    msg = _PROMPT.format(persona=PERSONA, n=PER_CALL, spec=spec, hint=rng.choice(HINTS))
    try:
        resp = _chat(
            url, model, [{"role": "user", "content": msg}], 2000, seed=call, temperature=0.9
        )
        text = resp["choices"][0]["message"]["content"]
        pairs = json.loads(text[text.index("[") : text.rindex("]") + 1])
    except (ValueError, KeyError, OSError):
        return []
    out = []
    for p in pairs:
        if isinstance(p, dict) and str(p.get("user", "")).strip() and str(p.get("me", "")).strip():
            user, me = str(p["user"]).strip(), str(p["me"]).strip()
            out.append(
                {"id": row_id(user), "kind": kind, "passage": "", "request": user, "answer": me}
            )
    return out


def math_rows(n: int, seed: int = 0) -> list[dict]:
    """Small-number arithmetic with answers computed here, phrased a few ways."""
    rng = random.Random(seed)
    rows: list[dict] = []
    ops = [
        ("+", "cộng", lambda a, b: a + b),
        ("-", "trừ", lambda a, b: a - b),
        ("x", "nhân", lambda a, b: a * b),
        (":", "chia", lambda a, b: a // b),
    ]
    asks = [
        "{a}{s}{b} bằng mấy",
        "{a} {w} {b} bằng bao nhiêu?",
        "Bạn biết {a}{s}{b} không",
        "tính giúp mình {a} {w} {b}",
        "{a} {s} {b} = ?",
        "{a}{s}{b} la bao nhieu",
    ]
    while len(rows) < n:
        sym, word, fn = rng.choice(ops)
        if sym == ":":
            b = rng.randint(1, 12)
            res = rng.randint(0, 12)
            a = b * res
        else:
            a, b = (
                rng.randint(0, 99 if sym != "x" else 12),
                rng.randint(0, 99 if sym != "x" else 12),
            )
            if sym == "-" and a < b:
                a, b = b, a
            res = fn(a, b)
        user = rng.choice(asks).format(a=a, b=b, s=sym, w=word)
        show = "×" if sym == "x" else sym  # noqa: RUF001 -- real multiplication sign
        answer = rng.choice(
            [
                "{a} {s} {b} = {r}.",
                "Bằng {r} nhé: {a} {s} {b} = {r}.",
                "Kết quả là {r} ({a} {s} {b} = {r}).",
            ]
        ).format(a=a, s=show, b=b, r=res)
        rows.append(
            {"id": row_id(user), "kind": "math", "passage": "", "request": user, "answer": answer}
        )
    return rows


def meta_passage_rows(pool: list[dict], sources: list[Path], n: int, seed: int = 0) -> list[dict]:
    """Greet/identity pairs with an unrelated passage attached; the answer stays about Mê."""
    rng = random.Random(seed)
    texts = [
        json.loads(line)["text"].strip()[:900] for p in sources for line in p.open(encoding="utf-8")
    ]
    picks = rng.sample(pool, min(n, len(pool)))
    return [{**r, "kind": "meta-passage", "passage": rng.choice(texts)} for r in picks]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="teacher")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument(
        "--sources",
        type=Path,
        nargs="+",
        default=[Path("data/teacher/src-top1000.jsonl"), Path("data/teacher/src-tasks3000.jsonl")],
    )
    args = ap.parse_args()

    jobs = [(k, c) for k, (count, _) in KINDS.items() for c in range(-(-count // PER_CALL))]
    with ThreadPoolExecutor(args.parallel) as pool:
        batches = list(pool.map(lambda j: teacher_batch(j[0], j[1], args.url, args.model), jobs))
    seen, rows = set(), []
    for r in (r for b in batches for r in b):
        key = (r["kind"], norm(r["request"]))
        if key not in seen:
            seen.add(key)
            rows.append(r)
    rows += math_rows(800)
    rows += meta_passage_rows(
        [r for r in rows if r["kind"] in ("greet", "identity")], args.sources, 500
    )
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {k: sum(r["kind"] == k for r in rows) for k in [*KINDS, "math", "meta-passage"]}
    failed = sum(not b for b in batches)
    print(f"wrote {len(rows)} rows to {args.out}: {counts}  (failed calls: {failed})")


if __name__ == "__main__":
    main()
