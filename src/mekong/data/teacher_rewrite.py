"""Rewrite source documents with a teacher LLM into cleaner study-style text.

The teacher is reached through an OpenAI-compatible ``/v1/chat/completions``
endpoint, so the same client drives llama-server at home and vLLM on a cloud
GPU. Each document is rewritten in several styles (lecture, Q&A, summary).
Output is JSONL, one row per (document, style); reruns skip rows already
written, so a killed job resumes where it stopped.

Because the student uses its own tokenizer, it learns from the teacher's text
(sequence-level distillation), not from the teacher's token probabilities.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_SOURCE_CHARS = 3000

_RULES = (
    "Chỉ dùng thông tin có trong tài liệu và kiến thức phổ thông chắc chắn đúng; "
    "không bịa số liệu. Không nhắc tới chữ 'tài liệu' hay 'bài viết gốc'. "
    "Không nêu tên, địa chỉ, số điện thoại của cá nhân bình thường. "
    "Viết bằng tiếng Việt chuẩn, có dấu đầy đủ."
)

STYLES: dict[str, str] = {
    "lecture": (
        "Dựa trên tài liệu dưới đây, hãy viết một bài giảng ngắn cho học sinh "
        "trung học, khoảng 350 đến 500 từ: giải thích rõ các ý chính theo trình tự hợp lý, "
        "kèm ví dụ dễ hiểu. "
    ),
    "qa": (
        "Dựa trên tài liệu dưới đây, hãy viết từ 3 đến 5 cặp hỏi–đáp giúp người đọc "
        "hiểu sâu nội dung. Mỗi cặp theo dạng 'Hỏi: ...' rồi 'Đáp: ...', câu trả lời "
        "giải thích lý do chứ không chỉ nêu kết quả; tổng cộng khoảng 300 đến 450 từ. "
    ),
    "summary": (
        "Dựa trên tài liệu dưới đây, hãy tóm tắt các ý chính thành một đoạn văn "
        "mạch lạc, đủ ý, khoảng 150 đến 250 từ. "
    ),
    # Instruction data where the answer is grounded in the passage the student also sees.
    "tasks": (
        "Đoạn văn dưới đây sẽ được đưa cho một trợ lý kèm theo yêu cầu của người dùng. "
        "Hãy viết đúng 3 cặp yêu cầu–trả lời khác loại nhau, chọn trong các loại: tóm tắt ngắn, "
        "trích một thông tin cụ thể, giải thích vì sao, liệt kê các ý, viết lại cho dễ hiểu, "
        "đặt tiêu đề, trả lời câu hỏi đúng/sai có giải thích. Yêu cầu viết như người dùng thật, "
        "có thể nhắc tới 'đoạn văn'. Câu trả lời chỉ dựa vào đoạn văn, ngắn gọn, đúng trọng tâm. "
        "Nếu đoạn văn không đủ thông tin cho một yêu cầu thì đừng chọn yêu cầu đó. "
        "Định dạng bắt buộc, lặp lại 3 lần:\n### Yêu cầu:\n...\n### Trả lời:\n...\n"
    ),
}

_TASK_RULES = (
    "Không bịa số liệu. Không nêu tên, địa chỉ, số điện thoại của cá nhân bình thường. "
    "Viết bằng tiếng Việt chuẩn, có dấu đầy đủ."
)


def build_messages(style: str, text: str) -> list[dict[str, str]]:
    """Chat messages asking the teacher to rewrite ``text`` in ``style``."""
    body = text.strip()[:MAX_SOURCE_CHARS]
    rules = _TASK_RULES if style == "tasks" else _RULES
    prompt = STYLES[style] + rules + "\n\nTài liệu:\n<<<\n" + body + "\n>>>"
    return [{"role": "user", "content": prompt}]


def _chat(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    seed: int,
    temperature: float = 0.7,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.8,
        "seed": seed,
        # Qwen chat templates: answer directly, no hidden reasoning block.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.load(resp)


def jobs(src: Path, out: Path, styles: list[str], limit: int) -> Iterator[tuple[dict, str]]:
    """(doc, style) pairs from ``src`` not yet present in ``out``."""
    done: set[tuple[str, str]] = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            row = json.loads(line)
            done.add((row["id"], row["style"]))
    with src.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if n >= limit:
                break
            doc = json.loads(line)
            for style in styles:
                if (doc["id"], style) not in done:
                    yield doc, style


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="JSONL with id and text")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="teacher", help="model name sent to the server")
    ap.add_argument("--styles", default="lecture,qa,summary")
    ap.add_argument("--limit", type=int, default=10**9, help="max source docs")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1000)
    args = ap.parse_args()

    styles = [s for s in args.styles.split(",") if s]
    unknown = set(styles) - set(STYLES)
    if unknown:
        raise SystemExit(f"unknown styles: {sorted(unknown)}")
    lock = threading.Lock()
    stats = {"rows": 0, "tokens": 0, "errors": 0}
    t0 = time.time()

    def work(item: tuple[dict, str]) -> None:
        doc, style = item
        try:
            r = _chat(
                args.url,
                args.model,
                build_messages(style, doc["text"]),
                args.max_tokens,
                seed=zlib.crc32(f"{doc['id']}|{style}".encode()),
            )
        except Exception as exc:  # keep going; a rerun retries the missing row
            with lock:
                stats["errors"] += 1
                print(f"error {doc['id']} {style}: {exc}", flush=True)
            return
        choice = r["choices"][0]
        row = {
            "id": doc["id"],
            "style": style,
            "source": doc.get("source"),
            "text": choice["message"]["content"].strip(),
            "finish": choice.get("finish_reason"),
            "tokens": r.get("usage", {}).get("completion_tokens"),
        }
        with lock:
            with args.out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["rows"] += 1
            stats["tokens"] += row["tokens"] or 0
            if stats["rows"] % 50 == 0:
                dt = time.time() - t0
                print(
                    f"{stats['rows']} rows, {stats['tokens'] / dt:.1f} tok/s, "
                    f"{stats['errors']} errors, {dt / 60:.0f} min",
                    flush=True,
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.parallel) as ex:
        list(ex.map(work, jobs(args.src, args.out, styles, args.limit)))
    print(f"done: {stats}", flush=True)


if __name__ == "__main__":
    main()
