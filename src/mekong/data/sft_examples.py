"""Turn teacher rewrites into grounded instruction examples for supervised fine-tuning.

Every example is a (prompt, answer) pair. The prompt carries the source passage, so the
model learns to answer from the text it is given rather than from memory:

    ### Đoạn văn:
    <passage>

    ### Yêu cầu:
    <request>
    ### Trả lời:
    <answer>

Sources:
- ``tasks`` rows hold three "### Yêu cầu: / ### Trả lời:" pairs about one passage;
  rows that do not parse into exactly three pairs are dropped.
- ``lecture`` / ``qa`` / ``summary`` rows hold one rewrite of the whole passage; the
  request is a fixed instruction per style.

Rows cut off by the token limit (``finish == "length"``) are dropped. A deterministic
hash of the document id puts whole documents in the held-out split, so no passage
appears in both splits.
"""

from __future__ import annotations

import json
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from mekong.data.teacher_rewrite import MAX_SOURCE_CHARS

STYLE_REQUESTS = {
    "lecture": "Viết một bài giảng ngắn, dễ hiểu, giải thích nội dung của đoạn văn.",
    "qa": "Đặt một vài câu hỏi quan trọng về đoạn văn và trả lời từng câu.",
    "summary": "Tóm tắt nội dung chính của đoạn văn.",
}

_PAIR = re.compile(r"### Yêu cầu:\s*(.+?)\s*### Trả lời:\s*(.+?)(?=\s*### Yêu cầu:|\Z)", re.S)


@dataclass(frozen=True)
class Example:
    doc_id: str
    kind: str
    passage: str
    request: str
    answer: str

    def prompt(self) -> str:
        # Must match mekong.serve.streaming_inference.build_prompt: no passage header when empty.
        if not self.passage:
            return f"### Yêu cầu:\n{self.request}\n### Trả lời:\n"
        return f"### Đoạn văn:\n{self.passage}\n\n### Yêu cầu:\n{self.request}\n### Trả lời:\n"


def parse_task_pairs(text: str) -> list[tuple[str, str]]:
    """Split a tasks rewrite into (request, answer) pairs; [] unless exactly three parse."""
    pairs = [(q.strip(), a.strip()) for q, a in _PAIR.findall(text)]
    if len(pairs) != 3 or any(not q or not a for q, a in pairs):
        return []
    return pairs


def is_heldout(doc_id: str, every: int = 15) -> bool:
    return zlib.crc32(doc_id.encode("utf-8")) % every == 0


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_chat_examples(path: Path) -> list[Example]:
    """Conversation rows from ``mekong.data.chat_examples`` (already in prompt/answer form)."""
    return [
        Example(r["id"], r["kind"], r["passage"], r["request"], r["answer"])
        for r in _read_jsonl(path)
    ]


def load_examples(rewrites: list[Path], sources: list[Path]) -> list[Example]:
    """Join rewrite rows with their source passages (by ``id``) and expand into examples.

    Passages are cut exactly as the teacher saw them, so answers never cite unseen text.
    """
    passages = {
        r["id"]: r["text"].strip()[:MAX_SOURCE_CHARS] for src in sources for r in _read_jsonl(src)
    }
    out: list[Example] = []
    for path in rewrites:
        for row in _read_jsonl(path):
            passage = passages.get(row["id"])
            if passage is None or row.get("finish") == "length":
                continue
            style = row["style"]
            if style == "tasks":
                for q, a in parse_task_pairs(row["text"]):
                    out.append(Example(row["id"], style, passage, q, a))
            elif style in STYLE_REQUESTS:
                out.append(
                    Example(row["id"], style, passage, STYLE_REQUESTS[style], row["text"].strip())
                )
    return out
