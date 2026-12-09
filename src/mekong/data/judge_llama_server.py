"""Label documents with the judge-v2 rubric through a local llama.cpp server (OpenAI-style API).

The judge (e.g. Qwen4-35B-A3B in 4-bit) runs in ``llama-server`` with several parallel slots;
this client keeps that many requests in flight. Each request asks for the 7 answer lines with
token log-probabilities, and every numeric axis is scored as an expected value.

Start the server first, e.g.:
    llama-server -m <gguf> -ngl 99 --n-cpu-moe 32 -fa on -np 8 -c 32768 -b 4096 -ub 4096 --port 8080
Then:
    python -m mekong.data.judge_llama_server --docs data/quality/labels-home-30k.jsonl \
        --out data/quality/labels-v2.jsonl --limit 500

Output rows: {"id", <axis>: score...}. Re-running appends and skips ids already labelled.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mekong.data.quality_axes_rubric import KEYS, build_prompt, score_from_probs


def ask(url: str, text: str, timeout: float = 600.0) -> dict:
    body = {
        "messages": [{"role": "user", "content": build_prompt(text)}],
        "max_tokens": 20,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 10,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse(response: dict) -> dict[str, float | str | None]:
    """Score the keys in order from the answer line "3 4 2 3 1 C H".

    Each non-blank token is the next value; a token holding more than one value (e.g. "CH") makes
    the rest of the line unreadable, so those keys stay missing.
    """
    tokens = response["choices"][0]["logprobs"]["content"]
    out: dict[str, float | str | None] = {}
    keys = iter(KEYS)
    for tok in tokens:
        piece = tok["token"].strip()
        if not piece:
            continue
        if len(piece) != 1:
            break
        key = next(keys, None)
        if key is None:
            break
        probs: dict[str, float] = {}
        for t in tok["top_logprobs"]:
            c = t["token"].strip()
            probs[c] = probs.get(c, 0.0) + math.exp(t["logprob"])  # "3" and " 3" are one choice
        out[key] = score_from_probs(key, probs)
    return out


def label(url: str, doc: dict) -> dict:
    try:
        row: dict = {"id": doc["id"], **parse(ask(url, str(doc["text"])))}
    except Exception as e:  # one bad document must not stop a night-long run
        row = {"id": doc["id"], "error": f"{type(e).__name__}: {e}"[:200]}
    return row


def docs_to_label(path: Path, out: Path, limit: int) -> Iterator[dict]:
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open(encoding="utf-8")}
    n = 0
    for line in path.open(encoding="utf-8"):
        doc = json.loads(line)
        if doc["id"] in done:
            continue
        if limit and n >= limit:
            return
        n += 1
        yield doc


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--docs", type=Path, required=True, help="jsonl with id and text")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--parallel", type=int, default=8, help="match the server's -np")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    start, n = time.time(), 0
    with ThreadPoolExecutor(args.parallel) as pool, args.out.open("a", encoding="utf-8") as f:
        for row in pool.map(
            lambda d: label(args.url, d), docs_to_label(args.docs, args.out, args.limit)
        ):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n} docs, {n / (time.time() - start):.2f} docs/s", flush=True)
    print(f"done: {n} docs in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
