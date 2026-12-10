"""Generate answers to held-out grounded questions, for blind judging.

Takes the first request of each held-out ``tasks`` document (documents never seen in
SFT), asks every checkpoint in ``--runs`` with the passage in the prompt, and writes one
row per (question, run). Decoding is greedy with a repetition guard so runs differ only
by their weights.

With ``--chat`` the questions are held-out conversation rows instead (round-robin across
kinds, so every kind is represented), for ``mekong.eval.judge_chat_answers``.

Usage:
    python -m mekong.eval.sft_answers --runs base=runs/s1/long-dl/runs/long.pt \
        sft=runs/sft/long-v1/checkpoint.pt --out runs/sft/answers.jsonl --n 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mekong.data.sft_examples import Example, is_heldout, load_chat_examples, load_examples
from mekong.model.gpt import GPT, GPTConfig
from mekong.serve.grounded_decoding import Grounding
from mekong.tokenizer.bpe import BPETokenizer
from mekong.train.sft import REWRITES, SOURCES


def load_model(path: Path, device: torch.device) -> tuple[GPT, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**state["config"]["model"]))
    model.load_state_dict({k: v.float() for k, v in state["model"].items()})
    return model.to(device).eval(), state["config"]


@torch.no_grad()
def answer(
    model: GPT,
    tok: BPETokenizer,
    prompt: str,
    max_new: int,
    device,
    grounding: Grounding | None = None,
) -> str:
    """Greedy decode until <|eos|>, the next '### ' header, or max_new tokens.

    With ``grounding``, the most likely token whose text keeps every number and mid-sentence
    name copied from the source is taken (top 20 tried, then plain greedy as a fallback).
    """
    eos = tok.special_ids["<|eos|>"]
    ids = tok.encode(prompt, bos=True)[-(model.cfg.seq_len - max_new) :]
    idx = torch.tensor([ids], device=device)
    out: list[int] = []
    for _ in range(max_new):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(idx[:, -model.cfg.seq_len :])[0, -1].float()
        for t in set(out[-64:]):  # mild repetition penalty
            logits[t] = logits[t] / 1.3 if logits[t] > 0 else logits[t] * 1.3
        nxt = int(logits.argmax())
        if grounding is not None and nxt != eos:
            for t in torch.topk(logits, 20).indices.tolist():
                if t == eos or grounding.ok(tok.decode([*out, t])):
                    nxt = t
                    break
        if nxt == eos:
            break
        out.append(nxt)
        idx = torch.cat([idx, torch.tensor([[nxt]], device=device)], dim=1)
        if "\n### " in tok.decode(out[-8:]):
            break
    return tok.decode(out).split("\n### ")[0].strip()


def task_questions(n: int) -> list[Example]:
    """First request of each held-out ``tasks`` document."""
    seen, out = set(), []
    for ex in load_examples(REWRITES, SOURCES):
        if ex.kind == "tasks" and is_heldout(ex.doc_id) and ex.doc_id not in seen:
            seen.add(ex.doc_id)
            out.append(ex)
    return out[:n]


def chat_questions(path: Path, n: int) -> list[Example]:
    """Held-out conversation rows, one id once, taken round-robin across kinds."""
    by_kind: dict[str, list[Example]] = {}
    seen: set[tuple[str, str]] = set()
    for ex in load_chat_examples(path):
        if is_heldout(ex.doc_id) and (ex.kind, ex.doc_id) not in seen:
            seen.add((ex.kind, ex.doc_id))
            by_kind.setdefault(ex.kind, []).append(ex)
    out: list[Example] = []
    while len(out) < n and any(by_kind.values()):
        for rows in by_kind.values():
            if rows and len(out) < n:
                out.append(rows.pop(0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True, help="name=checkpoint.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--chat", type=Path, help="conversation rows; ask held-out ones instead")
    ap.add_argument("--grounded", nargs="*", default=[], help="run names decoded with grounding")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    questions = chat_questions(args.chat, args.n) if args.chat else task_questions(args.n)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for spec in args.runs:
            name, path = spec.split("=", 1)
            model, cfg = load_model(Path(path), device)
            tok = BPETokenizer.load(Path(cfg["tokenizer"]))
            for i, ex in enumerate(questions):
                ground = Grounding(ex.passage, ex.request) if name in args.grounded else None
                if ex.passage == "":
                    ground = None
                text = answer(model, tok, ex.prompt(), args.max_new, device, ground)
                row = {
                    "qid": i,
                    "run": name,
                    "doc_id": ex.doc_id,
                    "kind": ex.kind,
                    "passage": ex.passage,
                    "request": ex.request,
                    "reference": ex.answer,
                    "answer": text,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{name}: {len(questions)} answers", flush=True)


if __name__ == "__main__":
    main()
