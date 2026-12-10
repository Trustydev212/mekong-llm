"""Supervised fine-tuning of a pretrained checkpoint on grounded instruction examples.

Loss covers only the answer and the closing <|eos|>; the passage and request are context
(target -100). Whole documents are held out (see ``is_heldout``) to measure answer loss on
passages the model never trained on. The checkpoint with the lowest held-out loss is kept.

Usage:
    python -m mekong.train.sft --base runs/s1/long-dl/runs/long.pt --run runs/sft/long-v1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from mekong.data.sft_examples import Example, is_heldout, load_chat_examples, load_examples
from mekong.model.gpt import GPT, GPTConfig
from mekong.tokenizer.bpe import BPETokenizer

TEACHER = Path("data/teacher")
REWRITES = [TEACHER / "gold-35b.jsonl", TEACHER / "sft-tasks-35b.jsonl"]
SOURCES = [TEACHER / "src-top1000.jsonl", TEACHER / "src-tasks3000.jsonl"]
IGNORE = -100


def encode_pair(
    prompt_text: str, answer_text: str, tok: BPETokenizer, seq_len: int
) -> tuple[list[int], list[int]] | None:
    """Return (inputs, targets) shifted by one, prompt masked; None if it does not fit."""
    prompt = tok.encode(prompt_text, bos=True)
    answer = tok.encode(answer_text, eos=True)
    ids = prompt + answer
    if len(ids) - 1 > seq_len:
        return None
    labels = [IGNORE] * len(prompt) + answer
    return ids[:-1], labels[1:]


def encode(ex: Example, tok: BPETokenizer, seq_len: int) -> tuple[list[int], list[int]] | None:
    return encode_pair(ex.prompt(), ex.answer, tok, seq_len)


def batches(data: list, batch_size: int, pad: int, rng: random.Random | None, device):
    """Yield padded (x, y). With an rng, shuffle then group similar lengths to cut padding."""
    order = list(range(len(data)))
    if rng is not None:
        rng.shuffle(order)
        chunk = batch_size * 32
        order = [
            i
            for s in range(0, len(order), chunk)
            for i in sorted(order[s : s + chunk], key=lambda j: len(data[j][0]))
        ]
        groups = [order[s : s + batch_size] for s in range(0, len(order), batch_size)]
        rng.shuffle(groups)
    else:
        groups = [order[s : s + batch_size] for s in range(0, len(order), batch_size)]
    for g in groups:
        width = max(len(data[i][0]) for i in g)
        x = torch.full((len(g), width), pad, dtype=torch.long)
        y = torch.full((len(g), width), IGNORE, dtype=torch.long)
        for r, i in enumerate(g):
            xi, yi = data[i]
            x[r, : len(xi)] = torch.tensor(xi)
            y[r, : len(yi)] = torch.tensor(yi)
        yield x.to(device), y.to(device)


@torch.no_grad()
def heldout_loss(model: GPT, data: list, pad: int, device) -> float:
    """Mean answer-token cross-entropy over the held-out set."""
    model.eval()
    total, count = 0.0, 0
    for x, y in batches(data, 16, pad, None, device):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(x)
        n = int((y != IGNORE).sum())
        loss = torch.nn.functional.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y.view(-1),
            ignore_index=IGNORE,
            reduction="sum",
        )
        total, count = total + float(loss), count + n
    model.train()
    return total / max(count, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="checkpoint with model + config")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chat", type=Path, help="extra conversation rows (mekong.data.chat_examples)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.base, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = GPT(GPTConfig(**cfg["model"]))
    model.load_state_dict({k: v.float() for k, v in state["model"].items()})
    model.to(device).train()
    tok = BPETokenizer.load(Path(cfg["tokenizer"]))
    pad = tok.special_ids["<|pad|>"]

    train: list[tuple[list[int], list[int]]] = []
    held: list[tuple[list[int], list[int]]] = []
    dropped = 0
    examples = load_examples(REWRITES, SOURCES)
    if args.chat:
        examples += load_chat_examples(args.chat)
    for ex in examples:
        enc = encode(ex, tok, model.cfg.seq_len)
        if enc is None:
            dropped += 1
            continue
        (held if is_heldout(ex.doc_id) else train).append(enc)
    steps = args.epochs * math.ceil(len(train) / args.batch_size)
    print(f"train {len(train)}  heldout {len(held)}  dropped (too long) {dropped}  steps {steps}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    args.run.mkdir(parents=True, exist_ok=True)
    log = (args.run / "log.jsonl").open("a", encoding="utf-8")
    best = heldout_loss(model, held, pad, device)
    print(f"epoch 0  heldout {best:.4f}")
    log.write(json.dumps({"epoch": 0, "heldout": best}) + "\n")
    best = math.inf  # the base model is the reference, not a candidate to keep
    rng, step, t0 = random.Random(args.seed), 0, time.time()
    for epoch in range(1, args.epochs + 1):
        for x, y in batches(train, args.batch_size, pad, rng, device):
            warm = min(1.0, (step + 1) / args.warmup_steps)
            cos = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g["lr"] = args.lr * warm * cos
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                print(
                    f"step {step}/{steps}  loss {loss.item():.4f}  {time.time() - t0:.0f}s",
                    flush=True,
                )
        h = heldout_loss(model, held, pad, device)
        print(f"epoch {epoch}  heldout {h:.4f}", flush=True)
        log.write(json.dumps({"epoch": epoch, "step": step, "heldout": h}) + "\n")
        log.flush()
        if h < best:
            best = h
            torch.save(
                {
                    "model": {k: v.bfloat16() for k, v in model.state_dict().items()},
                    "config": cfg,
                    "step": step,
                    "sft_epoch": epoch,
                },
                args.run / "checkpoint.pt",
            )


if __name__ == "__main__":
    main()
