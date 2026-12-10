"""Direct Preference Optimization on judged (chosen, rejected) answer pairs.

The policy starts from the SFT checkpoint; a frozen copy of it is the reference. Per pair,
loss = -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))), where each term is the
summed log-probability of the answer tokens (+ <|eos|>) given the prompt.

Usage:
    python -m mekong.train.dpo --pairs runs/dpo/pairs.jsonl --run runs/dpo/long-v1
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mekong.eval.sft_answers import load_model
from mekong.tokenizer.bpe import BPETokenizer
from mekong.train.sft import IGNORE, encode_pair


def answer_logps(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Summed log-prob of the non-ignored target tokens, one value per row."""
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        logits = model(x)
    logp = torch.log_softmax(logits.float(), -1)
    mask = y != IGNORE
    picked = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (picked * mask).sum(-1)


def pad(
    seqs: list[tuple[list[int], list[int]]], pad_id: int, device
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s[0]) for s in seqs)
    x = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), width), IGNORE, dtype=torch.long)
    for r, (xi, yi) in enumerate(seqs):
        x[r, : len(xi)], y[r, : len(yi)] = torch.tensor(xi), torch.tensor(yi)
    return x.to(device), y.to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, default=Path("runs/sft/long-v1/checkpoint.pt"))
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, cfg = load_model(args.policy, device)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    policy.train()
    tok = BPETokenizer.load(Path(cfg["tokenizer"]))
    pad_id = tok.special_ids["<|pad|>"]

    pairs = []
    for line in args.pairs.open(encoding="utf-8"):
        row = json.loads(line)
        if "chosen" not in row:
            continue
        c = encode_pair(row["prompt"], row["chosen"], tok, policy.cfg.seq_len)
        r = encode_pair(row["prompt"], row["rejected"], tok, policy.cfg.seq_len)
        if c and r:
            pairs.append((c, r))
    random.Random(args.seed).shuffle(pairs)
    steps = math.ceil(len(pairs) / args.batch_size)
    print(f"pairs {len(pairs)}  steps {steps}", flush=True)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    args.run.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(steps):
        batch = pairs[step * args.batch_size : (step + 1) * args.batch_size]
        x, y = pad([c for c, _ in batch] + [r for _, r in batch], pad_id, device)
        n = len(batch)
        with torch.no_grad():
            ref_lp = answer_logps(ref, x, y)
        pol_lp = answer_logps(policy, x, y)
        margin = (pol_lp[:n] - ref_lp[:n]) - (pol_lp[n:] - ref_lp[n:])
        loss = -F.logsigmoid(args.beta * margin).mean()
        warm = min(1.0, (step + 1) / args.warmup_steps)
        for g in opt.param_groups:
            g["lr"] = args.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 20 == 0 or step == steps - 1:
            acc = float((margin > 0).float().mean())
            print(
                f"step {step + 1}/{steps}  loss {loss.item():.4f}  pref-acc {acc:.2f}  "
                f"margin {margin.mean().item():.2f}  {time.time() - t0:.0f}s",
                flush=True,
            )
    torch.save(
        {
            "model": {k: v.bfloat16() for k, v in policy.state_dict().items()},
            "config": cfg,
            "dpo_pairs": len(pairs),
        },
        args.run / "checkpoint.pt",
    )


if __name__ == "__main__":
    main()
