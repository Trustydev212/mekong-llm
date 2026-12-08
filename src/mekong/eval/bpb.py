"""Bits per byte of trained checkpoints on any packed validation files.

Usage:
    python -m mekong.eval.bpb --runs runs/abl/base-s0 runs/abl/edu-s0 \
        --val data/tokens/val.bin data/tokens/val-wiki.bin data/tokens/val-web.bin
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from mekong.model.gpt import GPT, GPTConfig
from mekong.tokenizer.bpe import BPETokenizer
from mekong.train.trainer import evaluate, val_bytes_per_token


def load_model(run: Path, device: torch.device) -> GPT:
    state = torch.load(run / "checkpoint.pt", map_location=device, weights_only=False)
    model = GPT(GPTConfig(**state["config"]["model"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--val", type=Path, nargs="+", required=True)
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    ap.add_argument("--max-tokens", type=int, default=4_000_000)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer.load(args.tokenizer)

    def amp():
        if device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    vals = {v.stem: np.memmap(v, dtype=np.uint16, mode="r") for v in args.val}
    bpts = {k: val_bytes_per_token(tok, v) for k, v in vals.items()}
    results = []
    for run in args.runs:
        model = load_model(run, device)
        row: dict[str, object] = {"run": run.name}
        for name, tokens in vals.items():
            m = evaluate(model, tokens, model.cfg.seq_len, args.max_tokens, bpts[name], device, amp)
            row[name] = round(m["val_bpb"], 5)
        results.append(row)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
