"""Generate text from a checkpoint for a fixed set of Vietnamese prompts.

Usage:
    python -m mekong.eval.sample --run runs/s0-10m-seed0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mekong.model.gpt import GPT, GPTConfig
from mekong.tokenizer.bpe import BPETokenizer

PROMPTS = (
    "Hà Nội là",
    "Đồng bằng sông Cửu Long",
    "Ngày xửa ngày xưa, có một",
    "Trí tuệ nhân tạo đang",
    "Món phở",
)


def load(run: Path, device: torch.device) -> tuple[GPT, BPETokenizer]:
    state = torch.load(run / "checkpoint.pt", map_location=device, weights_only=False)
    cfg = state["config"]
    model = GPT(GPTConfig(**cfg["model"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), BPETokenizer.load(Path(cfg["tokenizer"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load(args.run, device)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    eos = tok.special_ids["<|eos|>"]
    for prompt in PROMPTS:
        idx = torch.tensor([tok.encode(prompt)], device=device)
        out = model.generate(idx, args.tokens, temperature=args.temperature, generator=gen)[
            0
        ].tolist()
        out = out[: out.index(eos, len(idx[0]))] if eos in out[len(idx[0]) :] else out
        print(f"### {prompt}\n{tok.decode(out)}\n")


if __name__ == "__main__":
    main()
