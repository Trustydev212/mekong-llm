"""Wrap a Hugging Face causal LM so our scorers (multiple choice, discourse) can rate it.

Reference models get the same prompts and the same log-likelihood rule as our models.

Usage:
    python -m mekong.eval.hf_reference --model NlpHUST/gpt2-vietnamese --items data/eval/*.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


class HFTokenizer:
    """What our scorers use: ``encode`` (no special tokens) and the separator id."""

    def __init__(self, tok) -> None:
        self.tok = tok
        sep = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        self.special_ids = {"<|eos|>": sep}

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)


class HFModel(torch.nn.Module):
    """``model(ids) -> logits``, like our GPT."""

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=idx).logits


def load(name: str, device: torch.device) -> tuple[HFModel, HFTokenizer]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model = model.to(device).eval()  # type: ignore[arg-type]
    return HFModel(model), HFTokenizer(AutoTokenizer.from_pretrained(name))


def main() -> None:
    from mekong.eval.multiple_choice import evaluate

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    benches = {}
    for path in args.items:
        items = [json.loads(line) for line in path.open(encoding="utf-8")]
        benches[path.stem] = items[: args.limit] if args.limit else items
    for name in args.model:
        model, tok = load(name, device)
        for bench, items in benches.items():
            row = {"run": name, "bench": bench, **evaluate(model, tok, items, device)}
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
