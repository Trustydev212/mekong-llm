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

    def __init__(self, tok, vocab_size: int) -> None:
        self.tok = tok
        # Some tokenizers declare a separator the model has no embedding for
        # (NlpHUST/gpt2-vietnamese: id 50257 with 50,257 rows), so take the first id that exists.
        names = ("<|endoftext|>", "<s>")
        cands = [tok.bos_token_id, tok.eos_token_id] + [tok.convert_tokens_to_ids(n) for n in names]
        sep = next(c for c in cands if c is not None and 0 <= c < vocab_size)
        self.special_ids = {"<|eos|>": sep}

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)


class HFModel(torch.nn.Module):
    """``model(ids) -> logits``, like our GPT."""

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        cfg = model.config
        limit = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None)
        self.max_len = int(limit or 4096)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # Longer than the model's positions (GPT-2: 1,024): read the last max_len tokens and pad
        # the front of the logits, so the scored positions (the answer, at the end) still line up.
        t = idx.shape[1]
        if t <= self.max_len:
            return self.model(input_ids=idx).logits
        tail = self.model(input_ids=idx[:, -self.max_len :]).logits
        pad = tail.new_zeros(idx.shape[0], t - self.max_len, tail.shape[-1])
        return torch.cat([pad, tail], dim=1)


def load(name: str, device: torch.device) -> tuple[HFModel, HFTokenizer]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model = model.to(device).eval()  # type: ignore[arg-type,unused-ignore]
    tok = HFTokenizer(AutoTokenizer.from_pretrained(name), model.config.vocab_size)
    return HFModel(model), tok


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
