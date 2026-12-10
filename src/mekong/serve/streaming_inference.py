"""Token-by-token answer generation for the web chat, on CPU, with a KV cache.

The prompt uses the grounded SFT format (passage + request). Decoding guards against the
loops small models fall into, but only over the model's own output, so copying words
from the passage is never penalised:
- repetition penalty on tokens generated in the last 64 steps;
- no 4-gram may be generated twice.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from mekong.model.gpt import GPT, GPTConfig
from mekong.tokenizer.bpe import BPETokenizer


@dataclass(frozen=True)
class Settings:
    max_new: int = 300
    temperature: float = 0.0  # 0 = greedy
    top_k: int = 40
    repetition_penalty: float = 1.3
    no_repeat_ngram: int = 4


def build_prompt(passage: str, request: str) -> str:
    passage, request = passage.strip(), request.strip()
    if passage:
        return f"### Đoạn văn:\n{passage}\n\n### Yêu cầu:\n{request}\n### Trả lời:\n"
    return f"### Yêu cầu:\n{request}\n### Trả lời:\n"


class Engine:
    def __init__(self, checkpoint: Path, tokenizer: Path, threads: int) -> None:
        torch.set_num_threads(threads)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = GPT(GPTConfig(**state["config"]["model"]))
        self.model.load_state_dict({k: v.float() for k, v in state["model"].items()})
        self.model.eval()
        self.tok = BPETokenizer.load(tokenizer)
        self.eos = self.tok.special_ids["<|eos|>"]
        self.name = checkpoint.parent.name

    def fit_prompt(self, passage: str, request: str, max_new: int) -> tuple[list[int], bool]:
        """Encode the prompt, cutting the passage's end until it fits; returns (ids, cut)."""
        budget = self.model.cfg.seq_len - max_new
        ids = self.tok.encode(build_prompt(passage, request), bos=True)
        cut = False
        while len(ids) > budget and passage:
            passage = passage[: int(len(passage) * 0.85)]
            ids = self.tok.encode(build_prompt(passage, request), bos=True)
            cut = True
        return ids[-budget:], cut

    @torch.inference_mode()
    def stream(self, ids: list[int], s: Settings, seed: int = 0) -> Iterator[str]:
        """Yield text pieces as they are generated."""
        model, cache = self.model, self.model.new_cache()
        gen = torch.Generator().manual_seed(seed)
        logits = model(torch.tensor([ids]), cache=cache)[0, -1].float()
        out: list[int] = []
        sent = ""
        for _ in range(s.max_new):
            logits = self._guard(logits, out, s)
            if s.temperature <= 0:
                nxt = int(logits.argmax())
            else:
                lg = logits / s.temperature
                kth = torch.topk(lg, s.top_k).values[-1]
                lg = lg.masked_fill(lg < kth, float("-inf"))
                nxt = int(torch.multinomial(torch.softmax(lg, -1), 1, generator=gen))
            if nxt == self.eos:
                break
            out.append(nxt)
            text = self.tok.decode(out)
            if "\n###" in text:
                text = text.split("\n###")[0]
                if len(text) > len(sent):
                    yield text[len(sent) :]
                return
            # Hold back an incomplete UTF-8 character until its remaining bytes arrive.
            if not text.endswith("\ufffd") and len(text) > len(sent):
                yield text[len(sent) :]
                sent = text
            logits = model(torch.tensor([[nxt]]), cache=cache)[0, -1].float()

    @staticmethod
    def _guard(logits: torch.Tensor, out: list[int], s: Settings) -> torch.Tensor:
        logits = logits.clone()
        for t in set(out[-64:]):
            logits[t] = (
                logits[t] / s.repetition_penalty
                if logits[t] > 0
                else logits[t] * s.repetition_penalty
            )
        n = s.no_repeat_ngram
        if len(out) >= n - 1:
            prefix = tuple(out[len(out) - (n - 1) :])
            for i in range(len(out) - n + 1):
                if tuple(out[i : i + n - 1]) == prefix:
                    logits[out[i + n - 1]] = float("-inf")
        return logits
