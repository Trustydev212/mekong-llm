from typing import ClassVar

import torch

from mekong.eval.multiple_choice import evaluate, option_scores


class _Next(torch.nn.Module):
    """Predicts token t+1 = t + 1 with high confidence."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.full((*x.shape, 20), -10.0)
        out.scatter_(-1, ((x + 1) % 20)[..., None], 10.0)
        return out


class _Tok:
    special_ids: ClassVar[dict[str, int]] = {"<|eos|>": 0}

    def encode(self, s: str) -> list[int]:
        return [int(w) for w in s.split()]


def test_option_scores_prefers_continuation() -> None:
    s = option_scores(_Next(), _Tok(), "1 2", ["3 4", "7 8"], torch.device("cpu"))
    assert s[0][0] > s[1][0] and s[0][1] > s[1][1]


def test_evaluate_reports_chance_and_accuracy() -> None:
    items = [
        {"ctx": "1 2", "options": ["3", "9", "5", "6"], "answer": 0},
        {"ctx": "4", "options": ["9", "5"], "answer": 0},
    ]
    res = evaluate(_Next(), _Tok(), items, torch.device("cpu"))
    assert res == {"n": 2, "acc": 0.5, "acc_norm": 0.5, "chance": 0.375}
