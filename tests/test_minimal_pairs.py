import random
from typing import ClassVar

import torch

from mekong.eval.minimal_pairs import accuracy, build, corrupt, set_tone, tone_of


def test_tone_roundtrip_and_placement() -> None:
    assert tone_of("người") == ("ngươi", "̀")
    assert set_tone("mai", "́") == "mái"
    assert set_tone("toan", "́") == "toán"
    assert set_tone("gia", "́") == "giá"
    assert set_tone("qua", "̣") == "quạ"
    assert set_tone("ngươi", "̀") == "người"
    assert set_tone("cua", "̉") == "của"
    assert set_tone("gì", "") == "gi"
    assert set_tone("Việt", "̃") == "Viễt"


def test_corrupt_kinds_change_one_place() -> None:
    s = "Hôm nay trời đẹp nên chúng tôi dắt con chó đi chơi công viên"
    rng = random.Random(0)
    for kind in ("tone", "swap", "drop", "classifier"):
        bad = corrupt(s, kind, rng)
        assert bad is not None and bad != s
        assert len(bad.split()) == len(s.split())
    assert corrupt("123 456", "tone", rng) is None


def test_build_balanced_and_deterministic() -> None:
    text = "Hôm nay trời đẹp nên chúng tôi đi chơi ở công viên gần nhà. " * 3
    texts = [text + f"Sáng thứ {i} mẹ tôi đi chợ mua rau cải và cá tươi về nấu canh." for i in "ab"]
    a = build(iter(texts), 2, seed=1)
    b = build(iter(texts), 2, seed=1)
    assert a == b and {p["kind"] for p in a} == {
        "tone",
        "swap",
        "drop",
    }  # no classifier in this tiny text


class _Uniform(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*x.shape, 10)


class _Tok:
    special_ids: ClassVar[dict[str, int]] = {"<|eos|>": 0}

    def encode(self, s: str) -> list[int]:
        return [1 + len(w) % 9 for w in s.split()]


def test_accuracy_counts_ties_as_wrong() -> None:
    pairs = [{"kind": "swap", "good": "a bb", "bad": "bb a"}]
    acc = accuracy(_Uniform(), _Tok(), pairs, torch.device("cpu"))
    assert acc == {"swap": 0.0, "swap:bits": 0.0, "all": 0.0}
