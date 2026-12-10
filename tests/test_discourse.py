import torch

from mekong.eval.discourse import build, cond_logprob, doc_sentences, evaluate

S = [f"Đây là câu số {i} trong một bài viết dài về sông nước." for i in range(10)]


def test_doc_sentences_keeps_longest_adjacent_run() -> None:
    text = " ".join(S[:3]) + " Ngắn. " + " ".join(S[3:8]) + "\n" + S[8]
    assert doc_sentences(text) == S[3:8]


def test_build_kinds_and_distractors() -> None:
    texts = [" ".join(f"Bài {d} câu {s}: " + S[s] for s in range(10)) for d in range(5)]
    items = build(texts, 3, seed=0)
    assert [i["kind"] for i in items] == ["next"] * 3 + ["same"] * 3 + ["order"] * 3
    for it in items:
        if it["kind"] == "same":
            assert it["good"].split(":")[0].split()[1] == it["bad"].split(":")[0].split()[1]
        if it["kind"] == "next":
            assert it["good"].split()[1] != it["bad"].split()[1]
        assert it["good" if it["kind"] != "order" else "a"] not in ("",)


class _Bigram(torch.nn.Module):
    """Predicts token t+1 = t + 1 with high confidence."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.full((*x.shape, 20), -10.0)
        out.scatter_(-1, ((x + 1) % 20)[..., None], 10.0)
        return out


class _Tok:
    special_ids = {"<|eos|>": 0}  # noqa: RUF012

    def encode(self, s: str) -> list[int]:
        return [int(w) for w in s.split()]


def test_cond_logprob_scores_only_candidate() -> None:
    m = _Bigram()
    hit = cond_logprob(m, [0, 1], [2, 3], torch.device("cpu"))
    miss = cond_logprob(m, [0, 1], [5, 6], torch.device("cpu"))
    assert hit > -0.01 and miss < hit


def test_evaluate_order_and_next() -> None:
    items = [
        {"kind": "order", "a": "1 2", "b": "3 4"},
        {"kind": "next", "ctx": "1 2", "good": "3 4", "bad": "9 10"},
    ]
    res = evaluate(_Bigram(), _Tok(), items, torch.device("cpu"))
    assert res["order"] == 1.0 and res["next"] == 1.0
