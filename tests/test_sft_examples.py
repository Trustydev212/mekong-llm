from mekong.data.sft_examples import Example, parse_task_pairs
from mekong.train.sft import IGNORE, encode

THREE = (
    "### Yêu cầu:\nHỏi một?\n### Trả lời:\nĐáp một.\n\n"
    "### Yêu cầu:\nHỏi hai?\n### Trả lời:\nĐáp hai.\n\n"
    "### Yêu cầu:\nHỏi ba?\n### Trả lời:\nĐáp ba."
)


def test_parse_three_pairs():
    assert parse_task_pairs(THREE) == [
        ("Hỏi một?", "Đáp một."),
        ("Hỏi hai?", "Đáp hai."),
        ("Hỏi ba?", "Đáp ba."),
    ]


def test_parse_rejects_wrong_count():
    assert parse_task_pairs(THREE.rsplit("### Yêu cầu:", 1)[0]) == []


class _Tok:
    """Character-level stand-in: one id per character, bos=1, eos=2."""

    def encode(self, text, *, bos=False, eos=False):
        return ([1] if bos else []) + [ord(c) for c in text] + ([2] if eos else [])


def test_encode_masks_prompt_and_trains_answer_and_eos():
    ex = Example("d", "tasks", "abc", "q?", "xy")
    x, y = encode(ex, _Tok(), seq_len=1024)
    prompt_len = len(_Tok().encode(ex.prompt(), bos=True))
    assert len(x) == len(y)
    assert all(t == IGNORE for t in y[: prompt_len - 1])
    assert y[prompt_len - 1 :] == [ord("x"), ord("y"), 2]


def test_encode_drops_too_long():
    assert encode(Example("d", "tasks", "a" * 50, "q", "b"), _Tok(), seq_len=20) is None
