import unicodedata
from collections import Counter
from itertools import pairwise
from pathlib import Path

import pytest

from mekong.tokenizer.bpe import SPECIALS, BPETokenizer, pretokenize, train_bpe

CORPUS = [
    "Tiếng Việt là ngôn ngữ của người Việt. Người Việt nói tiếng Việt.",
    "Hà Nội là thủ đô. Sài Gòn là thành phố lớn nhất Việt Nam.",
    "Năm 2024 có 365 ngày, còn năm 2028 có 366 ngày!",
] * 20


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return train_bpe(CORPUS, vocab_size=256 + 60 + len(SPECIALS))


def naive_train(texts: list[str], n_merges: int) -> list[tuple[int, int]]:
    """Slow reference: recount every pair after every merge."""
    words = Counter()
    for t in texts:
        words.update(pretokenize(t))
    seqs = {w: list(w.encode("utf-8")) for w in words}
    merges = []
    for k in range(n_merges):
        pairs: Counter[tuple[int, int]] = Counter()
        for w, ids in seqs.items():
            for p in pairwise(ids):
                pairs[p] += words[w]
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], tuple(-x for x in kv[0])))[0]
        merges.append(best)
        for w, ids in seqs.items():
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best:
                    out.append(256 + k)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            seqs[w] = out
    return merges


def test_pretokenize_keeps_syllables_and_splits_digits() -> None:
    assert pretokenize("Xin chào, năm 2024!") == [
        "Xin",
        " chào",
        ",",
        " năm",
        " ",
        "2",
        "0",
        "2",
        "4",
        "!",
    ]


def test_pretokenize_nfd_input_is_not_split_at_diacritics() -> None:
    assert pretokenize(unicodedata.normalize("NFD", "tiếng Việt")) == ["tiếng", " Việt"]


def test_fast_training_matches_naive_reference(tok: BPETokenizer) -> None:
    assert tok.merges == naive_train(CORPUS, 60)


def test_vocab_size_and_special_ids(tok: BPETokenizer) -> None:
    assert tok.vocab_size == 256 + 60 + 3
    assert tok.special_ids == {"<|bos|>": 316, "<|eos|>": 317, "<|pad|>": 318}


@pytest.mark.parametrize(
    "text",
    [
        "Tiếng Việt",
        "Một câu hoàn toàn mới chưa thấy: Đà Lạt 1.500m",
        "emoji 🌾 và 中文",
        "",
        "  \n\n ",
    ],
)
def test_round_trip(tok: BPETokenizer, text: str) -> None:
    assert tok.decode(tok.encode(text)) == text


def test_nfd_input_decodes_to_nfc(tok: BPETokenizer) -> None:
    nfd = unicodedata.normalize("NFD", "Người Việt")
    assert tok.decode(tok.encode(nfd)) == "Người Việt"


def test_frequent_words_become_single_tokens(tok: BPETokenizer) -> None:
    assert len(tok.encode(" Việt")) == 1
    assert len(tok.encode("2024")) == 4  # digits are never merged


def test_bos_eos(tok: BPETokenizer) -> None:
    ids = tok.encode("Hà Nội", bos=True, eos=True)
    assert ids[0] == tok.special_ids["<|bos|>"] and ids[-1] == tok.special_ids["<|eos|>"]
    assert tok.decode(ids) == "<|bos|>Hà Nội<|eos|>"


def test_save_load_identical(tok: BPETokenizer, tmp_path: Path) -> None:
    path = tmp_path / "tok.json"
    tok.save(path)
    again = BPETokenizer.load(path)
    text = "Người Việt nói tiếng Việt ở Hà Nội."
    assert again.encode(text) == tok.encode(text)


def test_training_is_deterministic() -> None:
    a = train_bpe(CORPUS, vocab_size=300)
    b = train_bpe(list(CORPUS), vocab_size=300)
    assert a.merges == b.merges
