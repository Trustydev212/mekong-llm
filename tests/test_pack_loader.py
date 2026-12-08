from pathlib import Path

import numpy as np
import pytest
import torch

from mekong.data.loader import TokenWindows
from mekong.data.pack import pack
from mekong.tokenizer.bpe import train_bpe

TEXTS = ["Xin chào Việt Nam.", "Hà Nội mùa thu.", "Sài Gòn mưa chiều."] * 30


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, object]:
    tok = train_bpe(TEXTS, vocab_size=300)
    path = tmp_path_factory.mktemp("tok") / "train.bin"
    counts = pack(TEXTS, tok, path, chunk_tokens=16)  # small chunks exercise flushing
    return path, (tok, counts)


def test_pack_round_trip_with_eos(packed: tuple[Path, object]) -> None:
    path, (tok, counts) = packed
    ids = np.fromfile(path, dtype=np.uint16).tolist()
    assert counts["docs"] == len(TEXTS) and counts["tokens"] == len(ids)
    eos = tok.special_ids["<|eos|>"]
    assert ids.count(eos) == len(TEXTS)
    first = ids[: ids.index(eos)]
    assert tok.decode(first) == TEXTS[0]


def test_windows_shift_by_one(packed: tuple[Path, object]) -> None:
    path, _ = packed
    x, y = TokenWindows(path, seq_len=8, seed=0).batch(4)
    assert x.shape == y.shape == (4, 8) and x.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_windows_are_reproducible(packed: tuple[Path, object]) -> None:
    path, _ = packed
    a = TokenWindows(path, seq_len=8, seed=3).batch(4)
    b = TokenWindows(path, seq_len=8, seed=3).batch(4)
    assert torch.equal(a[0], b[0])


def test_too_short_file_rejected(tmp_path: Path) -> None:
    p = tmp_path / "tiny.bin"
    np.arange(5, dtype=np.uint16).tofile(p)
    with pytest.raises(ValueError):
        TokenWindows(p, seq_len=8)


def test_parallel_pack_is_byte_identical(packed: tuple[Path, object], tmp_path: Path) -> None:
    path, (tok, counts) = packed
    out = tmp_path / "parallel.bin"
    assert pack(TEXTS, tok, out, chunk_tokens=16, workers=2) == counts
    assert out.read_bytes() == path.read_bytes()
