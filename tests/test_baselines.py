import math

import numpy as np
import pytest

import mekong.eval.baselines as baselines
from mekong.eval.baselines import bigram_counts, bigram_loss, unigram_loss


def test_bigram_counts_across_chunk_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(baselines, "CHUNK", 3)
    tokens = np.array([0, 1, 0, 1, 0, 1, 0], dtype=np.uint16)
    counts = bigram_counts(tokens, 2).reshape(2, 2)
    assert counts[0, 1] == 3 and counts[1, 0] == 3 and counts.sum() == 6


def test_bigram_beats_unigram_on_predictable_sequence() -> None:
    seq = np.tile(np.array([0, 1, 2, 3], dtype=np.uint16), 500)
    assert unigram_loss(seq, seq, 4) == pytest.approx(math.log(4), rel=1e-3)
    assert bigram_loss(seq, seq, 4) < 0.01
