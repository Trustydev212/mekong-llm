"""Random training windows from a packed token file.

The file is memory-mapped, so a 500 MB token file costs no RAM until read.
Each batch picks random start positions; the target is the input shifted by one
token (predict the next token). A seeded generator makes batches reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TokenWindows:
    def __init__(self, path: Path, seq_len: int, seed: int = 0) -> None:
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.tokens) <= seq_len + 1:
            raise ValueError(f"{path} has too few tokens for seq_len={seq_len}")
        self.seq_len = seq_len
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.tokens)

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (inputs, targets), both int64 of shape [batch_size, seq_len]."""
        high = len(self.tokens) - self.seq_len - 1
        starts = torch.randint(0, high + 1, (batch_size,), generator=self.gen).tolist()
        rows = np.stack([self.tokens[s : s + self.seq_len + 1] for s in starts]).astype(np.int64)
        t = torch.from_numpy(rows)
        return t[:, :-1], t[:, 1:]


def check_meta(token_dir: Path, tokenizer_sha256: str) -> dict:
    """Load meta.json and fail loudly if the data was packed with another tokenizer."""
    meta = json.loads((token_dir / "meta.json").read_text(encoding="utf-8"))
    if meta["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("token files were packed with a different tokenizer")
    return meta
