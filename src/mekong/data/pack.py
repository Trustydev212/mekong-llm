"""Encode cleaned documents into one flat uint16 token file per split.

Each document is followed by <|eos|>, so the model learns where texts end.
A JSON sidecar records token count and the tokenizer hash, so a training run can
refuse data packed with a different tokenizer.

Usage:
    python -m mekong.data.pack --tokenizer tokenizer/mekong-bpe-8k.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from mekong.data.download import read_shards
from mekong.tokenizer.bpe import BPETokenizer

DTYPE = np.uint16  # vocab must stay below 65,536


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(texts: Iterable[str], tok: BPETokenizer, out: Path, chunk_tokens: int = 1 << 24) -> dict:
    """Write tokens of ``texts`` (each + EOS) to ``out``; return counts."""
    if tok.vocab_size > np.iinfo(DTYPE).max + 1:
        raise ValueError("vocabulary too large for uint16")
    out.parent.mkdir(parents=True, exist_ok=True)
    eos = tok.special_ids["<|eos|>"]
    n_tokens = n_docs = 0
    buf: list[int] = []
    with out.open("wb") as f:
        for text in texts:
            buf.extend(tok.encode(text))
            buf.append(eos)
            n_docs += 1
            if len(buf) >= chunk_tokens:
                f.write(np.asarray(buf, dtype=DTYPE).tobytes())
                n_tokens += len(buf)
                buf.clear()
        f.write(np.asarray(buf, dtype=DTYPE).tobytes())
        n_tokens += len(buf)
    return {"docs": n_docs, "tokens": n_tokens}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/clean"))
    ap.add_argument("--out", type=Path, default=Path("data/tokens"))
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    meta: dict[str, object] = {
        "tokenizer": args.tokenizer.name,
        "tokenizer_sha256": file_sha256(args.tokenizer),
        "vocab_size": tok.vocab_size,
        "dtype": np.dtype(DTYPE).name,
    }
    for split in ("train", "val"):
        texts = (str(d["text"]) for d in read_shards(args.data / split))
        counts = pack(texts, tok, args.out / f"{split}.bin")
        meta[split] = {**counts, "sha256": file_sha256(args.out / f"{split}.bin")}
        print(split, counts)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
