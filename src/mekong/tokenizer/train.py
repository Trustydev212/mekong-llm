"""Train the BPE tokenizer on a sample of the cleaned corpus and report its quality.

Usage:
    python -m mekong.tokenizer.train --vocab-size 8192 --sample-chars 1e8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Iterator
from pathlib import Path

from mekong.data.download import read_shards
from mekong.tokenizer.bpe import BPETokenizer, train_bpe


def sample_texts(train_dir: Path, rate: float, seed: int) -> Iterator[str]:
    """Docs chosen by a hash of their id, so every source is sampled at the same rate."""
    cutoff = int(rate * 2**32)
    for doc in read_shards(train_dir):
        h = hashlib.sha1(f"{seed}:{doc['id']}".encode()).digest()
        if int.from_bytes(h[:4], "little") < cutoff:
            yield str(doc["text"])


def evaluate(tok: BPETokenizer, texts: list[str]) -> dict[str, float]:
    """Compression metrics on held-out text.

    - tokens_per_word: tokens per whitespace-separated word (a Vietnamese syllable)
    - bytes_per_token: UTF-8 bytes per token (higher = more compression)
    - single_token_syllables: share of syllable occurrences encoded as one token
    """
    n_tok = n_words = n_bytes = single = n_syll = 0
    for t in texts:
        ids = tok.encode(t)
        n_tok += len(ids)
        words = t.split()
        n_words += len(words)
        n_bytes += len(t.encode("utf-8"))
        for w in words:
            if w.isalpha():
                n_syll += 1
                single += len(tok.encode(" " + w)) == 1
    return {
        "tokens_per_word": n_tok / max(1, n_words),
        "bytes_per_token": n_bytes / max(1, n_tok),
        "single_token_syllables": single / max(1, n_syll),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/clean"))
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--sample-chars", type=float, default=1e8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    report = json.loads((args.data / "report.json").read_text(encoding="utf-8"))
    rate = min(1.0, args.sample_chars / report["train"]["chars"])
    texts = list(sample_texts(args.data / "train", rate, args.seed))
    t0 = time.time()
    tok = train_bpe(texts, args.vocab_size)
    secs = time.time() - t0
    out = args.out or Path(f"tokenizer/mekong-bpe-{args.vocab_size // 1024}k.json")
    tok.save(out)

    val = [str(d["text"]) for d in read_shards(args.data / "val")]
    metrics = evaluate(tok, val)
    result = {
        "vocab_size": tok.vocab_size,
        "train_docs": len(texts),
        "train_chars": sum(map(len, texts)),
        "train_seconds": round(secs, 1),
        "seed": args.seed,
        **{k: round(v, 4) for k, v in metrics.items()},
    }
    out.with_suffix(".metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
