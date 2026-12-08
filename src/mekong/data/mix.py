"""Mix two packed token files at a fixed token share, for data-mixture experiments.

Documents (spans ending in <|eos|>) are drawn at random, without replacement, from
each file until the mixture holds ``share`` of its tokens from ``extra``. Whichever
file runs out first is used whole and the other is subsampled, so no document is
repeated. The loader samples random windows, so document order does not matter;
kept documents stay in their original order.

Usage:
    python -m mekong.data.mix --base data/tokens --extra data/tokens-subs/train.bin \
        --share 0.1 --out data/tokens-sub10
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from mekong.data.pack import DTYPE
from mekong.tokenizer.bpe import BPETokenizer


def doc_bounds(arr: np.ndarray, eos: int) -> tuple[np.ndarray, np.ndarray]:
    """(start, end) of each document; ``end`` is the index of its EOS token."""
    ends = np.flatnonzero(arr == eos)
    return np.concatenate([[0], ends[:-1] + 1]).astype(np.int64), ends


def sample_docs(lengths: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of random documents totalling at least ``target`` tokens, sorted."""
    if target >= lengths.sum():
        return np.arange(len(lengths))
    order = rng.permutation(len(lengths))
    n = int(np.searchsorted(np.cumsum(lengths[order]), target)) + 1
    return np.sort(order[:n])


def mix(base: Path, extra: Path, eos: int, share: float, seed: int, out: Path) -> dict[str, object]:
    if not 0 < share < 1:
        raise ValueError("share must be in (0, 1)")
    rng = np.random.default_rng(seed)
    arrs = [np.memmap(p, dtype=DTYPE, mode="r") for p in (base, extra)]
    bounds = [doc_bounds(a, eos) for a in arrs]
    lengths = [e - s + 1 for s, e in bounds]
    n_base, n_extra = (int(x.sum()) for x in lengths)
    if n_extra / (n_base + n_extra) >= share:  # extra is plentiful: keep all base
        targets = (n_base, int(share * n_base / (1 - share)))
    else:  # extra is scarce: keep all of it
        targets = (int(n_extra * (1 - share) / share), n_extra)
    out.mkdir(parents=True, exist_ok=True)
    kept = []
    with (out / "train.bin").open("wb") as f:
        for arr, (starts, ends), lens, target in zip(arrs, bounds, lengths, targets, strict=True):
            idx = sample_docs(lens, target, rng)
            for i in idx:
                f.write(np.asarray(arr[starts[i] : ends[i] + 1]).tobytes())
            kept.append(int(lens[idx].sum()))
    return {
        "share": share,
        "seed": seed,
        "base_tokens": kept[0],
        "extra_tokens": kept[1],
        "actual_share": kept[1] / sum(kept),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path("data/tokens"), help="dir with train.bin")
    ap.add_argument("--extra", type=Path, required=True, help="token file to mix in")
    ap.add_argument("--share", type=float, required=True)
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    eos = tok.special_ids["<|eos|>"]
    report = mix(args.base / "train.bin", args.extra, eos, args.share, args.seed, args.out)
    for p in args.base.glob("val*.bin"):  # validation is shared, never mixed
        shutil.copy(p, args.out / p.name)
    meta = json.loads((args.base / "meta.json").read_text(encoding="utf-8"))
    meta["mix"] = {"extra": str(args.extra), **report}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
