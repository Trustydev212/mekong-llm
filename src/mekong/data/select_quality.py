"""Keep the highest-scoring documents of a packed token file, plus per-source validation files.

Documents are the spans between <|eos|> tokens. Each is decoded and scored by the cheap
quality scorer (in parallel), then the best ones are kept, in their original order, until
``target_tokens``. Validation stays unfiltered; it is also split by source (wiki / web)
so a filter that helps encyclopedic text but hurts everyday text shows up.

Usage:
    python -m mekong.data.select_quality --tokens data/tokens --scorer data/quality/scorer.pt \
        --clean-val data/clean/val --out data/tokens-edu --target-tokens 4e8
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from mekong.data.download import read_shards
from mekong.data.pack import DTYPE, pack
from mekong.data.quality import Scorer
from mekong.tokenizer.bpe import BPETokenizer

_state: dict[str, object] = {}


def _init(tokens: str, tokenizer: str, scorer: str) -> None:
    torch.set_num_threads(1)
    _state["arr"] = np.memmap(tokens, dtype=DTYPE, mode="r")
    _state["tok"] = BPETokenizer.load(Path(tokenizer))
    model = Scorer()
    model.load_state_dict(torch.load(scorer, map_location="cpu"))
    _state["model"] = model


def _score_span(bounds: tuple[np.ndarray, np.ndarray]) -> list[float]:
    arr, tok, model = _state["arr"], _state["tok"], _state["model"]
    starts, ends = bounds
    texts = [tok.decode(arr[s:e].tolist()) for s, e in zip(starts, ends, strict=True)]  # type: ignore[attr-defined,index]
    return model.score(texts)  # type: ignore[attr-defined]


def select(
    tokens: Path, tok_path: Path, scorer: Path, target: int, out: Path, workers: int
) -> dict[str, object]:
    tok = BPETokenizer.load(tok_path)
    arr = np.memmap(tokens, dtype=DTYPE, mode="r")
    ends = np.flatnonzero(arr == tok.special_ids["<|eos|>"])  # each doc ends at its EOS
    starts = np.concatenate([[0], ends[:-1] + 1])
    chunks = [(starts[i : i + 2000], ends[i : i + 2000]) for i in range(0, len(ends), 2000)]
    with Pool(workers, initializer=_init, initargs=(str(tokens), str(tok_path), str(scorer))) as p:
        scores = np.array([s for part in p.imap(_score_span, chunks) for s in part])
    lengths = ends - starts + 1  # tokens incl. EOS
    order = np.argsort(-scores, kind="stable")
    n_keep = int(np.searchsorted(np.cumsum(lengths[order]), target)) + 1
    keep = np.sort(order[:n_keep])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.bin").open("wb") as f:
        for i in keep:
            f.write(np.asarray(arr[starts[i] : ends[i] + 1]).tobytes())
    return {
        "docs": len(ends),
        "kept_docs": len(keep),
        "kept_tokens": int(lengths[keep].sum()),
        "threshold": float(scores[order[n_keep - 1]]),
        "score_quantiles": np.quantile(scores, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
        "mean_len_all": float(lengths.mean()),
        "mean_len_kept": float(lengths[keep].mean()),
    }


def split_val(clean_val: Path, tok: BPETokenizer, out: Path) -> dict[str, object]:
    """val-wiki.bin and val-web.bin from the cleaned validation shards."""
    docs = list(read_shards(clean_val))
    counts: dict[str, object] = {}
    for name, keep in (("wiki", lambda s: s == "wiki"), ("web", lambda s: s != "wiki")):
        texts = [str(d["text"]) for d in docs if keep(str(d["source"]))]
        counts[name] = pack(texts, tok, out / f"val-{name}.bin")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=Path, default=Path("data/tokens"))
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    ap.add_argument("--scorer", type=Path, default=Path("data/quality/scorer.pt"))
    ap.add_argument("--clean-val", type=Path, default=Path("data/clean/val"))
    ap.add_argument("--out", type=Path, default=Path("data/tokens-edu"))
    ap.add_argument("--target-tokens", type=float, default=4e8)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    report = select(
        args.tokens / "train.bin",
        args.tokenizer,
        args.scorer,
        int(args.target_tokens),
        args.out,
        args.workers,
    )
    shutil.copy(args.tokens / "val.bin", args.out / "val.bin")  # validation is never filtered
    meta = json.loads((args.tokens / "meta.json").read_text(encoding="utf-8"))
    meta["filtered"] = report
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    report["val_split"] = split_val(args.clean_val, tok, args.tokens)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
