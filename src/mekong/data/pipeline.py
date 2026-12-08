"""Clean raw shards: normalize -> filter -> exact dedup -> near dedup -> split.

Two passes keep memory small: pass 1 streams documents, writes survivors to a
temporary shard set and keeps only their MinHash signatures; pass 2 drops the
near-duplicates and writes the train/val split.

Usage:
    python -m mekong.data.pipeline --sources wiki fw2hq
Earlier sources win ties, so list curated sources (wiki) before web copies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mekong.data.dedup import MinHasher, exact_key, lsh_duplicates
from mekong.data.download import read_shards, write_shards
from mekong.data.filters import FilterConfig, reject_reason
from mekong.data.normalize import normalize_text
from mekong.data.sources import SOURCES

VAL_PER_MILLE = 5  # 0.5% of documents go to validation


def is_val(doc_id: str) -> bool:
    """Deterministic split by document id, so a document never changes side."""
    return int(hashlib.sha1(doc_id.encode("utf-8")).hexdigest(), 16) % 1000 < VAL_PER_MILLE


_hasher: MinHasher | None = None


def _init_worker(seed: int) -> None:
    global _hasher
    _hasher = MinHasher(seed=seed)


Item = tuple[object, str, FilterConfig]  # (doc id, raw text, filter config)
Prepared = tuple[object, str, str | None, np.ndarray | None]  # (id, text, reason, signature)


def _prepare(item: Item) -> Prepared:
    """Per-document work that needs no shared state: normalize, filter, MinHash."""
    doc_id, raw_text, cfg = item
    text = normalize_text(raw_text)
    reason = reject_reason(text, cfg)
    assert _hasher is not None
    return doc_id, text, reason, (None if reason else _hasher.signature(text))


def _prepared(items: Iterator[Item], seed: int, workers: int) -> Iterator[Prepared]:
    """Map ``_prepare`` over items in input order, across processes when workers > 1."""
    if workers <= 1:
        _init_worker(seed)
        yield from map(_prepare, items)
        return
    with Pool(workers, initializer=_init_worker, initargs=(seed,)) as pool:
        yield from pool.imap(_prepare, items, chunksize=64)


def run(sources: list[str], raw: Path, out: Path, seed: int, workers: int = 1) -> dict[str, object]:
    """Clean ``sources``; output is identical for any ``workers`` (order is preserved)."""
    tmp = out / "_pass1"
    seen_exact: set[str] = set()
    sigs: list[np.ndarray] = []
    stats: dict[str, Counter[str]] = {s: Counter() for s in sources}
    chars: dict[str, Counter[str]] = {s: Counter() for s in sources}
    rng = random.Random(seed)
    rejected_samples: list[dict[str, str]] = []

    def survivors():
        for name in sources:
            src = SOURCES[name]
            cfg = replace(
                FilterConfig(),
                min_chars=src.min_chars,
                min_stopwords=FilterConfig.min_stopwords if src.check_function_words else 0.0,
            )
            items = ((d["id"], str(d["text"]), cfg) for d in read_shards(raw / name))
            for doc_id, text, reason, sig in _prepared(items, seed, workers):
                if reason is None:
                    key = exact_key(text)
                    reason = "exact_duplicate" if key in seen_exact else None
                    seen_exact.add(key)
                stats[name]["seen"] += 1
                chars[name]["seen"] += len(text)
                if reason:
                    stats[name][reason] += 1
                    chars[name][reason] += len(text)
                    if rng.random() < 0.002:
                        rejected_samples.append(
                            {"source": name, "reason": reason, "text": text[:600]}
                        )
                    continue
                assert sig is not None
                sigs.append(sig)
                yield {"id": doc_id, "source": name, "text": text}

    write_shards(survivors(), tmp, target_chars=1 << 62)
    is_dup = lsh_duplicates(np.stack(sigs)) if sigs else []

    def final(split_val: bool):
        for i, doc in enumerate(read_shards(tmp)):
            name = str(doc["source"])
            if is_dup[i]:
                if not split_val:  # count once
                    stats[name]["near_duplicate"] += 1
                    chars[name]["near_duplicate"] += len(str(doc["text"]))
                continue
            if is_val(str(doc["id"])) == split_val:
                if not split_val:
                    stats[name]["kept"] += 1
                    chars[name]["kept"] += len(str(doc["text"]))
                yield doc

    manifests = {
        "train": write_shards(final(False), out / "train", target_chars=1 << 62),
        "val": write_shards(final(True), out / "val", target_chars=1 << 62),
    }
    for p in tmp.glob("*"):
        p.unlink()
    tmp.rmdir()
    with (out / "rejected_samples.jsonl").open("w", encoding="utf-8") as f:
        for r in rejected_samples:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {
        "seed": seed,
        "sources": sources,
        "docs": {k: dict(v) for k, v in stats.items()},
        "chars": {k: dict(v) for k, v in chars.items()},
        "train": {k: manifests["train"][k] for k in ("docs", "chars")},
        "val": {k: manifests["val"][k] for k in ("docs", "chars")},
    }
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", nargs="+", choices=sorted(SOURCES), required=True)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/clean"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    report = run(args.sources, args.raw, args.out, args.seed, args.workers)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
