"""Download a deterministic sample of a source into gzip JSONL shards.

Only the needed parquet columns are fetched (FineWeb2-HQ files also hold large
embedding vectors we do not need). Files are visited in a seeded order, so the
same seed and target always give the same documents.

Usage:
    python -m mekong.data.download --source fw2hq --target-chars 600_000_000
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections.abc import Iterator
from pathlib import Path

from mekong.data.sources import SOURCES, Source

SHARD_DOCS = 50_000


def list_files(source: Source, seed: int) -> list[str]:
    """Source files in a seeded, reproducible order."""
    from huggingface_hub import HfFileSystem

    files = sorted(HfFileSystem().glob(f"datasets/{source.repo}/{source.glob}"))
    random.Random(seed).shuffle(files)
    return files


def iter_documents(source: Source, seed: int) -> Iterator[dict[str, object]]:
    """Yield documents as dicts with id, text, source and extra metadata."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    cols = [source.id_column, source.text_column, *source.extra_columns]
    for path in list_files(source, seed):
        with fs.open(path, "rb", block_size=8 << 20) as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                for row in pf.read_row_group(rg, columns=cols).to_pylist():
                    doc = {k: row[k] for k in source.extra_columns}
                    doc["id"] = f"{source.name}:{row[source.id_column]}"
                    doc["text"] = row[source.text_column]
                    doc["source"] = source.name
                    yield doc


def write_shards(
    docs: Iterator[dict[str, object]], out_dir: Path, target_chars: int
) -> dict[str, object]:
    """Write docs to shards until ``target_chars`` of text; return a manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, object]] = []
    n_docs = n_chars = 0
    buf: list[str] = []

    def flush() -> None:
        path = out_dir / f"shard-{len(shards):05d}.jsonl.gz"
        data = "".join(buf).encode("utf-8")
        with gzip.open(path, "wb", compresslevel=6) as f:
            f.write(data)
        shards.append(
            {"file": path.name, "docs": len(buf), "sha256": hashlib.sha256(data).hexdigest()}
        )
        buf.clear()

    for doc in docs:
        buf.append(json.dumps(doc, ensure_ascii=False) + "\n")
        n_docs += 1
        n_chars += len(str(doc["text"]))
        if len(buf) >= SHARD_DOCS:
            flush()
        if n_chars >= target_chars:
            break
    if buf:
        flush()
    return {"docs": n_docs, "chars": n_chars, "shards": shards}


def read_shards(in_dir: Path) -> Iterator[dict[str, object]]:
    """Read back every document of a shard directory, in order."""
    for path in sorted(in_dir.glob("shard-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--target-chars", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    source = SOURCES[args.source]
    out_dir = args.out / source.name
    manifest = write_shards(iter_documents(source, args.seed), out_dir, int(args.target_chars))
    manifest.update(source=source.name, repo=source.repo, licence=source.licence, seed=args.seed)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{source.name}: {manifest['docs']:,} docs, {manifest['chars']:,} chars -> {out_dir}")


if __name__ == "__main__":
    main()
