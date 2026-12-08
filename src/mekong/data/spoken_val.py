"""Spoken-register validation files: TED talks and native spontaneous speech (ViMD).

Subtitles and TED are mostly translated from other languages, so a model that gets
better on them may only have learned "translationese". ViMD transcripts are native
Vietnamese speech from all 63 provinces, labelled North / Central / South, so they
test natural spoken Vietnamese and each dialect region separately.

Both corpora are non-commercial (CC BY-NC-ND): they are only ever used to measure
models, never to train them, and their text is never redistributed.

Only the text columns of ViMD are read (the parquet files are mostly audio), using
range requests. Consecutive utterances of one speaker are joined into one document,
so the model is scored with some context instead of on isolated sentences.

Usage:
    python -m mekong.data.spoken_val --ted-zip ted_vi.zip --out data/tokens-spoken
"""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

from mekong.data.normalize import normalize_text
from mekong.data.opus_subtitles import iter_documents
from mekong.data.pack import pack
from mekong.tokenizer.bpe import BPETokenizer

VIMD = "datasets/nguyendv02/ViMD_Dataset"
VIMD_COLUMNS = ["region", "filename", "speakerID", "text"]


def speaker_documents(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    """(region, text) per run of consecutive utterances by one speaker, in file order."""
    rows = sorted(rows, key=lambda r: r["filename"])
    docs = []
    for (region, _), group in groupby(rows, key=lambda r: (r["region"], r["speakerID"])):
        text = "\n".join(normalize_text(r["text"]).strip() for r in group)
        if text.strip():
            docs.append((region, text))
    return docs


def vimd_rows(splits: tuple[str, ...] = ("valid", "test")) -> list[dict[str, str]]:
    """ViMD's held-out splits (never its train split, which ASR models are fitted on)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    rows: list[dict[str, str]] = []
    paths = sorted(p for split in splits for p in fs.glob(f"{VIMD}/data/{split}-*.parquet"))
    for path in paths:
        with fs.open(path, "rb") as f:
            rows += pq.read_table(f, columns=VIMD_COLUMNS).to_pylist()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ted-zip", type=Path, required=True, help="OPUS TED2020 raw/vi.zip")
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    ap.add_argument("--out", type=Path, default=Path("data/tokens-spoken"))
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    ted = [normalize_text(str(d["text"])) for d in iter_documents(args.ted_zip, "ted", False)]
    vimd = speaker_documents(vimd_rows())
    sets = {"ted": ted, "vimd": [t for _, t in vimd]}
    for region in ("North", "Central", "South"):
        sets[f"vimd-{region.lower()}"] = [t for r, t in vimd if r == region]
    report = {name: pack(texts, tok, args.out / f"val-{name}.bin") for name, texts in sets.items()}
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
