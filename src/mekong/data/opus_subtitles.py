"""Turn an OPUS ``raw`` zip (OpenSubtitles, TED2020) into raw shards for the pipeline.

OPUS ``raw`` files are XML: one ``<s>`` element per subtitle cue, with ``<time>`` markers
and the untokenized text in between. One document = one film (or one talk); its cues
become lines, so dialogue keeps its turn structure.

A film often has several uploaded subtitle versions. Keeping all of them would put
near-copies in training, so ``--one-per-folder`` keeps only the largest file in each
film folder; the pipeline's MinHash pass removes what is left.

Usage:
    python -m mekong.data.opus_subtitles --zip vi.zip --name subs --one-per-folder
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

from mekong.data.download import write_shards

# Cues that carry no dialogue: sound/music descriptions and uploader credits.
_SOUND_CUE = re.compile(r"^[\[(♪#].*[\])♪#]$")
_SPEAKER = re.compile(r"^\[[^\]]{1,40}\]\s*")  # "[Ewan] Hello" -> "Hello"
_TAGS = re.compile(r"</?[a-zA-Z][^>]*>|\{\\[^}]*\}")  # <i>, <font ...>, {\an8}
_CREDIT = re.compile(
    r"https?://|www\.|\.(com|net|org|vn)\b|phụ đề|biên dịch|dịch bởi|subscene|opensubtitles|"
    r"sub by|subtitle",
    re.IGNORECASE,
)


def clean_cue(text: str) -> str:
    """One subtitle cue -> one clean line ('' if the cue should be dropped)."""
    text = " ".join(_TAGS.sub("", text).split())
    if not text or _SOUND_CUE.match(text) or _CREDIT.search(text):
        return ""
    text = _SPEAKER.sub("", text)
    return text.lstrip("-–— ").strip()


def cues(xml_bytes: bytes) -> list[str]:
    """Clean lines of one OPUS raw XML document, in order."""
    root = ElementTree.fromstring(xml_bytes)
    lines = (clean_cue("".join(s.itertext())) for s in root.iter("s"))
    return [ln for ln in lines if ln]


def pick_files(infos: list[zipfile.ZipInfo], one_per_folder: bool) -> list[zipfile.ZipInfo]:
    """XML members to read, in name order; optionally only the largest per folder."""
    xml = sorted((i for i in infos if i.filename.endswith(".xml")), key=lambda i: i.filename)
    if not one_per_folder:
        return xml
    best: dict[str, zipfile.ZipInfo] = {}
    for info in xml:
        folder = info.filename.rsplit("/", 1)[0]
        if folder not in best or info.file_size > best[folder].file_size:
            best[folder] = info
    return sorted(best.values(), key=lambda i: i.filename)


def iter_documents(zip_path: Path, name: str, one_per_folder: bool) -> Iterator[dict[str, object]]:
    with zipfile.ZipFile(zip_path) as z:
        for info in pick_files(z.infolist(), one_per_folder):
            try:
                lines = cues(z.read(info))
            except ElementTree.ParseError:
                continue  # a handful of OPUS files are truncated
            if lines:
                yield {"id": f"{name}:{info.filename}", "text": "\n".join(lines)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--name", required=True, help="source name, e.g. subs or ted")
    ap.add_argument("--one-per-folder", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    out_dir = args.out / args.name
    manifest = write_shards(
        iter_documents(args.zip, args.name, args.one_per_folder), out_dir, target_chars=1 << 62
    )
    manifest.update(source=args.name, zip=args.zip.name, one_per_folder=args.one_per_folder)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{args.name}: {manifest['docs']:,} docs, {manifest['chars']:,} chars -> {out_dir}")


if __name__ == "__main__":
    main()
