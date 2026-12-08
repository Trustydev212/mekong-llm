"""Where the raw Vietnamese text comes from.

Each source records its licence so the data report can attribute it. We publish
scripts and document ids, never the text itself.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    """A Hugging Face parquet dataset with a text column."""

    name: str
    repo: str  # HF dataset repo id
    glob: str  # files inside the repo, relative path pattern
    text_column: str
    id_column: str
    licence: str
    # Per-source minimum length: Vietnamese Wikipedia is ~75% one-sentence bot stubs
    # (median ~150 chars outside the first shard), web text is not.
    min_chars: int
    extra_columns: tuple[str, ...] = ()
    # Curated sources skip the function-word rule: list-heavy articles (e.g. a list of
    # craft villages) are good text with few function words.
    check_function_words: bool = True


SOURCES: dict[str, Source] = {
    "fw2hq": Source(
        name="fw2hq",
        repo="epfml/FineWeb2-HQ",
        glob="vie_Latn/*.parquet",
        text_column="text",
        id_column="id",
        licence="ODC-By 1.0 (+ Common Crawl terms of use)",
        min_chars=300,
        extra_columns=("url", "quality_score", "minhash_cluster_size"),
    ),
    "wiki": Source(
        name="wiki",
        repo="wikimedia/wikipedia",
        glob="20231101.vi/*.parquet",
        text_column="text",
        id_column="id",
        licence="CC BY-SA 3.0 / GFDL",
        min_chars=600,
        extra_columns=("url", "title"),
        check_function_words=False,
    ),
    # Spoken-register sources, read from OPUS zips by mekong.data.opus_subtitles (the
    # HF fields below are unused). Licence status is unclear (subtitles) or
    # non-commercial (TED), so they are for internal experiments only: never in a
    # released model or dataset.
    "subs": Source(
        name="subs",
        repo="OPUS OpenSubtitles v2024 raw/vi.zip",
        glob="",
        text_column="text",
        id_column="id",
        licence="unclear; internal research use only",
        min_chars=2000,  # a film is tens of thousands of chars; shorter files are fragments
    ),
    "ted": Source(
        name="ted",
        repo="OPUS TED2020 v1 raw/vi.zip",
        glob="",
        text_column="text",
        id_column="id",
        licence="CC BY-NC-ND 4.0 (TED); evaluation only",
        min_chars=1000,
    ),
}
