"""Rule-based quality filters for Vietnamese documents.

Thresholds were measured on real samples (3,000 FineWeb2-HQ docs, 2,000 Wikipedia
docs), not copied from English pipelines:
- share of letters carrying Vietnamese marks (ă â đ ê ô ơ ư or a tone): 5th
  percentile 0.235 on web text, 0.124 on Wikipedia, so 0.08 rejects only text
  that is clearly not Vietnamese;
- share of very common function words: 5th percentile 0.081 (web) / 0.123 (wiki).
The C4 "every line ends with punctuation" rule is deliberately absent: FineWeb
found it removes ~30% of good tokens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

VN_MARKED = frozenset("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
STOPWORDS = frozenset(
    [
        "và",
        "của",
        "là",
        "có",
        "không",
        "được",
        "cho",
        "các",
        "những",
        "này",
        "với",
        "một",
        "trong",
        "người",
        "đã",
        "để",
        "khi",
        "từ",
        "cũng",
        "như",
        "đến",
        "thì",
        "nhưng",
        "sẽ",
        "nhiều",
        "về",
        "theo",
        "tại",
        "hay",
        "đó",
        "ra",
        "năm",
    ]
)
REPLACEMENT_CHAR = chr(0xFFFD)
# Common words as they appear when text typed with the old VNI font encoding is read
# as Unicode: "của" -> "cuûa", "được" -> "ñöôïc". Such text is unreadable for the model.
VNI_LEGACY_WORDS = frozenset(
    ["cuûa", "vaø", "laø", "ñöôïc", "nhöõng", "ngöôøi", "khoâng", "coù", "ñaõ", "ñeå", "vôùi"]
)
# UTF-8 bytes wrongly decoded as Windows-1252/Latin-1: "ư" -> "Æ°", "ộ" -> "á»™", "đ" -> "Ä‘".
_MOJIBAKE = re.compile("Æ°|á»|áº|Ä‘|Ã[¡-¿]")
_ALLOWED_SYMBOLS = frozenset(" \n.,;:!?\"'()[]-–—…/%&+*=@#$€₫°“”‘’«»|_~^<>{}")


@dataclass(frozen=True)
class FilterConfig:
    min_chars: int = 300
    max_chars: int = 200_000
    min_vn_marked: float = 0.08
    min_stopwords: float = 0.03
    max_symbol_ratio: float = 0.10
    max_dup_line_ratio: float = 0.30
    max_mojibake_hits: int = 2
    max_vni_legacy: float = 0.01


def vn_marked_ratio(text: str) -> float:
    """Share of letters that carry a Vietnamese-specific mark."""
    letters = [c for c in text.lower() if c.isalpha()]
    return sum(c in VN_MARKED for c in letters) / len(letters) if letters else 0.0


def stopword_ratio(text: str) -> float:
    words = text.lower().split()
    return sum(w in STOPWORDS for w in words) / len(words) if words else 0.0


def vni_legacy_ratio(text: str) -> float:
    """Share of words that are VNI-encoded forms of common Vietnamese words."""
    words = text.lower().split()
    return sum(w in VNI_LEGACY_WORDS for w in words) / len(words) if words else 0.0


def symbol_ratio(text: str) -> float:
    """Share of characters that are neither letters, digits nor ordinary punctuation."""
    if not text:
        return 0.0
    odd = sum(not (c.isalnum() or c in _ALLOWED_SYMBOLS) for c in text)
    return odd / len(text)


def dup_line_ratio(text: str) -> float:
    """Share of non-empty lines that repeat an earlier line (menus, footers)."""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    return 1 - len(set(lines)) / len(lines) if lines else 0.0


def reject_reason(text: str, cfg: FilterConfig = FilterConfig()) -> str | None:
    """Return why ``text`` should be dropped, or ``None`` to keep it.

    Checks run cheapest first so most rejections cost little.
    """
    n = len(text)
    if n < cfg.min_chars:
        return "too_short"
    if n > cfg.max_chars:
        return "too_long"
    if REPLACEMENT_CHAR in text or len(_MOJIBAKE.findall(text)) > cfg.max_mojibake_hits:
        return "encoding_error"
    if vni_legacy_ratio(text) > cfg.max_vni_legacy:
        return "legacy_vni_encoding"
    if symbol_ratio(text) > cfg.max_symbol_ratio:
        return "symbols"
    if dup_line_ratio(text) > cfg.max_dup_line_ratio:
        return "repeated_lines"
    if vn_marked_ratio(text) < cfg.min_vn_marked:
        return "not_vietnamese"
    if stopword_ratio(text) < cfg.min_stopwords:
        return "few_function_words"
    return None
