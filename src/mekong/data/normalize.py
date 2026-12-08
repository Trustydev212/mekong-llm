"""Text normalization for Vietnamese pretraining data.

Goal: the same visible text must always become the same string of code points,
so the tokenizer never learns two versions of one word.
"""

from __future__ import annotations

import re
import unicodedata

# Characters with no width that silently split words (zero-width space/joiners, BOM).
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))
_MULTI_SPACE = re.compile(r" {2,}")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def _clean_char(ch: str) -> str:
    """Map one character to its cleaned form (rules 3 and 5)."""
    if ch == "\n":
        return ch
    if ch == "\t" or unicodedata.category(ch) == "Zs":
        return " "  # tab, non-breaking space, em space, ... -> normal space
    if unicodedata.category(ch) == "Cc":
        return ""  # control characters are noise
    return ch


def normalize_text(text: str) -> str:
    """Return a clean, canonical version of ``text``.

    Rules (each one has a test in tests/test_normalize.py):
    1. Unicode NFC: "ế" written as e + combining marks becomes one code point.
    2. Line breaks: "\\r\\n" and "\\r" become "\\n".
    3. Tabs and unusual spaces (e.g. non-breaking space U+00A0) become a normal space.
    4. Zero-width characters (U+200B, U+200C, U+200D, U+FEFF) are removed.
    5. Other control characters (Unicode category "Cc") are removed, except "\\n".
    6. Runs of spaces become one space; spaces at the start/end of each line are removed.
    7. Three or more line breaks become two (keep paragraphs, drop big gaps).
    8. Leading/trailing whitespace of the whole text is removed.

    Order matters: line breaks are unified before control characters are dropped
    ("\\r" is itself a control character), and lines are trimmed before blank lines
    are collapsed (a line holding only spaces must count as blank).

    Old-style vs new-style tone placement ("hoà" vs "hòa") is NOT changed:
    both are valid spellings, and rewriting them is a separate, risky decision.
    """
    text = unicodedata.normalize("NFC", text)  # rule 1
    text = text.replace("\r\n", "\n").replace("\r", "\n")  # rule 2
    text = text.translate(_ZERO_WIDTH)  # rule 4
    text = "".join(_clean_char(ch) for ch in text)  # rules 3 and 5
    lines = (_MULTI_SPACE.sub(" ", line).strip(" ") for line in text.split("\n"))  # rule 6
    text = _MANY_NEWLINES.sub("\n\n", "\n".join(lines))  # rule 7
    return text.strip()  # rule 8
