"""Grounded decoding: numbers and mid-sentence names may only be copied from the source.

While an answer is generated, every number and every capitalised word that is not at the start
of a sentence must be (a prefix of, while still being written) a string that occurs in the
passage or the question. A candidate token that would break this is skipped and the next most
likely token is tried. No weights change; the model only loses the option to invent a figure
or a name that the user did not give it.

This guards copying, not reasoning: a number the answer must compute (a sum, a date difference)
cannot be written unless it already appears in the source. Use it only when a passage is given.
"""

from __future__ import annotations

import re

_SPAN = re.compile(r"\d+(?:[.,]\d+)*[.,]?|\w+", re.UNICODE)
_SENTENCE_END = ".!?:\n•-–*#>"


class Grounding:
    def __init__(self, *sources: str) -> None:
        text = "\n".join(sources)
        self.numbers = {m.rstrip(".,") for m in re.findall(r"\d+(?:[.,]\d+)*", text)}
        self.words = set(re.findall(r"\w+", text, re.UNICODE))

    def _span_ok(self, span: str, closed: bool) -> bool:
        if span[0].isdigit():
            core = span.rstrip(".,")
            if closed:
                return core in self.numbers
            return any(n.startswith(core) for n in self.numbers)
        if closed:
            return span in self.words
        return any(w.startswith(span) for w in self.words)

    @staticmethod
    def _guarded(text: str, start: int, span: str) -> bool:
        """Numbers always; words only when capitalised and not sentence-initial."""
        if span[0].isdigit():
            return True
        if not span[0].isupper():
            return False
        before = text[:start].rstrip(" \t\"'“‘(")
        return bool(before) and before[-1] not in _SENTENCE_END

    def ok(self, text: str, tail: int = 48) -> bool:
        """True if every guarded span in the last ``tail`` characters is grounded."""
        if text.endswith("�"):  # incomplete UTF-8 character: judge it on the next token
            return True
        start = max(0, len(text) - tail)
        for m in _SPAN.finditer(text, start):
            if m.start() == start and start > 0:
                continue  # may be the cut-off end of a longer span
            span = m.group()
            if not self._guarded(text, m.start(), span):
                continue
            closed = m.end() < len(text)
            if not self._span_ok(span, closed):
                return False
        return True
