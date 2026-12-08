# Phase 02: Vietnamese text data
**Priority:** High. **Status:** Todo.

## Requirements
- ~200M tokens worth of text: Vietnamese Wikipedia + a FineWeb-2 (vie_Latn) sample.
- Unicode NFC normalization (Vietnamese has two ways to encode diacritics; must be one).
- Basic cleaning: drop too-short docs, exact-duplicate removal by hash, strip control chars.
- Deterministic train/val split by document hash (val ~0.5%).

## Files
- `src/mekong/data/download.py`, `src/mekong/data/clean.py`, `tests/test_clean.py`.

## Learning points
- Why NFC matters: "ế" can be 1 or 2 code points; tokenizer sees them as different text.
- Why split by document, not by line: avoids leaking the same article into val.

## Success
- Stats report: docs kept/rejected, chars, NFC check passes on 100%.
