# Phase 03: BPE tokenizer from scratch
**Priority:** High. **Status:** Todo. **Core typed by the learner.**

## Requirements
- Byte-level BPE (never fails on unknown text), regex pre-split on spaces/punctuation.
- Vocab 16,384 (fits uint16); special tokens `<|bos|>`, `<|eos|>`.
- Train on a 50–100MB sample; encode/decode round-trip must be exact.
- Fast path: the naive merge loop is for learning; add an incremental pair-count version.

## Files
- `src/mekong/tokenizer/bpe.py`, `tests/test_bpe.py`.

## Measure
- Tokens per word on Vietnamese val text (compression); compare vocab 8k/16k/32k.
- Share of Vietnamese syllables that are a single token.

## Success
- Round-trip test passes on 10k random docs; training 16k vocab < 30 min locally.
