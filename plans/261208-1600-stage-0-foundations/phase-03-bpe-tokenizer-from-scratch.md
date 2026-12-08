# Phase 03: BPE tokenizer from scratch
**Priority:** High. **Status:** Todo. **Core typed by the learner.**

## Requirements
- Byte-level BPE (never fails on unknown text), regex pre-split on spaces/punctuation.
- Vocab 8,192 for stage 0 (at 10M params a 16k vocab would be ~42% of the model, 32k ~84%); special tokens `<|bos|>`, `<|eos|>`, `<|pad|>`.
- NFC input; letter class includes `\p{M}`; digits split one by one.
- Train on a 50–100MB sample; encode/decode round-trip must be exact.
- Fast path: the naive merge loop is for learning; add an incremental pair-count version.

## Files
- `src/mekong/tokenizer/bpe.py`, `tests/test_bpe.py`.

## Measure
- Tokens per word and bytes per token on Vietnamese val text; compare vocab 4k/8k/16k.
- Compare models across tokenizers only by bits-per-byte, never per-token loss.
- Share of Vietnamese syllables that are a single token.

## Success
- Round-trip test passes on 10k random docs; training 8k vocab < 30 min locally.

## Context
- [Tokenizer research](../reports/researcher-261208-vietnamese-tokenizer-design.md)
