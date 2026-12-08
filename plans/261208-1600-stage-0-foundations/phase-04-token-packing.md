# Phase 04: Token packing
**Status:** Todo.
- Encode cleaned docs in parallel, add `<|eos|>` between docs, write `uint16` `.bin` + JSON meta (count, sha256, tokenizer hash).
- Memory-mapped random-window loader; deterministic with seed.
**Files:** `src/mekong/data/pack.py`, `src/mekong/data/loader.py`, tests.
**Success:** pack of ~200M tokens; loader throughput far above GPU need.
