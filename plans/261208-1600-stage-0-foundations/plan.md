# Stage 0: Foundations (~10M model)

**Goal:** a ~10M-parameter Vietnamese LM, fully written from scratch, trained on the local GPU.
**Gate:** val loss clearly beats a bigram baseline; samples are readable Vietnamese.
**Who writes what:** the learner types the core (tokenizer merge loop, attention, training step); Claude writes plumbing (download, logging, CI) and reviews every PR.

| # | Phase | Owner (core) | Status |
|---|---|---|---|
| 01 | [Tooling and CI](phase-01-tooling-and-ci.md) | Claude | Done |
| 02 | [Vietnamese text data](phase-02-vietnamese-text-data.md) | Claude + learner | Done (see docs/results/data-stage-0.md) |
| 03 | [BPE tokenizer from scratch](phase-03-bpe-tokenizer-from-scratch.md) | Learner | Done (see docs/results/tokenizer-stage-0.md) |
| 04 | [Token packing](phase-04-token-packing.md) | Claude | Done (213.7M train / 1.1M val tokens) |
| 05 | [Transformer model](phase-05-transformer-model.md) | Learner | Done |
| 06 | [Training loop](phase-06-training-loop.md) | Learner + Claude | Done |
| 07 | [Evaluation and sampling](phase-07-evaluation-and-sampling.md) | Learner | Done, gate passed (docs/results/stage-0.md) |

**Rules for every phase**
- One branch and one PR per phase; CI (ruff, mypy, pytest) must pass.
- Each module has unit tests written before or with the code.
- Numbers go in `docs/results/` with seed, config and commit hash.

**Dependencies:** 02 -> 03 -> 04 -> 06; 05 can start in parallel with 03.
