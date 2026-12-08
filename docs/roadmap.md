# Roadmap

Each stage has a **gate**: we only move on when the gate is passed.

| Stage | Size | What we learn | Gate to pass | Compute |
|---|---|---|---|---|
| 0 | ~10M | BPE tokenizer, data packing, transformer, AdamW, LR schedule, eval | Model writes readable Vietnamese; val loss beats a bigram baseline | Local GPU (RTX 4070 SUPER) |
| 1 | ~100M | N-gram memory, probing, ablations with noise floor | Paper results reproduce on this codebase across 3 seeds | Colab A100 |
| 2 | 10M–300M | Scaling laws, muP-style LR transfer, data mixing, SFT | Scaling fit predicts the 300M point within noise | Kaggle T4 + Colab |
| 3 | ~1B | FSDP, throughput (MFU), long runs, checkpoint recovery | Compute grant secured; stage 2 forecast says it is worth it | TRC / university GPUs / credits |

Stages beyond 1B are out of scope for an individual budget.

## Compute estimate (6 x params x tokens, ~20 tokens per param)

| Model | Tokens | A100 hours |
|---|---|---|
| 10M | 0.2B | < 1 (local) |
| 100M | 2B | ~4 |
| 1B | 20B | ~270 |
