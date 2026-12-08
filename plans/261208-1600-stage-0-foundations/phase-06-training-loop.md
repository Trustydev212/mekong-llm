# Phase 06: Training loop
**Status:** Todo.
- AdamW (no decay on norms/embeddings), warmup + cosine/linear decay, grad clipping, bf16 autocast, `torch.compile`.
- Periodic val loss, checkpoint save/resume (exact resume test), JSONL logs, tokens/sec and MFU.
- Config file per run; seed controls data order and init.
**Success:** 10M model trains ~200M tokens on RTX 4070 SUPER in under ~1h; resume gives identical loss curve.
