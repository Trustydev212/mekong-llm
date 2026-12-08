# Phase 05: Transformer model
**Priority:** High. **Status:** Todo. **Core typed by the learner.**

## Architecture (modern, small)
- Token embedding (tied with output head), RMSNorm (pre-norm), RoPE, causal multi-head attention via `scaled_dot_product_attention`, SwiGLU MLP, no biases.
- Config dataclass; ~10M params: d_model 256, 6 layers, 4 heads, context 512.

## Tests
- Output shape; causality (changing token t+1 does not change logits at t); param count matches formula; loss at init ~ ln(vocab).

## Learning points
- Why pre-norm trains stably; what RoPE encodes; why tie embeddings at small scale.

## Success
- All tests pass; overfits a single batch to near-zero loss.
