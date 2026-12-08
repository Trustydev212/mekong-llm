# Stage 0 result: Mekong 10M

**Gate passed.** Val loss beats the bigram baseline by a wide margin and samples are fluent Vietnamese.

## Setup
- Model: 10,059,840 params (d_model 320, 6 layers, 5 heads, SwiGLU 864, RoPE, RMSNorm, tied embeddings), context 512.
- Data: 213.7M train tokens (FineWeb2-HQ vi + Wikipedia vi), 8k BPE. See `data-stage-0.md`, `tokenizer-stage-0.md`.
- Training: 6,103 steps x 64 x 512 = 200M tokens (~0.94 epoch), AdamW (0.9, 0.95), lr 2e-3, warmup 200, cosine to 10%, wd 0.1, clip 1.0, bf16.
- Hardware: RTX 4070 SUPER, ~233k tokens/s, ~15 min per run. `torch.compile` unavailable on Windows (no Triton).

## Validation (full val split, 1.11M tokens)
| Model | Val loss (nats/token) | Val bits per byte |
|---|---|---|
| Unigram counts | 7.221 | 2.200 |
| Bigram counts | 4.886 | 1.488 |
| **Mekong 10M, seed 0** | 3.302 | 1.0057 |
| **Mekong 10M, seed 1** | 3.316 | 1.0101 |
| **Mekong 10M, seed 2** | 3.288 | 1.0014 |
| **Mean ± sd (3 seeds)** | **3.302 ± 0.014** | **1.0057 ± 0.0043** |

Noise floor: seed-to-seed spread is 0.009 bpb. A change must beat this to count as an improvement.

Val bpb over training (seed 0): 1.453 (step 250), 1.160 (1,250), 1.096 (2,250), 1.059 (3,250), 1.032 (4,250), 1.014 (5,250), 1.006 (6,103).

## Samples (seed 0, temperature 0.8, top-k 50)
> **Hà Nội là** một trong những tỉnh có nhiều vị trí nổi tiếng bậc nhất trên thế giới. Bên cạnh đó còn có các tỉnh miền Tây, phía đông và phía nam của Việt Nam.

> **Trí tuệ nhân tạo đang** phát triển bền vững, phát triển ngành công nghiệp phát triển. Sức mạnh của Việt Nam trong lĩnh vực văn hóa - xã hội, là một trong những ngành kinh tế trọng điểm của cả nước...

Fluent grammar and Vietnamese style; facts are wrong (Hà Nội is not a "tỉnh") and phrases repeat. Expected at 10M parameters.

## Next (stage 1)
- Scale to ~100M; add HPLT v3 and an education-quality classifier; WSD schedule with a final anneal on the best data.
- Reproduce the n-gram memory offloading study on this codebase.
