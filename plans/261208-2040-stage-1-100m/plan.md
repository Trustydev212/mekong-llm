# Stage 1: ~100M model

**Goal:** a ~91M-parameter Vietnamese LM trained on ~2B tokens, then a reproducible n-gram memory study on this codebase.
**Gate:** 3 seeds, results stated with the noise floor; the memory study gives a clear yes/no with paired seeds.

| # | Phase | Status |
|---|---|---|
| 01 | Data scale-up: ~7.2B chars FineWeb2-HQ (same seed, superset of stage 0) + kept Wikipedia, same filters and dedup | In progress |
| 02 | Pack ~2B tokens with the stage 0 tokenizer (8k) | Todo |
| 03 | Model config + training on rented A100 (Colab) | Todo, needs spend approval |
| 04 | N-gram memory module + offloading probe | Todo |

## Decisions
- **No learned quality classifier** (user decision 2026-12-08). Data quality = the stage 0 heuristic filters + exact/near dedup only.
- **HPLT dropped:** FineWeb2-HQ `vie_Latn` holds 63 GB of parquet, far more than 2B tokens needs, and the HPLT server was unreliable.
- **Tokenizer stays 8k:** keeps bits-per-byte directly comparable with stage 0; the embedding is only ~7% of a 91M model.
- **Model:** d_model 768, 12 layers, 12 heads, SwiGLU 2048, seq 1024 -> 91.2M params.

## Compute (measured)
- RTX 4070 SUPER, bs 16 x 1024, bf16: 30.3k tok/s (16.6 TFLOP/s by 6N), 11.4 GB -> **~18 h for 2B tokens**. Too long for the home machine.
- bs 32 does not fit in 12 GB (spills to system RAM on Windows).
- Plan: one short A100 benchmark to measure tok/s, then ask before spending CU on full runs.

## Disk
- Raw ~3.3 GB gz, clean ~3 GB, tokens ~4 GB. D: has ~29 GB free; delete `data/raw-s1` after packing if space is tight.
