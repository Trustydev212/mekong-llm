# Phase 09: can a 91M Vietnamese model beat Qwen2.5-0.5B on Vietnamese benchmarks?

Pre-registered 2026-12-09 12:55. At that time the phase-07 transfer runs (t-base, t-best) had not started training,
and no 91M annealing result existed. User approved steps 2 and 3 on 2026-12-09.

## Context
- **Our 91M model (2B tokens) against Qwen2.5-0.5B** (494M parameters, about 18T tokens), same prompts and scorer.
  `docs/results/stage-1.md` has the numbers.

  | Benchmark | 91M | Qwen2.5-0.5B |
  |---|---|---|
  | Belebele | 30.8 | 35.9 |
  | HellaSwag-vi | 29.5 | 31.4 |
  | INCLUDE-vi | 32.2 | 28.4 |
  | XCOPA-vi | 60.0 | 58.0 |

  The gap is reading comprehension.
- **What the 10M arms could and could not show.** At 10M the benchmarks are noise, so the edu-filter result was measured only by bpb, minimal pairs and discourse.
- **What FineWeb-Edu reports.** In English, edu filtering lowers web perplexity but raises benchmark scores. Our 10M bpb loss and that benchmark gain may both be true.

## Bench score (primary metric for this phase)
- **Definition:** mean over Belebele (900), HellaSwag-vi (all 9,162), INCLUDE-vi (550) and XCOPA-vi (500) of (acc − chance), in points.
- **Scoring:** options are scored as text, by log-likelihood (`mekong.eval.multiple_choice`).
- **Noise:** about 0.8 point per model, so a difference of two-seed means has about 0.85.

## Step 2: does edu annealing help benchmarks at 91M?

| Arm | Recipe | Seeds |
|---|---|---|
| t-base | phase 07: 91M, 3e8 tokens, AdamW, lr 1e-3 | 0, 1 |
| t-aedu | t-base, but the last 20% of steps draw from `tokens-edu` | 0, 1 |

- **`tokens-edu`:** the top 400M tokens of stage-1 train by the edu scorer.
  - The scorer is now trained on the 30k home labels (held-out Spearman 0.763). Stage 1 used the 3k VM labels.
- **H3:** t-aedu raises the bench score by ≥ 1.0 point over t-base (mean of 2 seeds), while val bpb worsens by ≤ 0.010.
- **Prediction:** bench +0.8 (range −0.5 to +2.0); val bpb +0.006. P(H3 holds) = 40%.

## Step 3: the long run
Its recipe is fixed by rules, applied on the VM by a script (`decide_long_run.py`) as soon as steps 1–2 finish.
- **Flags:** `--attn-gate --optimizer normuon` if phase-07 H2 holds (t-best − t-base ≤ −0.0126 val bpb, means of 2 seeds).
  Otherwise plain AdamW.
- **Annealing:** last 20% of steps on `tokens-edu` if H3 holds; otherwise none.
- **Fixed settings:**
  - 91M preset, 8e9 tokens (about 4 passes over 1.95B unique tokens; Muennighoff et al. 2023 find about 4 epochs close to unique data).
  - lr 1e-3, warmup 1,000, cosine to 10%, batch 64 × 1,024, `--compile`.
- **Safety:** the checkpoint is pushed to the private HF model repo `Trustydev/mekong-91m-long` every 30 minutes, so a reclaimed VM costs at most 30 minutes.
- **Cost:** about 9–12 A100 hours (82–108 CU), depending on the optimizer.

## H4 (the headline)
- **Claim:** the long-run 91M beats Qwen2.5-0.5B on at least 3 of the 4 benchmarks.
- **Bar:** a "win" is our acc − Qwen acc > 1 standard error of the benchmark.
- **Prediction:**
  - P(H4) = 45%.
  - Wins expected on INCLUDE and XCOPA; HellaSwag a coin flip; Belebele unlikely.
  - Val bpb 0.73 (range 0.71–0.75).

## Deviations log
- 13:00: Qwen2.5-0.5B and Qwen3-0.6B are scored on the home GPU (same scorer, full sets) to save A100 time. The 91M runs are scored on the VM.
- 13:00: the long run uses `--eval-every 1000` (checkpoint every ~65M tokens). The HF push stays every 30 min. If compute units fall below 12, the babysitter pushes the checkpoint and stops the VM; the run then resumes from HF on a new VM.
