# Phase 07: annealing on quality data, a 30M size point, and a 91M transfer check

Pre-registered 2026-12-09 01:20, before any phase-04/05/06 result was read. This phase runs as the follow-up job (`status6`) on the same VM.

## Context
- **Hard filtering trade-off.** Tonight's judge labels show the FineWeb-Edu rubric scores sports and entertainment near 0. Hard filtering on it is therefore expected to trade everyday text for encyclopedic text: the prediction is that the edu arm worsens `val-web`.
- **What labs do instead.** Llama 3 and MiniCPM keep the broad mix and show the best data only at the end, while the learning rate decays ("annealing").
- **Do 10M wins transfer?** A gain at 10M is not evidence at 91M. Before any recipe change we check transfer at the larger size.

## Arms

| Arm | Model | Data | Tokens | Seeds |
|---|---|---|---|---|
| aedu | 10M | stage-1, last 20% of steps from `tokens-edu` (top 400M by edu score) | 2e8 | 0, 1, 2 |
| amix | 10M | stage-1, last 20% from edu + 25% subtitles (`mix.py`, share 0.25) | 2e8 | 0, 1, 2 |
| s30m | 30M | stage-1 (lr 1.5e-3, warmup 300) | 6e8 (20 tokens/param) | 0 |
| t-base | 91M | stage-1, lr 1e-3, warmup 500 | 3e8 | 0, 1 |
| t-best | 91M | as t-base plus the 10M winners. Chosen from phase-04 results by a fixed rule (below) | 3e8 | 0, 1 |

### Rule for choosing the t-best flags
Fixed now, applied after reading phase-04:
- Include each phase-04 arm whose mean Δval is ≤ −0.009 versus base, which is beyond the noise floor.
- Muon and NorMuon: take at most one, the better of the two.
- If no arm passes the rule, skip t-best and run t-base only.

## Hypotheses (mean over seeds; 10M noise floor 0.009)
- **H1 (annealing):** aedu keeps at least half of the edu arm's `val-wiki` gain, while worsening `val-web` by at most 0.005 versus base.
  - Meaning: it is a better trade-off than hard filtering.
- **H2 (transfer):** t-best beats t-base on `val` by at least half the 10M gain of the same flags.
- **Exploratory:**
  - **amix:** check `val-vimd` and `val-wiki` together.
  - **Size curve:** 10M (2e8 tokens), 30M (6e8) and 91M (2e9) give three points of a size curve (each run at about 20 tokens per parameter). A fit `L = E + A·N^-α` predicts what a 300M model would reach.

## Decision rule
- **H1 holds:** stage 2 uses annealing instead of hard filtering.
- **H1 fails:** keep the edu filter only if H2 of phase 05 held. Otherwise neither filter nor annealing goes into stage 2.
- **H2 holds:** the winning flags go into the stage-2 recipe.
- **H2 fails:** keep the plain baseline, and record that the 10M win did not transfer.

## Deviations log
- 2026-12-09 03:20: t-best flags from the rule: gate (−0.0119) and NorMuon (−0.0133; Muon −0.0096 dropped). Command: `--attn-gate --optimizer normuon`.
- 2026-12-09 04:10: aedu-s1 ran out of GPU memory at step 1000 (7 runs launched at once). It was resumed from its step-1000 checkpoint, which first needed a trainer fix: generator states had been loaded onto the GPU. Data order is unchanged on resume.
- 2026-12-09 04:10: the final val_bpb of aedu s0/s2, amix and s30m were seen before this entry. t-base was seen at step 2000 only; t-best not at all.
- H2 interpretation, fixed now: "the 10M gain of the same flags" = sum of the single-flag gains = −0.0252 (the combination was not run at 10M). H2 holds if t-best − t-base ≤ −0.0126.
- H1 is moot. The edu arm had no wiki gain to keep (+0.037), so H1 fails by construction. aedu is still reported against base.
- Prediction before the transfer result: t-best − t-base ≈ −0.015 (range −0.025 to −0.005). 55% that H2 holds. Gains from optimizer changes tend to shrink with scale.
- Size-curve prediction from the three points (trainer eval, exact 3-parameter fit, unstable): 300M at 20 tokens/param ≈ 0.68–0.70 bpb (fit E=0.434, α=0.22; pure power law 0.677).

## Outcome: H2 (re-run, 2026-12-09 15:00)

| Arm | seed 0 | seed 1 | Mean |
|---|---|---|---|
| t-base | 0.8694 | 0.8703 | 0.8698 |
| t-best (`--attn-gate --optimizer normuon`) | 0.8348 | 0.8350 | 0.8349 |

- **Result:** Δ = **−0.0349**, so **H2 holds**: the bar was ≤ −0.0126.
  - The prediction (−0.015) was far too cautious.
  - The seed spread is 0.001, so this is not noise.
- **Compute multiplier at 91M:** 2.06–2.28x per FLOP (power-law vs exact fit), against 1.24x at 10M. The gain *grew* with scale here.
- **Caveats:**
  - **Wall-clock:** NorMuon runs at 190k vs 249k tok/s, 24% fewer tokens per second, so the wall-clock multiplier is about 1.74x.
  - **Run length:** 3e8 tokens is only 3.3 tokens/parameter. New optimizers often help most early in training. The 8e9-token long run will show whether the gain survives a full run.
- **Decision (pre-registered):** the long run uses `--attn-gate --optimizer normuon`.
