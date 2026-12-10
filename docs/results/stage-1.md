# Stage 1 results (2026-12-09)

All numbers are validation bits per byte (bpb, lower is better). "Δ" is the difference from the
`base` 10M arm, as a mean of 3 seeds. The pre-registered noise floor is 0.009; the observed seed
spread (max − min over 3 seeds) of `base` is 0.0037, so the floor was conservative.
Predictions were committed before any result existed:
[`predictions-before-results.md`](../../plans/261208-2040-stage-1-100m/predictions-before-results.md).

## 91M main run

| | Value |
|---|---|
| Final val bpb (trainer eval) | **0.7743** |
| val / val-web / val-wiki (bpb.py, full files) | 0.7717 / 0.7688 / 0.8586 |
| Same metric for the 10M base (3 seeds) | 0.9759 / 0.9712 / 1.0961 |
| Prediction | 0.783 (range 0.775–0.792) — **missed**, too pessimistic |

The miss came from extrapolating a power law fitted during the cosine phase: the last low-lr
stretch dropped more than the fit allowed. Lesson: model the lr schedule, not just the step count.

## 10M architecture and optimizer arms (200M tokens, 3 seeds)

| Arm | Δ val | Δ web | Δ wiki | Seed spread | Predicted Δ | Verdict |
|---|---|---|---|---|---|---|
| qknorm | −0.0036 | −0.0035 | −0.0038 | 0.0013 | 0.000 | inside floor (as predicted) |
| gate (attention output gate) | **−0.0119** | −0.0119 | −0.0134 | 0.0002 | −0.005 | **beats floor**; under-predicted |
| vres (value residual) | −0.0041 | −0.0041 | −0.0049 | 0.0006 | −0.007 | inside floor |
| canon | −0.0044 | −0.0045 | −0.0042 | 0.0025 | −0.010 | inside floor; over-predicted |
| ngram (16k hash buckets) | −0.0070 | −0.0070 | −0.0072 | 0.0029 | −0.020 | inside floor; clearly over-predicted |
| muon | **−0.0096** | −0.0096 | −0.0101 | 0.0016 | −0.015 | just beats floor |
| normuon | **−0.0133** | −0.0133 | −0.0146 | 0.0024 | −0.017 | **beats floor** |
| relu2 (1.5× width, same params) | −0.0051 | −0.0050 | −0.0067 | 0.0006 | +0.003 | inside floor; wrong sign |

Mean absolute prediction error: 0.006 bpb. Biggest misses: n-gram memory (we expected a large
win; it is small at 200M tokens), and the attention gate (we expected noise; it is the second best).
Every arm moved in the same direction on web and wiki, so no arm trades one register for another.

**Transfer rule outcome** (pre-registered in phase 07: take each arm ≤ −0.009, at most one of
Muon/NorMuon): `--attn-gate --optimizer normuon`. It is being tested at 91M against a 91M base
(2 seeds each, 300M tokens) in job 6.

## Quality filter (edu): H1 rejected, H2 rejected

| Arm | val | val-web | val-wiki |
|---|---|---|---|
| base | 0.9759 | 0.9712 | 1.0961 |
| edu (top 400M tokens by judge-trained scorer) | 1.0498 | 1.0485 | 1.1328 |
| Δ | **+0.074** | **+0.077** | **+0.037** |
| Predicted Δ | | +0.012 | −0.020 |

- The filter kept 6% of documents (132k of 2.14M), but 19% of tokens. Kept documents are 3.3× longer
  than average (3,030 vs 912 tokens). It is a much narrower set than "the top 20%" suggests.
- A random read of kept documents shows health advice, school explainers, and "bài viết này sẽ giúp bạn"
  SEO articles. Samples from the `edu` model pick up that voice ("Bài viết này sẽ giúp bạn đọc hiểu rõ hơn…").
- Even Wikipedia validation got worse. The filter did not select encyclopedic text; it selected an explainer genre.
- Judge check (20 random labels read by eye): extremes are sensible (foreign-policy news scored 0, a
  Wikipedia national-park article scored 3.9), but the middle is noisy (an iPhone colour article 3.06,
  an icebreaker-games list 4.0). The scorer reached Spearman 0.70 against the judge on held-out labels.
- **Decision (pre-registered):** H1 fails, so the stage-0 data choice stands. Note the limit of
  the test: bpb on unfiltered validation rewards matching the full web distribution. FineWeb-Edu
  reports benchmark gains with perplexity losses, so a Vietnamese downstream benchmark is needed
  before calling any filter useless.

## Spoken register (film subtitles): H1 rejected, H2 holds

| Arm | val-vimd | north | central | south | val-ted | val-subs | val-web | val-wiki |
|---|---|---|---|---|---|---|---|---|
| base | 1.0500 | 0.9986 | 1.0889 | 1.0778 | 1.0211 | 1.3341 | 0.9712 | 1.0961 |
| sub10 Δ | **+0.0046** | +0.0053 | +0.0041 | +0.0041 | −0.0149 | −0.1563 | +0.0055 | +0.0072 |
| sub25 Δ | +0.0116 | +0.0133 | +0.0114 | +0.0096 | −0.0194 | −0.1934 | +0.0160 | +0.0176 |
| Predicted (sub10) | −0.015 | | smallest gain | | improves | improves | +0.004 | +0.006 |

- **H1 (native speech, ViMD dialect transcripts, > 0.01 gain): rejected.** Native speech got slightly worse,
  with a dose-response (sub25 worse than sub10), and all three regions moved together.
- **H2 (web/wiki cost ≤ 0.01 at 10%): holds** (+0.0055 / +0.0072).
- Subtitles help only on translated speech (TED −0.015, subtitles themselves −0.156). This is the
  translationese threat we wrote down before the run: subtitles teach the voice of dubbed film
  dialogue, not how Vietnamese people actually talk.
- **Decision (pre-registered):** spoken data is not a priority at this scale. No legal acquisition
  effort for subtitles. Native spoken text (real transcripts, not translations) is the open question.

## Minimal pairs: is the edu loss only a distribution shift?

Bits per byte on unfiltered validation could punish a filter just for being narrow. So we added a
second test that does not depend on genre (`mekong.eval.minimal_pairs`, BLiMP-style).
- 1,000 sentences from stage-1 validation for each of four one-edit corruptions: change one tone
  mark, swap two adjacent words, strip the tones of two neighbouring syllables, or swap a noun
  classifier (`con tàu` → `quyển tàu`).
- A model "passes" a pair when the real sentence gets the higher log-probability. We also report
  the median margin in bits, because accuracy is near the ceiling even at 10M.

| Arm (seeds) | All | Swap | Classifier | Tone bits | Swap bits | Classifier bits |
|---|---|---|---|---|---|---|
| base (3) | 98.7% | 98.1% | 97.9% | 26.3 | 19.5 | 14.7 |
| edu (3) | **98.2%** | **97.2%** | **96.9%** | **24.7** | **18.2** | **13.6** |
| sub10 (3) | 98.7% | 98.2% | 97.9% | 25.8 | 19.6 | 14.4 |
| sub25 (3) | 98.7% | 98.0% | 97.7% | 26.1 | 19.6 | 14.3 |
| gate (3) | 98.9% | 98.5% | 98.2% | 26.2 | 20.1 | 15.0 |
| normuon (3) | 98.6% | 98.0% | 97.9% | 26.0 | 19.9 | 14.9 |
| 91M (1) | 99.2% | 99.3% | 98.1% | 27.0 | 23.0 | 18.0 |

- All three edu seeds score below the lowest base seed (base 98.6–98.9%, edu 98.1–98.3%). So the
  filter made the model worse at basic Vietnamese, not only worse at matching the validation mix.
- Subtitles change nothing here. The 10M architecture arms differ by less than the seed spread.
- The 91M model gains most on word order and classifiers: the edits that need context, not spelling.
- Limit: the test is too easy (ceiling). A harder Vietnamese benchmark is still needed.

## Follow-up (job 6): partly lost

The Colab VM was reclaimed before `results6.zip` was fetched (the babysitter died on a network
error at 05:13 and nothing restarted it). The values below come from progress checks made during the run.
They use the trainer's own validation, so the base comparison is the trainer-eval mean of base: 0.9873.

| Arm | Final val bpb (trainer eval) | Δ vs base | Minimal pairs (all) |
|---|---|---|---|
| aedu (last 20% of steps on edu data), seeds 0, 2 | 1.0020, 0.9990 | **+0.013** | 98.5% |
| amix (last 20% on edu + 25% subtitles), seeds 0–2 | 1.0071, 1.0060, 1.0030 | **+0.018** | 98.6% |
| s30m (30M, 6e8 tokens) | 0.8692 | | 99.0% |
| t-base 91M, 3e8 tokens, seed 0 | 0.8687 | | |

- **Annealing on edu data also hurts bpb, but far less than hard filtering** (+0.013 vs +0.074),
  and minimal pairs stay at base level. H1 of phase 07 is moot (no wiki gain existed to keep).
- **aedu seed 1** ran out of GPU memory at step 1000 and was resumed; its final value was lost with the VM.
- **Size curve** (trainer eval, ~20 tokens per parameter): 10M 0.987, 30M 0.869, 91M 0.774. An exact
  3-point fit of `E + A·N^-α` gives E = 0.43, α = 0.22, and predicts about 0.70 for 300M (0.68 from a pure power law).
- **The transfer check** (t-base vs gate + NorMuon at 91M) was lost before t-best finished. It is
  being re-run on a fresh VM, 2 seeds each.

## Discourse test (stage-1 validation, 1,000 items per kind)

The test has three kinds of item:
- `next`: pick the true next sentence over a random sentence from another document.
- `same`: pick the true next sentence over a sentence from later in the same document.
- `order`: pick the true order of two adjacent sentences.

Chance is 50% for all three. `next` and `same` are scored with PMI. One standard error is about 1.5 points.

| Model | next | same | order |
|---|---|---|---|
| 10M base (3 seeds) | 97.6 | 62.3 | 57.1 |
| 10M edu (3 seeds) | **95.4** | 62.0 | 55.5 |
| 10M gate / normuon (3 seeds) | 97.4 / 97.9 | 62.1 / 62.8 | 59.3 / 58.2 |
| 10M aedu (2) / amix (3) | 96.7 / 97.1 | 61.9 / 61.7 | 58.3 / 56.9 |
| 30M | 98.3 | 62.5 | 56.6 |
| 91M | **99.0** | **65.5** | **63.4** |

- **Scale is the only clear signal.** The 10M arms are within noise of each other. Hard edu filtering is the
  one exception: it is again worst on `next`, as in the stage-0 pilot.
- **`same` and `order` are far from solved** even at 91M (65%, 63%). Following a document's thread is where
  small models are weakest, and where this test still has headroom to measure future gains.

## Every arm as a compute multiplier

`mekong.eval.compute_multiplier` converts a bpb delta at 10M into "how much more compute the 10M base
would need to match it". It uses the measured size curve (10M, 30M, 91M at about 20 tokens per parameter;
C = 6·N·D = 1.2e16, 1.1e17, 1.1e18 FLOPs).

**Two fits of the curve:**
- Exact fit of E + B·C^-β: E = 0.488, β = 0.123.
- Pure power law through the two smallest points: β = 0.058.

The two fits agree within 0.02x on every arm, so the conversion does not hinge on the fit.

| Arm | Δ val | Compute multiplier |
|---|---|---|
| normuon | −0.0133 | **1.24x** |
| gate | −0.0119 | **1.22x** |
| muon | −0.0096 | 1.17x |
| ngram | −0.0070 | 1.12x |
| relu2 | −0.0051 | 1.09x |
| canon | −0.0044 | 1.07x |
| vres | −0.0041 | 1.07x |
| qknorm | −0.0036 | 1.06x |
| *noise floor (0.009)* | | *1.16x* |
| aedu (anneal on edu) | +0.013 | 0.81x |
| edu hard filter | +0.074 | 0.33x |

**What this changes:**
- **Smallest detectable gain at 10M:** with 3 seeds and the 0.009 floor, the smallest detectable gain is
  about 1.16x compute. Published single tricks are often worth 1.05–1.2x, so most of them are invisible at
  this setup. Finding small "engine" gains needs a lower noise floor: more seeds, a larger validation set,
  or longer runs.
- **These are 10M numbers.** Many tricks shrink with scale, and the 91M transfer check (phase 07) measures
  exactly that. Gains of different arms are not assumed to multiply when combined.
- **Hard edu filtering is worth 0.33x compute in web bpb:** two thirds of the training compute thrown away by
  this measure. Whether it buys benchmark ability instead is the question of phase 09.

## How to read comparisons with released models

Our models are trained with a tiny fraction of the compute of the models we compare against:

| Model | Training compute (6·N·D) |
|---|---|
| Our 91M | 1.1e18 FLOPs |
| Planned long run | 4.4e18 FLOPs |
| Qwen2.5-0.5B (about 18T tokens) | about 5e22 FLOPs, ~10,000x more |

The comparisons are also uneven in other ways:
- Those models are multilingual; ours sees only Vietnamese.
- Our recipe borrows techniques published after some of those models were trained.

**A win over them is therefore not by itself evidence of a better model or recipe.** A result counts as
evidence of quality only if all of these hold:
1. It holds against our own baseline trained with the same compute and data, the only clean control.
2. It holds on benchmarks that were not used to choose the recipe.
3. Generated text, read by a person, agrees with the numbers.
4. It is reported per unit of compute, not only as raw score.

## Vietnamese benchmarks (zero-shot, options scored as text)

`mekong.eval.benchmarks` + `mekong.eval.multiple_choice`. acc / acc_norm (length-normalised). HellaSwag: first 2,000 items.

| Model | Belebele (25%) | HellaSwag-vi (25%) | INCLUDE-vi (25%) | XCOPA-vi (50%) |
|---|---|---|---|---|
| 10M base (3 seeds) | 28.3 / 26.9 | 27.3 / 26.3 | 28.2 / 26.5 | 54.9 / 51.1 |
| 10M edu (3 seeds) | 27.3 / 27.1 | 27.4 / 26.8 | 29.3 / 26.2 | 55.9 / 53.0 |
| 30M | 28.4 / 27.6 | 27.7 / 26.9 | 30.4 / 27.8 | 57.6 / 52.8 |
| **91M** | **30.8 / 29.3** | **29.5 / 29.6** | **32.2 / 31.5** | **60.0 / 57.0** |
| One standard error | ±1.5 | ±1.0 | ±1.9 | ±2.2 |

- **Only the 91M model is clearly above chance**: 3 to 5 standard errors on every benchmark.
  Scores rise with size (10M → 30M → 91M) on all four.
- **At 10M the benchmarks cannot separate data or architecture arms.** Every arm is within noise
  of base. Data experiments that target "smartness" need ≥ 91M models; at 10M the discourse and minimal-pair
  tests remain the usable proxies.

### Reference models, same prompts and scorer (acc)

| Model | Params | Languages | Belebele | HellaSwag-vi | INCLUDE-vi | XCOPA-vi |
|---|---|---|---|---|---|---|
| Mekong 91M | 91M | vi only, ~2B tokens | 30.8 | 29.5 | **32.2** | **60.0** |
| NlpHUST/gpt2-vietnamese | 124M | vi only (OSCAR) | 29.0 | 30.0 | 32.4 | 58.6 |
| Qwen/Qwen2.5-0.5B | 494M | multilingual, ~18T tokens | **35.9** | **31.4** (norm 34.7) | 28.4 | 58.0 |

- **Mekong 91M ties the same-class Vietnamese model.** gpt2-vietnamese is 36% larger, and every
  difference is within noise.
- **Qwen2.5-0.5B is 5× larger and saw ~9,000× more tokens.** It leads on reading comprehension (+5)
  and on HellaSwag. It does **not** lead on the native Vietnamese exam questions (28.4 vs 32.2). The
  INCLUDE gap is about 1.4 standard errors of a difference, so it is a hint, not a result: local knowledge may
  favour Vietnamese-only training.
- Fair comparisons must state parameters and training tokens; here neither reference matches us on both.
