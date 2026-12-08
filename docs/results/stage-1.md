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

## Follow-up (job 6, running)

Annealing (last 20% of steps on edu / edu+subtitles), a 30M point for the size curve, and the 91M
transfer check. Results will be added here.
