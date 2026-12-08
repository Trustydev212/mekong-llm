# Predictions written before the results (2026-12-08, 91M run at step 16,500 of 30,500)

Written down so we can score our own intuition afterwards. "Δ" is the change in val bpb versus the base 10M arm, as a mean of 3 seeds. Negative means better. The noise floor is 0.009.

## 91M final val bpb
- **Fit:** power law `0.635 + 2.77·step^-0.279` over steps 2k–16.5k, MSE 2.5e-6. It extrapolates to 0.790 at step 30,500.
- **Cosine decay:** the learning rate is still on cosine decay to 10%, and the final low-lr phase usually adds another drop.
- **Prediction:** **0.783** (range 0.775–0.792). Confidence 70% that it lands in that range.

## 10M architecture/optimizer arms (Δ on val)

| Arm | Predicted Δ | Confidence | Why |
|---|---|---|---|
| qknorm | 0.000 ± 0.005 (noise) | 70% | Mainly a stability fix; the 10M run is already stable |
| gate | −0.005 (noise to small win) | 55% | Qwen reports gains at large scale; small effect expected here |
| vres | −0.007 | 50% | ResFormer gains grow with depth; the 10M model is shallow |
| canon | −0.010 | 45% | Cheap local mixing should help a tiny model; the evidence is mostly synthetic tasks |
| ngram | **−0.020** (clear win) | 65% | Extra lookup parameters memorise common Vietnamese bigrams and trigrams. Not iso-param |
| muon | **−0.015** (clear win) | 60% | Known speedup over AdamW at small scale, even without retuning |
| normuon | −0.017 (≈ muon) | 50% | |
| relu2 (1.5× width, equal params) | +0.003 (tie with SwiGLU) | 60% | |

**Headline guess:** at 10M, most attention tweaks land inside noise. The optimizer change and the n-gram memory are the only clear wins.

## Quality-filter experiment (edu, top 400M tokens)
- **val-wiki:** Δ ≈ −0.02, so **H1 holds**. Confidence 65%.
- **val-web:** Δ ≈ +0.012, a borderline failure of **H2**. Confidence 50%: educational filtering tends to trade everyday text for encyclopedic text.

## Subtitle experiment
- **sub10 on val-vimd:** Δ ≈ −0.015, so **H1 holds**. Confidence 55%: conversational particles like "à, nhé, hả, thì, là" are rare in web text.
- **sub10 on val-web / val-wiki:** Δ ≈ +0.004 / +0.006, so **H2 holds**. Confidence 65%.
- **sub25:** larger gain on val-vimd (≈ −0.022), but val-wiki worsens by about 0.012 (dose-response with a trade-off).
- **Per region:** the gain is smallest for Central, because subtitles are written in standard (Northern-based) Vietnamese.
- **val-ted and val-subs:** improve the most. These are in-domain or close to it (translated speech), so this is not evidence of naturalness.

## Scored (2026-12-09 03:40, after results)
Full tables: `docs/results/stage-1.md`.
- **91M:** 0.7743, outside the predicted range (too pessimistic). The fit ignored the final low-lr stretch.
- **Arms:** mean absolute error 0.006. qknorm ✓. gate −0.012 (under-predicted). n-gram −0.007 (over-predicted by 3×). muon −0.010 / normuon −0.013 (right sign, smaller). relu2 −0.005 (wrong sign, inside noise). The headline guess was half right: the optimizer wins, the n-gram memory does not.
- **Quality filter:** wrong. wiki +0.037, web +0.077. Both H1 and H2 fail.
- **Subtitles:** wrong on H1 (vimd +0.005, not −0.015); right on H2; right that TED and subtitles improve most; wrong that Central gains least (all regions move together).
