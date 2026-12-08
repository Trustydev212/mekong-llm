# Phase 06: does spoken-register text (film subtitles) help a small Vietnamese LM?

Pre-registered 2026-12-08, before any subtitle run exists.

## Context
- The user asked (2026-12-08) whether film subtitles, being natural dialogue in many voices, could be better data than the usual web text.
- Evidence that motivates it: subtitle word frequencies predict human reading times better than written corpora do (SUBTLEX, Brysbaert & New 2009), and BabyLM uses subtitles and dialogue as core data. Web text is mostly written register.
- Nobody has published a measurement for Vietnamese.
- Source notes: `research_notes/Nguồn dữ liệu tiếng Việt hiếm/informal_slang_social.md` Q2 and `regional_dialects.md`.

## Legal scope (user decision 2026-12-08)
- **OpenSubtitles:** licence status is unclear. The user approved using it for internal experiments only: no released model is trained on it and the text is never shared.
- **TED2020 and ViMD:** both are CC BY-NC-ND. They are used for evaluation only, never for training.
- **If H1 holds:** the follow-up must use legally clean spoken sources. Candidates are ASR of CC-BY video and podcasts, National Assembly Q&A transcripts, and synthetic dialogue.

## Data
- **Subtitles:** OPUS OpenSubtitles v2024 `raw/vi.zip`, 2.55 GB.
  - 102,110 files cover 64,257 films. We keep the largest file per film folder.
  - Then the usual pipeline (normalize, filters with `min_chars=2000`, exact and MinHash dedup) and a 0.5% val split by id. The val split becomes `val-subs`.
  - Cleaning drops sound cues, speaker tags, HTML tags and uploader credits.
  - A sample of 30 films all passed the filters.
- **Spoken validation (`mekong.data.spoken_val`):**
  - `val-ted` (3,117 talks, 8.2M tokens).
  - `val-vimd` (ViMD valid+test, native spontaneous speech, 280k tokens).
  - `val-vimd-{north,central,south}`.
- **Mixtures (`mekong.data.mix`):** stage-1 tokens with 10% or 25% of tokens taken from subtitles. Documents are drawn at random with no repeats, mix seed 0.

## Arms (10M preset, same recipe as the ablations)
Recipe: 2e8 tokens, lr 2e-3, warmup 200, bs 64, compile, seeds 0/1/2.

| Arm | Data |
|---|---|
| base | stage-1 tokens; reuses the existing `abl/base-s*` runs |
| sub10 | 10% subtitles |
| sub25 | 25% subtitles |

## Hypotheses (mean of 3 seeds; noise floor 0.009 bpb)
- **H1 (primary):** sub10 improves `val-vimd` bpb by more than 0.01 versus base.
  - This is the native-speech test. It is chosen as primary because subtitles and TED are mostly translations, and gains on them alone could just mean the model learned translationese.
- **H2:** sub10 worsens `val-web` and `val-wiki` by at most 0.01 each.

## Decision rule
- **H1 and H2 hold:** spoken register is worth a legal acquisition effort. Plan the clean sources and repeat at 25% and with the 100M preset.
- **H1 fails:** spoken data is not a priority at this scale. Record the null result.
- **H1 holds, H2 fails:** there is a trade-off. Test 5% next, and consider subtitles for an annealing phase only.

## Exploratory (reported, not used for the decision)
- **Dose-response:** sub25 against sub10.
- **`val-ted` and `val-subs`:** `val-subs` is in-domain, so it is expected to improve.
- **Per-region ViMD:** does Central, the hardest dialect for ASR, gain differently?

## Threats to validity
- Subtitles are mostly translated (Korean, US, Chinese films). Using ViMD as the primary test addresses this.
- ViMD utterances are short ASR transcripts, so the absolute bpb is noisy. Only the differences between arms matter.
- base reuses old runs. Its data differs only by not containing subtitles, and every arm is evaluated on the same files.

## Deviations log
- (none yet)

## Outcome (2026-12-09)
- H1 fails: sub10 val-vimd +0.0046 (sub25 +0.0116). H2 holds: web +0.0055, wiki +0.0072.
- Decision: spoken data is not a priority at this scale; record the null result. Gains appear only on translated speech (TED −0.015).
