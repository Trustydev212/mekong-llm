# Phase 08: judge v2 — multi-axis quality labels with a local Qwen4 judge (draft, not approved to run)

Status: in the plan, waiting for the user's go. Drafted 2026-12-09 after the stage-1 results.

## Why a v2 at all
What stage 1 taught us (`docs/results/stage-1.md`, `docs/results/judge-rubrics-stage-1.md`):
1. **One "educational" axis selected a genre, not quality.**
   - Top-20% by edu score = 6% of documents, mostly health/explainer/SEO articles.
   - The 10M model got worse on bpb (+0.074), on minimal pairs, and on discourse.
2. **The rubric carries a topic bias.** Sports averaged 1.10 and science 3.16. A threshold on such a score is a topic filter in disguise.
3. **Absolute 0–5 scores saturate.** On the pilot "lang"/"info" axes, 85–98% of documents scored ≥ 3, so the scores do not separate documents.
4. **The judge is noisy in the middle.** Seen in the eye check: an iPhone-colour article scored 3.06 and an icebreaker list scored 4.0.

So v2 changes four things: what we measure, how we ask, how we normalise, and how we use the scores. A stronger judge alone would not fix points 1 and 2.

## What the literature measures (and what it found)

| Work | Axes | Key finding relevant to us |
|---|---|---|
| FineWeb-Edu (Penedo et al., 2024) | educational value 0–5 | Big benchmark gains, but perplexity on general web worsens. This matches our result. |
| QuRating (Wettig et al., ICML 2024) | writing style, facts & trivia, educational value, required expertise | LLMs judge **pairwise** better than absolute. Writing style gives the best perplexity, but **no downstream gain**. Mixing by quality with a temperature (not a top-k cut) keeps diversity. |
| Meta-rater (Zhuang et al., ACL 2025) | Professionalism, Readability, Reasoning, Cleanliness (PRRC), plus 21 other scores | No single axis wins. Learned weights from **small proxy models** beat any single score. |
| DataMan (Peng et al., ICLR 2025) | 14 criteria derived from what makes perplexity spike, plus 15 domains | Criteria come from the causes of model errors, not from human taste. Domain labels are used for mixing. |
| WebOrganizer (Wettig et al., ICML 2025) | 24 topics × 24 formats (descriptive, not quality) | **Reweighting by topic × format alone recovers up to 84% of FineWeb-Edu's gain**, without discarding a whole genre. |

Takeaway: separate **what a document is about** (topic, format: used to balance) from **how good it is**
(quality axes: used to drop the bottom, or reweight smoothly). Never put both in one number.

## Proposed axes (each 1–5, with written anchors and Vietnamese examples per level)

**Descriptive labels, used for balancing, never for dropping:**
- **D1 Topic:** 24 topics after WebOrganizer, adapted (Vietnamese-specific additions: chính trị–pháp luật VN, văn hóa–lịch sử VN).
- **D2 Format:** news report, tutorial/how-to, opinion, forum/Q&A, story/fiction, encyclopedic, legal/administrative, product/ads, list/listing, transcript/dialogue.
- **D3 Required expertise** (QuRating): from "everyday reader" to "specialist". Descriptive, because a good model needs both ends.

**Quality axes, defined so they are topic-neutral (a match report can score 5):**
- **Q1 Language:** correct Vietnamese spelling with full diacritics, natural grammar, no machine-translation artifacts.
  - Teencode counts only if it is unreadable.
  - Vietnamese-specific failure modes: missing diacritics, mixed encodings, word-by-word translation.
- **Q2 Cleanliness** (PRRC "Cleanliness"; DataMan "structure"): no menus, cookie banners, keyword stuffing, repeated templates, truncation, or encoding junk.
- **Q3 Information density** (QuRating "facts & trivia"): concrete, checkable content per sentence (names, numbers, events, explanations), as opposed to filler and SEO padding.
  - The prompt says outright that sports results, prices and local news are information.
- **Q4 Coherence and reasoning** (PRRC "Reasoning"): sentences follow from each other; claims are supported; the text has an argument or a narrative.
  - This is the axis our new discourse test measures from the model side.
- **Q5 Educational value** (FineWeb-Edu, unchanged prompt): kept only as a comparison baseline against stage 1.

## How we ask (fixes for saturation and noise)
1. **Anchors.** Each level gets a one-line description plus a short Vietnamese example. The prompt says level 3 is "typical web text", so the scale centres on typical documents and spreads them out.
2. **Score = expected value** over the probabilities of the digits 1–5 (as in stage 1). No sampling.
3. **Pairwise calibration subset** (QuRating):
   - 2,000 pairs of documents within the same topic, judged "which is better on Qk?". Fit Bradley–Terry scores.
   - Check that absolute scores agree with the pairwise ranking (Spearman). If they don't, the absolute prompt is not trusted for that axis.
4. **Order bias check:** ask each pair in both orders and drop pairs where the verdict flips.

## How we normalise
- Z-score every quality axis **within its topic × format cell** before any selection. This removes the "sports are worse" bias by construction.
- Report the correlation matrix between axes. Two axes with ρ > 0.8 are merged, because they measure the same thing.

## How we use the scores (pre-registered as separate arms; 10M, 3 seeds, 2e8 tokens)

| Arm | Data rule |
|---|---|
| base | unchanged stage-1 mix |
| clean | drop only the bottom 10% on min(Q1, Q2): junk removal, no genre change |
| mix | WebOrganizer-style: reweight topic × format cells toward a target mix (uniform-ish, capped). No quality filter. |
| qsoft | sample each document with weight exp(z/τ), z = mean of Q1–Q4 (τ = 1). Smooth upweighting, no hard cut (QuRating). |
| meta | weights for Q1–Q4 fitted from the three arms above on a 10M proxy, Meta-rater style. Only if time allows. |

Metrics: bpb (val, val-web, val-wiki), minimal pairs, and the discourse test (`next`, `same`, `order`).
Hypotheses and decision rules will be written before any run.

## Judge and hardware
- **Judge:** Qwen4-35B-A3B (Apache-2.0, MoE, about 3B active), quantised to 4 bits (about 20 GB), run in llama.cpp.
  - Attention and shared weights sit on the RTX 4070 SUPER (12 GB); the experts sit in system RAM (32 GB, tight).
  - Chat speed of 50–100 tok/s is reported. Our cost is prompt reading (about 700 tokens per document), so we expect roughly 0.5–1 document/s. To be measured.
- **Fallback:** if under 0.3 doc/s or out of RAM, label on the A100 (4-bit fits in 40 GB).
- **Agreement check:** Qwen4 vs Qwen3-4B on the same 500 documents and the same prompt.
  - A stronger judge should agree with a human more.
  - The human check: **the user reads 50 documents**. A native speaker is the only real gold label we have.

## Steps
1. Install llama.cpp (CUDA build). Download the Q4 GGUF. Measure speed and RAM on 200 documents.
2. Write the rubric prompts (Vietnamese anchors) → `mekong/data/rubrics.py`. Pilot on 500 documents and read 50 by eye.
3. Run the pairwise subset and the order-bias check. Build the correlation matrix. Merge or drop axes.
4. Label 30k documents (one night at home). Train hashed-n-gram scorers per axis, within-cell z-scores.
5. Pre-register the arms, then run them on the A100. About 15 runs × 10 min: roughly 4 GPU-hours with parallelism, about 15–25 CU.

## Risks
- **RAM pressure** (32 GB) while the user works. Run overnight; stop on swap.
- **Small classifiers may not carry a subtle axis.** For example, Q4 needs the whole text, and a hashed n-gram model cannot see it. Report each scorer's Spearman against the judge per axis; drop axes below 0.5.
- **Better scores might still not show in bpb.** That is why the minimal-pair and discourse tests are part of the metrics.
