# Phase 05: does an extra quality filter help? (pre-registered 2026-12-08)

**Decision owner:** user chose to test before deciding (option b). Earlier decision "no quality classifier"
stays in force for production data until this experiment says otherwise.

## Why it is not obvious
FineWeb2-HQ is already the top ~10% of FineWeb-2 by a learned classifier, so gains reported for
FineWeb-Edu (filtering raw FineWeb) are an upper bound here. An "educational" filter may also drop
informal Vietnamese (forums, stories, news), hurting general text.

## Hypotheses
- **H1 (knowledge):** a 10M model trained on top-scored documents has lower bpb on the Wikipedia part
  of validation than the same model on unfiltered data, by more than 0.01 (noise floor 0.009).
- **H2 (cost):** bpb on the web part of validation gets worse by no more than 0.01.

## Method (fixed before seeing results)
1. Labels: 3,000 documents hash-sampled (seed 0) from stage 0 clean train, first 2,000 chars each.
   Judge = Qwen/Qwen3-4B-Instruct-2507, FineWeb-Edu-style additive 0-5 rubric.
   Score = expected value of the judge's next-token distribution over digits 0-5 (no sampling).
2. Classifier: hashed word unigram+bigram linear regression written from scratch, trained on
   2,400 labels, evaluated on 600 held-out (Spearman rho, accuracy of score >= 3).
3. Selection: score every stage 1 train document; keep the highest-scoring ones until 400M tokens
   (about the top 20%) -> `edu.bin`. Validation is NOT filtered.
4. Training: 10M preset, 200M tokens, 3 seeds, same flags as the `base` ablation arm; only the
   train file differs.
5. Metrics: val bpb on all / wiki-only / web-only validation documents, for `base` and `edu` arms.
   Plus 5 samples per arm from the standard prompts, read by eye for style narrowing.

## Decision rule
- H1 holds and H2 holds -> propose the filter for the next large run; user decides.
- H1 holds, H2 fails -> report the trade-off; user decides.
- H1 fails -> keep the current data (the stage 0 decision stands, now with evidence).

## Risks
- Judge quality in Vietnamese: check 20 labelled documents by eye before training the classifier.
- Classifier picks up shortcuts (length, Wikipedia style): report score by source and length.
