# LLM-judge rubrics on stage-1 data (2026-12-09)

Judge: Qwen3-4B-Instruct-2507. The score is the expected value over the answer digits, read in one forward pass on an RTX 4070 SUPER.

Sample: documents from the stage-0 cleaned corpus (FineWeb2-HQ vi + Wikipedia vi), chosen by `sha1(seed:id)` order with seed 1:
- **edu labels:** 30,000 documents (`data/quality/labels-home-30k.jsonl`).
- **lang / info / topic labels:** the first 2,000 of those documents (`labels-home-2axis-2k.jsonl`).

The label files hold document text and are not committed.

## Throughput (home GPU, 0 CU)
- edu, one prompt: 6.2 docs/s, so 30,000 docs took 81 min. The GPU ran at 100%, using 11.4 of 12 GB, at 77 °C and 204 W.
- lang + info + topic, three prompts: 2.4 docs/s.

## The edu rubric penalises whole topics
Mean edu score is 3.46 on Wikipedia and 2.27 on web text. This ordering is expected.

The penalty is by topic, not by quality. On the 2,000-document sample, with topics labelled by the judge:

| Topic | n | edu mean | edu ≥ 3 | lang mean | lang ≥ 3 | info mean |
|---|---:|---:|---:|---:|---:|---:|
| Science & technology | 284 | 3.16 | 68% | 4.29 | 90% | 4.59 |
| Health | 337 | 3.04 | 64% | 4.52 | 96% | 4.49 |
| Education | 174 | 3.13 | 66% | 4.26 | 88% | 4.08 |
| Economy & business | 173 | 2.06 | 27% | 4.60 | 96% | 4.47 |
| Politics, law & society | 604 | 1.93 | 29% | 4.72 | 98% | 4.55 |
| **Sports** | 83 | **1.10** | **12%** | 4.32 | 88% | 4.35 |
| Entertainment & culture | 194 | 2.05 | 36% | 4.35 | 90% | 3.96 |
| Everyday life, travel & food | 98 | 1.78 | 24% | 4.33 | 93% | 3.88 |
| History & geography | 48 | 3.34 | 73% | 4.29 | 85% | 4.67 |
| Ads & other | 5 | 0.14 | 0% | 2.40 | 60% | 2.01 |

Example: well-written match reports get **edu ≈ 1.0** but **lang 5.0, info 5.0**.

A top-k filter on edu keeps about 12% of sports text and about 66% of science text. A model trained on that output would see a narrower slice of everyday Vietnamese.

## The axes are distinct
Spearman correlations on the 2,000 docs:

| Pair | ρ |
|---|---:|
| edu – lang | **0.005** |
| edu – info | 0.35 |
| lang – info | 0.40 |

Writing quality is unrelated to educational value. The lang axis catches what edu misses:
- **Broken educational text:** a radian lesson with every space lost scores edu 5.0 but lang 0.0. Garbled "soạn văn" spam scores edu 5.0 but lang 2.3.
- **Adult spam:** lang 0.0. Edu also catches it (0.0).

## Weakness: lang and info saturate
Between 85% and 98% of documents score ≥ 3 on lang in every topic, and info averages about 4.5. On a corpus that FineWeb2-HQ has already filtered, these rubrics separate the bottom from the rest but cannot rank the top.

Next step (not done): make the rubrics stricter. Options are harsher anchors (a 5 must be rare), pairwise comparison, or ranking by the probability of the top answer.

## Topic labels
The judge is confident: the median probability of its chosen letter is 1.0. Spot checks were mostly right. One article about a Russian airport was labelled "politics & society" where "history & geography" fits better.

## Scorer: more labels help classification, but the ranking result is not settled
Hashed n-gram linear scorer (`mekong.data.quality`), trained for 30 epochs and tested on the same 3,000 held-out labels:

| Train labels | Spearman | acc (≥3 vs <3) |
|---:|---:|---:|
| 3,000 | 0.639 | 0.673 |
| 9,000 | 0.529 | 0.686 |
| 27,000 | 0.574 | 0.725 |

Accuracy rises with more labels. Spearman does not: it drops after 3,000 and stays below the 3,000 value. A fixed 30 epochs means 9× more update steps at 27,000 labels, so the suspected cause is overfitting of the 1M-bucket table. An epoch sweep is running to check.
