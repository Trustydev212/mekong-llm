# Phase 02: Vietnamese text data

**Priority:** High. **Status:** Todo.

## Context
- [Data sources](../reports/researcher-261208-vietnamese-pretraining-data-sources.md)
- [Curation methods](../reports/researcher-261208-pretraining-data-curation-methods.md)

## Key insights
- Quality beats volume at small scale (FineWeb-Edu, SmolLM2). Start from an already-filtered set.
- Vietnamese traps: NFC vs NFD, legacy encodings (TCVN3/VNI mojibake), English-tuned heuristic thresholds.
- Licences: share scripts, never text shards.

## Stage 0 mix (~0.2B tokens)
| Source | Share | Why |
|---|---|---|
| FineWeb-2-HQ vie_Latn | 60% | Already quality-filtered, ODC-By |
| HPLT v3 vie_Latn (after our filters) | 25% | Diversity, CC0 packaging; also our test bed for the filters |
| Vietnamese Wikipedia (latest dump) | 15% | Clean, factual |

## Pipeline (each step = one module + tests)
| Step | Module | Learner/Claude | Notes |
|---|---|---|---|
| 1 Download (streaming, sample N docs, record source + licence) | `data/download.py` | Claude | Resumable, sha256 manifest |
| 2 Normalize: NFC, control chars, whitespace, mojibake detection | `data/normalize.py` | **Learner** | First exercise |
| 3 Language ID (fastText/GlotLID, threshold per FineWeb2 rule) | `data/langid.py` | Claude | Keep score as metadata |
| 4 Heuristic filters, VN-tuned (length, `\p{L}` ratio, repeated lines, VN stopwords) | `data/filters.py` | **Learner** | Thresholds measured on a 2k-doc sample, not copied |
| 5 Exact + MinHash dedup (5-gram syllables, 14x8) | `data/dedup.py` | Learner + Claude | Learn LSH by writing a small version |
| 6 Decontamination (13-gram vs eval sets) | `data/decontam.py` | Claude | Before any eval |
| 7 Deterministic train/val split by doc hash (val 0.5%) | `data/split.py` | Learner | |
| 8 Stats report (kept/rejected per rule, chars, sources) | `data/report.py` | Claude | Saved to `docs/results/data-stage-0.md` |

Quality classifier (edu score) is moved to the end of stage 0 / start of stage 1, once the base pipeline works.

## Success criteria
- 100% NFC after step 2; every rejection rule logged with counts.
- Manual check: 50 random kept docs and 50 rejected docs read by the learner; note false positives.
- Pipeline is deterministic (same input + seed -> same output hash).

## Risks
- Disk: keep only samples locally (~2-5 GB); stream the rest.
- Thresholds too strict for Vietnamese -> measure before fixing.
