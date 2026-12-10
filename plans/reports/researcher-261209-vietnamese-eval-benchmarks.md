# Vietnamese eval benchmarks for small base LMs (researched 2026-12-09)

Ranked for zero-shot log-likelihood scoring of 10M–1B base models with our own tokenizer.

| # | Benchmark (HF id) | Vi items | Options / chance | Origin | Licence |
|---|---|---|---|---|---|
| 1 | Belebele `facebook/belebele` vie_Latn | 900 | 4 / 25% | human translation of English MCQ, FLORES passages | CC-BY-SA-4.0 |
| 2 | m_hellaswag `alexandrainst/m_hellaswag` vi | 9.16k val | 4 / 25% | MT (GPT-3.5) | CC-BY-NC-4.0 (research use) |
| 3 | INCLUDE `CohereLabs/include-base-44` vi | ~565 | 4 / 25% | native local exams | Apache-2.0 |
| 4 | SeaExam `SeaLLMs/SeaExam` vi | M3Exam (native) + MMLU (MT) | 4 / 25% | mixed | Apache-2.0 |
| 5 | Global-MMLU `CohereLabs/Global-MMLU` vi | ~14k | 4 / 25% | translation method unverified | Apache-2.0 |
| 6 | XCOPA `cambridgeltl/xcopa` vi | 100 val + 500 test | 2 / 50% | translated COPA | CC-BY-4.0 |
| 7 | m_arc `alexandrainst/m_arc` vi | unverified | 4 / 25% | MT | CC-BY-NC-4.0 |
| 8 | VMLU (GitHub ZaloAI-Jaist) | 10,880 | 4 / 25% | unclear | dataset licence "TBU" |
| 9 | ViLLM-Eval LAMBADA_vi | ? | cloze | native (claimed) | unverified |

Excluded: ViNLI (no access or licence), ViMMRC 2.0 (gated, small), Global PIQA vi (100 items), THPT sets (licence unclear), SEA-HELM (instruct-only).

**Suite.**
- At 100M: Belebele, m_hellaswag (vi).
- For 1B: INCLUDE, SeaExam M3Exam part, Global-MMLU, XCOPA.

**Caveats.**
- No verified Vietnamese base-model scores at 0.5–1B exist. We must produce our own reference scores (e.g. Qwen2.5-0.5B) under the same scorer.
- MMLU-derived and HellaSwag sets have a high contamination risk.

Open: VMLU licence; LAMBADA_vi licence/size; Global-MMLU vi translation method; INCLUDE vi split sizes.
