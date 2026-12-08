# Pretraining data curation methods (research, 2026-12-08)

Source: researcher agent report, saved by the lead. Tags: [V] read in paper, [S] search snippet, [U] unverified.
Lead correction: agent assumed 5.4-7.5 CU/h; our measured Colab A100 rate is ~9.6 CU/h, so 85 CU ≈ 9 A100-hours.

## 1. Heuristic filtering
- Gopher rules (2112.11446): word count, mean word length, symbol ratio, alpha ratio, stopwords.
- FineWeb (2406.17557) [V]: C4 terminal-punctuation rule removes ~30% tokens, dropped. Custom filters ~+1%.
- FineWeb2 (2506.20920) [V]: multilingual, no C4 rules; per-language LID threshold = median - 1σ in [0.3, 0.9]; GlotLID.
- Vietnamese adaptation (proposal): NFC; Unicode `\p{L}` alpha checks; re-measure word-length bounds on a VN sample; VN stopword list; loose punctuation rules; fix legacy encodings (TCVN3/VNI mojibake).

## 2. Deduplication
- Lee et al. 2021 (2107.06499): dedup cuts memorized output ~10x.
- FineWeb [V]: MinHash 14 buckets x 8 hashes, 5-grams. Per-snapshot dedup better than global across 96 snapshots.
- FineWeb2 [V]: global per-language MinHash. Conflict with FW1 likely scope-related [U].
- Plan: exact dedup + MinHash 14x8 on 5-grams of syllables.

## 3. Model-based quality filtering
- FineWeb-Edu [V]: LLM-labeled ~450k docs on 0-5 edu scale, small classifier, threshold 3; big gains on MMLU/ARC at small scale.
- DCLM fastText (2406.11794) [S]: bigram fastText, positives = instruction/ELI5 text.
- FineWeb2-HQ (2502.10361) [S], JQL (2505.22232) [S]: multilingual classifiers; JQL = regression head on frozen multilingual encoder, cheap.
- No Vietnamese edu classifier found [S].
- Cheap recipe: 10-20k VN docs -> label 0-5 with an open-weight permissive LLM (licence must allow training on outputs) -> fastText or frozen-encoder head -> keep top 10-30%.

## 4. Mixing
- DoReMi, RegMix (2407.01492), Data Mixing Laws (2403.16952): too costly for our budget. Skip.
- Repetition Mismatch (2606.07597) [S]: cap repeats of top-quality subset.
- Practical: 2-3 fixed mix arms, pick by one proxy run.

## 5. Synthetic / rephrasing
- WRAP (2401.16380), Nemotron-CC (2412.02595), Cosmopedia: strong English gains, generation-heavy and licence-sensitive. Later, only with permissive generator. Model collapse risk (Shumailov 2024).

## 6. Curriculum / annealing
- WSD schedule (MiniCPM 2404.06395); OLMo 2 (2501.00656) mid-training on high-quality mix in last 5-10%; SmolLM3 stage mixes.
- Apply: final 10-20% of tokens from the top-quality subset during LR decay (nearly free).

## 7. Contamination
- 13-gram overlap check (GPT-3 style) of training data vs VN eval sets; misses paraphrases.

## 8. Small-model recipes
- SmolLM2 (2502.02737): data-centric, staged mixes. MobileLLM (2402.14905): deep-thin architecture matters at <1B.
- Common Corpus / Pleias (2506.01732): openly licensed data.
- VN corpora mentioned: FineWeb2 vie_Latn, VietVault (gated), ViTco, PhoGPT corpus (2311.02945) [S].

## Priorities
| # | Item | Stage | Effort |
|---|---|---|---|
| 1 | NFC + language ID (GlotLID) | 0 | 0.5-1 d |
| 2 | VN-tuned heuristics, no C4 punct rule | 0 | 1-2 d |
| 3 | Exact + MinHash dedup | 0 | 1-2 d |
| 4 | 13-gram decontamination vs VN evals | 0 | 0.5 d |
| 5 | VN edu-quality classifier | 0-1 | 2-3 d |
| 6 | WSD decay + anneal on top subset | 1 | ~0 |
| 7 | 2-3 mix arms, repetition cap | 1 | <1 d |
| 8 | Rephrasing low-quality web | later | high |
| - | RegMix/DoReMi, Cosmopedia-scale synthetic, human labels, C4 rules | skip | - |

## Pipeline order
download -> NFC + mojibake fix -> language ID -> heuristics -> exact + MinHash dedup -> decontaminate -> quality score -> mix -> pack (EOS per doc).

## Unresolved
1. FW1 vs FW2 dedup scope for VN: small A/B.
2. Annotator licence for quality labels.
3. VN heuristic thresholds: measure on samples.
4. Whether FineWeb2 vie_Latn already has usable quality columns.
