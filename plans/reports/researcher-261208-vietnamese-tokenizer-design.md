# Vietnamese tokenizer design (research, 2026-12-08)

Source: researcher agent report, saved verbatim-in-substance by the lead. Claims marked "unverified" need checking.

## Vocab size vs model size
- Scaling Laws with Vocabulary (arXiv 2407.13623): optimal vocab grows with compute; but large vocab under-trains rare tokens when data-limited (our regime).
- Embedding share, tied embeddings:
  - 10M (d=256): 8k = 2.1M (21%), 16k = 42%, 32k = 84% (not viable).
  - 100M (d=768, 12L): 16k = 13%, 32k = 23%, 64k = 37%.
  - 1B (d=2048, 16L): 32k = 8%, 64k = 15%.

## Vietnamese specifics
- NFC mandatory: GPT-2/GPT-4 regex letter class `\p{L}` excludes combining marks `\p{M}`; under NFD a syllable is split at each diacritic. Include `\p{M}` in letter class as a safety net.
- Fertility of public tokenizers on Vietnamese (GPT-4o, Llama 3, Qwen, PhoBERT, Vistral, SeaLLM): not found in verified sources; measure locally.
- "Tokenization Tax" (NeurIPS 2026 workshop, single source): VN-specific 46K vocab = 1.23 tok/word vs 152K multilingual = 1.40.
- Reference measurement on a separate project's 32k ByteLevel BPE (NFC, space-prefixed): 97.9% of Vietnamese syllables are one token (99.5% for syllables with diacritics). So a word segmenter is likely unnecessary.

## Pre-tokenization
- GPT-2: `\p{N}+` merges long digit runs. GPT-4: `\p{N}{1,3}` gives non-aligned groups.
- Small models: split digits one by one (arithmetic-friendly); `\p{N}{1,3}` as an optional arm.
- Regex strings must be copied from tiktoken/HF sources after verification, not from memory.

## Newer ideas
- SuperBPE (2503.13423), BoundlessBPE (2504.00178), faster superword training (2604.05192): cross-word merges; English evidence; optional arm at 1B only.
- BLT (2412.09871), SpaceByte: byte-level; not practical at our budget.
- Rényi efficiency: weak/contested proxy (2306.16842, 2402.14614, 2506.03101); secondary metric only.

## Efficient BPE training
- Needed: unique-word frequency dict, pair -> words index, lazy max-heap with stale check; update only affected words per merge.
- Estimate pure Python 100MB / 32k merges: 20-90 min (unverified; time a 10MB run first). Naive recount: days.

## Metrics
- Fertility (tokens/word), bytes/token, % syllables as single token, on held-out VN text.
- Compare models with different tokenizers by bits-per-byte, never per-token CE.

## Recommendation
1. Byte-level BPE (256 bases), NFC, space-prefixed pre-tokens, `\p{M}` in letter class, single-digit split.
2. Vocab: stage 0 (10M) 8k; stage 1 (100M) 16k-32k by measured fertility gain; 1B 32k-64k.
3. Special tokens: `<|bos|>`, `<|eos|>`, `<|pad|>`.
4. No word segmenter unless an ablation wins. No tokenizer-free models now.

## Test checklist
- Round-trip exact for NFC; NFD input maps to NFC.
- Fertility, bytes/token, % syllables single-token per vocab size.
- Digits: `1234567`, `2026-12-08`, `3,5 tr`, `1.200.000 ₫`.
- Mixed English/code/URL text.
- Special tokens never split; stable IDs.
- Determinism: same corpus -> same merges.
- Timing on 10MB, extrapolate.

## Unresolved
1. Measure public tokenizers' Vietnamese fertility on our held-out set.
2. Verify regex strings verbatim.
3. Digit policy final choice.
