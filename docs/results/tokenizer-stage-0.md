# Stage 0 tokenizer report

Trained with `python -m mekong.tokenizer.train --vocab-size N --sample-chars 1e8` (seed 0) on a
100M-char hash sample of the cleaned train split; measured on the full val split (1,028 docs, 4.0M chars).

| Tokenizer | Vocab | Tokens / word | Bytes / token | Syllables as 1 token | Train time |
|---|---|---|---|---|---|
| Mekong BPE 4k | 4,096 | 1.337 | 4.49 | 92.3% | 16.8 s |
| **Mekong BPE 8k (chosen)** | **8,192** | **1.268** | **4.73** | **96.0%** | 21.5 s |
| Mekong BPE 16k | 16,384 | 1.230 | 4.88 | 97.6% | 25.6 s |
| GPT-4 `cl100k_base` | 100,277 | 2.219 | 2.71 | n/a | n/a |
| GPT-4o `o200k_base` | 200,019 | 1.374 | 4.37 | n/a | n/a |

"Word" = whitespace-separated unit (for Vietnamese, a syllable). Train time is pure Python on one CPU core.

## Decision
8k for stage 0. Going to 16k saves only 3% of tokens but doubles the embedding table
(at d_model=256: 2.1M -> 4.2M params, from ~21% to ~42% of a 10M model).

## Notes
- A Vietnamese-only 8k vocabulary compresses Vietnamese better than GPT-4o's 200k multilingual one.
- Digits are split one by one by design, which costs a few tokens on number-heavy text.
