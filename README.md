# Mekong LLM

[![CI](https://github.com/Trustydev212/mekong-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Trustydev212/mekong-llm/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
[![Live demo](https://img.shields.io/badge/demo-chat.futrixapi.com-3fe3ea.svg)](https://chat.futrixapi.com)

**A Vietnamese language model built from scratch**, from the tokenizer to the chat interface.
The goal is the most capability per unit of compute and data, grown in small, measured steps:
10M → 91M today, with 1B as the far target.

> **Try it:** **[chat.futrixapi.com](https://chat.futrixapi.com)**. Chat with **Mê**, the 91M
> model, running on a CPU. It works best when you paste a passage and ask about it.
> Every 👍 / 👎 / *Báo sai* (report an error) is used to train the next version.

*Tiếng Việt:* Mekong là mô hình ngôn ngữ tiếng Việt tự xây dựng từ đầu. Mời bạn trò chuyện thử với
Mê tại [chat.futrixapi.com](https://chat.futrixapi.com) và bấm 👍/👎 để góp ý giúp Mê giỏi hơn.

## Why this project

- **From scratch, so every part can be explained.** BPE tokenizer, data pipeline, transformer,
  optimizers, training loop, evaluation, fine-tuning and serving are written in this repository.
  Ideas from papers are cited in [docs/references.md](docs/references.md); no code is copied.
- **Honest measurement.** Hypotheses and pass criteria are written down before a run. Results are
  reported against our own baseline with several seeds and a noise floor, and failures are
  published as plainly as successes.
- **Small first, then scale what works.** A method moves up the size ladder (10M → 30M → 91M →
  larger) only after it beats the noise floor at the smaller size.

## Project history

[The story of Mê, from 10M to 91M](docs/history.md): every experiment that moved the numbers,
the ones that failed, and how we decided what to try next. The latest part covers December 2026:
multi-turn fine-tuning, a reading test with measured noise, the error map below, and a list of
[mistakes and detours](docs/history.md#mistakes-and-detours-so-you-can-skip-them) to skip.

![Wrong answers of the 91M model by kind](docs/images/history-dec-error-kinds.png)

## Current status

| Step | Result | Details |
| --- | --- | --- |
| Tokenizer and data | 8k-vocab Vietnamese BPE; deduplicated web + Wikipedia corpus | [data](docs/results/data-stage-0.md), [tokenizer](docs/results/tokenizer-stage-0.md) |
| 10M model | 1.006 validation bits per byte (bpb) | [stage 0](docs/results/stage-0.md) |
| Architecture and optimizer study | Attention output gate and NorMuon beat the noise floor at 10M; quality-filtered data and film subtitles did **not** help | [stage 1](docs/results/stage-1.md) |
| 91M pretraining | 8B tokens (~88 tokens per parameter), validation bpb **0.718**, still falling at the end | |
| Supervised fine-tuning | Grounded answers on held-out passages: judge score 0.18 → **0.94** / 3 | |
| Preference tuning (DPO) | **Did not pass** its pre-registered bar (+0.03 vs +0.20 needed); not deployed | |
| Chat behaviour (greetings, identity, easy facts, arithmetic) | In progress | |

Known weaknesses of the 91M model, measured on held-out answers: it invents numbers or names that
are not in the passage in about a third of answers, and its general knowledge is limited, so
questions without a passage are often answered poorly. These are the main targets of the next
experiments.

## How it is built

| Part | Where | Notes |
| --- | --- | --- |
| Data | [`src/mekong/data`](src/mekong/data) | download, Unicode normalisation, quality filters, dedup, packing into uint16 token files |
| Tokenizer | [`src/mekong/tokenizer`](src/mekong/tokenizer) | byte-level BPE trained on Vietnamese text |
| Model | [`src/mekong/model`](src/mekong/model) | GPT-style transformer with RoPE, optional attention output gate, KV cache |
| Training | [`src/mekong/train`](src/mekong/train) | pretraining (AdamW / Muon / NorMuon), SFT with answer-only loss, DPO |
| Evaluation | [`src/mekong/eval`](src/mekong/eval) | bits per byte, Vietnamese benchmarks, LLM-judge scoring, judge-free error metrics |
| Serving | [`src/mekong/serve`](src/mekong/serve) | FastAPI with streamed answers, rate limits, feedback logging, the web chat UI |
| Deployment | [`deploy/cloudflare-chat`](deploy/cloudflare-chat) | hardened Docker image behind a Cloudflare Tunnel |

## Quick start

```bash
git clone https://github.com/Trustydev212/mekong-llm.git
cd mekong-llm
pip install -e ".[dev]"
pytest
```

Train the 10M model (needs a prepared corpus, see [docs/results/data-stage-0.md](docs/results/data-stage-0.md)):

```bash
pip install -e ".[data]"
python -m mekong.data.pipeline --sources wiki fw2hq
python -m mekong.tokenizer.train --vocab-size 8192 --sample-chars 1e8
python -m mekong.train.trainer --run runs/s0-10m-seed0 --seed 0
```

Run the chat server locally with a checkpoint:

```bash
pip install -e ".[serve]"
python -m mekong.serve.chat_server --checkpoint runs/sft/long-v1/checkpoint.pt --port 8300
```

Model weights are not published yet.

## Roadmap

| Stage | Size | Focus | Status |
| --- | --- | --- | --- |
| 0 | ~10M | Tokenizer, data pipeline, transformer, training loop | Done |
| 1 | ~100M | Architecture, optimizer and data studies; 91M long run | Done |
| 2 | 10M–300M | Fine-tuning, chat, fewer copying errors, retrieval, scaling laws | **In progress** |
| 3 | ~1B | Multi-GPU training, efficiency | Needs a compute grant |

Details: [docs/roadmap.md](docs/roadmap.md).

## Contributing and feedback

The easiest way to help is to chat with Mê at [chat.futrixapi.com](https://chat.futrixapi.com) and
rate the answers. Conversations are stored to improve the model; please do not enter personal
information. Bug reports and questions are welcome in
[issues](https://github.com/Trustydev212/mekong-llm/issues).

Code standards: `ruff` and `pytest` pass before merge, every experiment has a config and fixed
seeds, and no data, checkpoints or secrets are committed.

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
