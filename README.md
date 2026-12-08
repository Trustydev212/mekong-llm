# Mekong LLM

**My first LLM:** a Vietnamese language model built from scratch, growing from 10M to 1B parameters.

Like the Mekong river, it starts as a small stream and grows step by step.
Every part is written by hand, so every part can be explained.

## Goals

1. **Learn by building.** Tokenizer, transformer, training loop, evaluation: all written from zero.
2. **Measure honestly.** Every claim comes with multiple seeds, a noise floor, and a script to reproduce it.
3. **Scale with evidence.** Move to a bigger model only when the smaller one proves something.

## Roadmap

| Stage | Size | Focus | Status |
|---|---|---|---|
| 0 | ~10M | Tokenizer, data pipeline, transformer, training loop | Done: 1.006 bpb ([results](docs/results/stage-0.md)) |
| 1 | ~100M | N-gram memory study, interpretability, first paper | Next |
| 2 | 10M–300M | Scaling laws, hyperparameter transfer, SFT | Planned |
| 3 | ~1B | Multi-GPU training, efficiency | Needs compute grant |

Details: [docs/roadmap.md](docs/roadmap.md).

## Quick start

```bash
pip install -e ".[dev]"
pytest
```

## Quality rules

- Code passes `ruff`, `mypy` and `pytest` in CI before merge.
- Every experiment has a config file, fixed seeds, and logged results.
- No data, checkpoints or secrets in the repository.

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
