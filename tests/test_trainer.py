import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from mekong.data.pack import file_sha256, pack
from mekong.model.gpt import GPTConfig
from mekong.tokenizer.bpe import train_bpe
from mekong.train.trainer import TrainConfig, lr_at, train

TEXTS = ["Xin chào Việt Nam, đất nước tươi đẹp.", "Hà Nội mùa thu lá vàng.", "Sông Mê Kông."] * 40


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> TrainConfig:
    root = tmp_path_factory.mktemp("run")
    tok = train_bpe(TEXTS, vocab_size=300)
    tok_path = root / "tok.json"
    tok.save(tok_path)
    data = root / "tokens"
    pack(TEXTS, tok, data / "train.bin")
    pack(TEXTS[:30], tok, data / "val.bin")
    meta = {"tokenizer_sha256": file_sha256(tok_path), "vocab_size": tok.vocab_size}
    (data / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    model = GPTConfig(vocab_size=300, seq_len=16, d_model=32, n_layer=2, n_head=4, ffn_hidden=64)
    return TrainConfig(
        data=str(data),
        tokenizer=str(tok_path),
        batch_size=4,
        total_tokens=4 * 16 * 6,
        warmup_steps=2,
        eval_every=3,
        eval_tokens=256,
        device="cpu",
        model=model,
    )


def last_record(run: Path) -> dict:
    lines = (run / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    return json.loads(lines[-1])


def test_lr_schedule_shape() -> None:
    cfg = TrainConfig(total_tokens=64 * 512 * 1000, warmup_steps=100)
    assert lr_at(0, cfg) == pytest.approx(cfg.lr / 100)
    assert lr_at(99, cfg) == pytest.approx(cfg.lr)
    assert lr_at(cfg.steps, cfg) == pytest.approx(cfg.lr * cfg.min_lr_ratio)
    assert lr_at(500, cfg) < lr_at(200, cfg)


def test_training_runs_and_reports_bpb(setup: TrainConfig, tmp_path: Path) -> None:
    metrics = train(setup, tmp_path / "a")
    assert metrics["step"] == 6
    assert math.isfinite(metrics["val_loss"]) and metrics["val_bpb"] > 0
    assert (tmp_path / "a" / "checkpoint.pt").exists()


def test_resume_reproduces_uninterrupted_run(setup: TrainConfig, tmp_path: Path) -> None:
    train(setup, tmp_path / "full")
    train(setup, tmp_path / "split", max_steps=3)
    train(setup, tmp_path / "split", resume=True)
    full, split = last_record(tmp_path / "full"), last_record(tmp_path / "split")
    assert split["step"] == full["step"] == 6
    assert split["loss"] == pytest.approx(full["loss"], rel=1e-5)
    assert split["val_loss"] == pytest.approx(full["val_loss"], rel=1e-5)


@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_resume_with_muon_and_all_switches(
    setup: TrainConfig, tmp_path: Path, optimizer: str
) -> None:
    model = replace(
        setup.model, qk_norm=True, attn_gate=True, value_residual=True, canon=True, ngram_buckets=64
    )
    cfg = replace(setup, model=model, optimizer=optimizer)
    train(cfg, tmp_path / "full")
    train(cfg, tmp_path / "split", max_steps=3)
    train(cfg, tmp_path / "split", resume=True)
    full, split = last_record(tmp_path / "full"), last_record(tmp_path / "split")
    assert math.isfinite(full["val_loss"])
    assert split["loss"] == pytest.approx(full["loss"], rel=1e-5)


def test_anneal_switches_data_and_resumes_exactly(setup: TrainConfig, tmp_path: Path) -> None:
    from mekong.tokenizer.bpe import BPETokenizer

    tok = BPETokenizer.load(Path(setup.tokenizer))
    anneal = tmp_path / "anneal"
    pack(["Mê Kông chảy qua sáu nước, đổ ra biển Đông."] * 40, tok, anneal / "train.bin")
    meta = (Path(setup.data) / "meta.json").read_text(encoding="utf-8")
    (anneal / "meta.json").write_text(meta, encoding="utf-8")
    cfg = replace(setup, anneal_data=str(anneal), anneal_frac=0.5)
    assert cfg.anneal_start == 3 and setup.anneal_start == setup.steps == 6
    train(cfg, tmp_path / "full")
    train(cfg, tmp_path / "split", max_steps=2)  # resume before the switch...
    train(cfg, tmp_path / "split", resume=True, max_steps=4)  # ...and after it
    train(cfg, tmp_path / "split", resume=True)
    full, split = last_record(tmp_path / "full"), last_record(tmp_path / "split")
    assert split["loss"] == pytest.approx(full["loss"], rel=1e-5)
    plain = train(setup, tmp_path / "plain")
    assert full["loss"] != pytest.approx(plain["loss"], rel=1e-3)  # later batches differ
