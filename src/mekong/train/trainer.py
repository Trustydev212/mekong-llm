"""Training loop: AdamW, warmup + cosine decay, bf16 autocast, eval, checkpoints.

Usage:
    python -m mekong.train.trainer --run runs/s0-10m-seed0 --seed 0
    python -m mekong.train.trainer --run runs/s0-10m-seed0 --resume

Logs one JSON object per line to <run>/log.jsonl. Validation reports both loss
(nats per token) and bits per byte, the only number that is comparable across
tokenizers.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from mekong.data.loader import TokenWindows, check_meta
from mekong.data.pack import file_sha256
from mekong.model.gpt import GPT, GPTConfig
from mekong.tokenizer.bpe import BPETokenizer
from mekong.train.muon import MuonAdamW


@dataclass
class TrainConfig:
    data: str = "data/tokens"
    tokenizer: str = "tokenizer/mekong-bpe-8k.json"
    seed: int = 0
    batch_size: int = 64
    total_tokens: int = 200_000_000
    lr: float = 2e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_tokens: int = 1_000_000
    compile: bool = False
    optimizer: str = "adamw"  # adamw | muon | normuon
    # Annealing: for the last ``anneal_frac`` of steps, draw batches from ``anneal_data``
    # instead (e.g. the highest-quality documents), while the lr decays to its floor.
    anneal_data: str = ""
    anneal_frac: float = 0.0
    device: str = "auto"  # "auto" picks CUDA when available
    model: GPTConfig = field(default_factory=GPTConfig)

    @property
    def steps(self) -> int:
        return self.total_tokens // (self.batch_size * self.model.seq_len)

    @property
    def anneal_start(self) -> int:
        """First step that reads from ``anneal_data`` (== steps when annealing is off)."""
        if not self.anneal_data or self.anneal_frac <= 0:
            return self.steps
        return int(self.steps * (1 - self.anneal_frac))


# Named model sizes. "100m" is ~91M params: GPT-2-small width/depth with SwiGLU at 8/3 * d_model.
PRESETS: dict[str, GPTConfig] = {
    "10m": GPTConfig(),
    # ~30M: a middle point between 10m and 100m for model-size curves.
    "30m": GPTConfig(seq_len=1024, d_model=512, n_layer=8, n_head=8, ffn_hidden=1408),
    "100m": GPTConfig(seq_len=1024, d_model=768, n_layer=12, n_head=12, ffn_hidden=2048),
}


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to ``min_lr_ratio * lr``."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps))
    floor = cfg.lr * cfg.min_lr_ratio
    return floor + 0.5 * (cfg.lr - floor) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Weight decay only on 2-D weight matrices (not norms, convs or embedding tables).

    With muon/normuon, those same hidden matrices use Muon and the rest uses AdamW.
    """
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        is_table = name.startswith("embed") or ".tables." in name
        (decay if p.dim() == 2 and not is_table else no_decay).append(p)
    if cfg.optimizer in ("muon", "normuon"):
        return MuonAdamW(
            [
                {"params": decay, "weight_decay": cfg.weight_decay, "muon": True},
                {"params": no_decay, "weight_decay": 0.0, "muon": False},
            ],
            lr=cfg.lr,
            normuon=cfg.optimizer == "normuon",
        )
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)


@torch.no_grad()
def evaluate(
    model: GPT,
    tokens: np.ndarray,
    seq_len: int,
    max_tokens: int,
    bytes_per_token: float,
    device: torch.device,
    amp,
) -> dict[str, float]:
    """Mean loss over consecutive, non-overlapping windows from the start of ``tokens``."""
    model.eval()
    n_win = min((len(tokens) - 1) // seq_len, max(1, max_tokens // seq_len))
    total, count = 0.0, 0
    for s in range(0, n_win, 32):
        rows = [
            tokens[i * seq_len : i * seq_len + seq_len + 1] for i in range(s, min(n_win, s + 32))
        ]
        t = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        with amp():
            loss = model(t[:, :-1], t[:, 1:])
        total += loss.item() * len(rows)
        count += len(rows)
    model.train()
    loss = total / count
    return {"val_loss": loss, "val_bpb": loss / math.log(2) / bytes_per_token}


def val_bytes_per_token(tok: BPETokenizer, tokens: np.ndarray) -> float:
    lengths = np.array([len(tok.token_bytes(i)) for i in range(tok.vocab_size)])
    return float(lengths[tokens].mean())


def save_checkpoint(
    path: Path, model: GPT, opt, step: int, cfg: TrainConfig, loader, anneal=None
) -> None:
    tmp = path.with_suffix(".tmp")
    state = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "config": asdict(cfg),
        "loader_rng": loader.gen.get_state(),
    }
    if anneal is not None:
        state["anneal_rng"] = anneal.gen.get_state()
    torch.save(state, tmp)
    tmp.replace(path)  # atomic: a crash never leaves a half-written checkpoint


def train(cfg: TrainConfig, run: Path, resume: bool = False, max_steps: int | None = None) -> dict:
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    auto = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(auto if cfg.device == "auto" else cfg.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    def amp():
        if device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    data = Path(cfg.data)
    tok_path = Path(cfg.tokenizer)
    check_meta(data, file_sha256(tok_path))
    tok = BPETokenizer.load(tok_path)
    train_windows = TokenWindows(data / "train.bin", cfg.model.seq_len, seed=cfg.seed)
    anneal_windows = None
    if cfg.anneal_start < cfg.steps:
        check_meta(Path(cfg.anneal_data), file_sha256(tok_path))
        anneal_path = Path(cfg.anneal_data) / "train.bin"
        anneal_windows = TokenWindows(anneal_path, cfg.model.seq_len, seed=cfg.seed + 1)
    val_tokens = np.memmap(data / "val.bin", dtype=np.uint16, mode="r")
    bpt = val_bytes_per_token(tok, val_tokens)

    model = GPT(cfg.model).to(device)
    opt = make_optimizer(model, cfg)
    step = 0
    ckpt = run / "checkpoint.pt"
    if resume and ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        # map_location moves every tensor to the GPU; generator states must stay on the CPU
        train_windows.gen.set_state(state["loader_rng"].cpu())
        if anneal_windows is not None and "anneal_rng" in state:
            anneal_windows.gen.set_state(state["anneal_rng"].cpu())
        step = state["step"]
    else:
        (run / "config.json").write_text(json.dumps(asdict(cfg), indent=1), encoding="utf-8")
    fwd = torch.compile(model) if cfg.compile else model

    last_step = cfg.steps if max_steps is None else min(cfg.steps, max_steps)
    log = (run / "log.jsonl").open("a", encoding="utf-8")
    t0, tokens_since = time.time(), 0
    metrics: dict[str, float] = {}
    while step < last_step:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        source = train_windows
        if anneal_windows is not None and step >= cfg.anneal_start:
            source = anneal_windows
        x, y = (t.to(device, non_blocking=True) for t in source.batch(cfg.batch_size))
        with amp():
            loss = fwd(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        opt.step()
        step += 1
        tokens_since += x.numel()
        if step % 50 == 0 or step == last_step:
            dt = time.time() - t0
            rec = {
                "step": step,
                "loss": loss.item(),
                "lr": lr,
                "grad_norm": gnorm,
                "tok_per_s": tokens_since / dt,
            }
            t0, tokens_since = time.time(), 0
            if step % cfg.eval_every == 0 or step == last_step:
                rec |= evaluate(
                    model, val_tokens, cfg.model.seq_len, cfg.eval_tokens, bpt, device, amp
                )
                save_checkpoint(ckpt, model, opt, step, cfg, train_windows, anneal_windows)
                metrics = rec
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()})
            )
    log.close()
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--total-tokens", type=float, default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="10m")
    ap.add_argument("--data", default=TrainConfig.data)
    ap.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--warmup-steps", type=int, default=TrainConfig.warmup_steps)
    ap.add_argument("--eval-every", type=int, default=TrainConfig.eval_every)
    ap.add_argument("--optimizer", choices=("adamw", "muon", "normuon"), default="adamw")
    ap.add_argument("--qk-norm", action="store_true")
    ap.add_argument("--attn-gate", action="store_true")
    ap.add_argument("--value-residual", action="store_true")
    ap.add_argument("--canon", action="store_true")
    ap.add_argument("--ngram-buckets", type=int, default=0)
    ap.add_argument("--mlp", choices=("swiglu", "relu2"), default="swiglu")
    ap.add_argument("--anneal-data", default="", help="token dir for the final phase")
    ap.add_argument("--anneal-frac", type=float, default=0.0, help="share of steps, e.g. 0.2")
    ap.add_argument(
        "--ffn-hidden", type=int, default=None, help="override, for equal-size baselines"
    )
    args = ap.parse_args()
    model_cfg = replace(
        PRESETS[args.preset],
        qk_norm=args.qk_norm,
        attn_gate=args.attn_gate,
        value_residual=args.value_residual,
        canon=args.canon,
        ngram_buckets=args.ngram_buckets,
        mlp=args.mlp,
    )
    if args.ffn_hidden:
        model_cfg = replace(model_cfg, ffn_hidden=args.ffn_hidden)
    cfg = TrainConfig(
        data=args.data,
        seed=args.seed,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        compile=args.compile,
        optimizer=args.optimizer,
        anneal_data=args.anneal_data,
        anneal_frac=args.anneal_frac,
        model=model_cfg,
    )
    if args.total_tokens:
        cfg.total_tokens = int(args.total_tokens)
    train(cfg, args.run, resume=args.resume)


if __name__ == "__main__":
    main()
