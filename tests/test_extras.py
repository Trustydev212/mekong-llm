from dataclasses import replace

import pytest
import torch

from mekong.model.extras import ngram_ids
from mekong.model.gpt import GPT, GPTConfig
from mekong.train.muon import MuonAdamW, orthogonalize

TINY = GPTConfig(vocab_size=97, seq_len=16, d_model=32, n_layer=3, n_head=4, ffn_hidden=64)
FLAGS = {
    "qk_norm": {"qk_norm": True},
    "attn_gate": {"attn_gate": True},
    "value_residual": {"value_residual": True},
    "canon": {"canon": True},
    "ngram": {"ngram_buckets": 101, "ngram_dim": 8},
    "relu2": {"mlp": "relu2", "ffn_hidden": 96},
    "all": {
        "qk_norm": True,
        "attn_gate": True,
        "value_residual": True,
        "canon": True,
        "ngram_buckets": 101,
        "ngram_dim": 8,
    },
}


def test_default_model_has_no_extra_parameters() -> None:
    names = [n for n, _ in GPT(TINY).named_parameters()]
    assert not [n for n in names if any(k in n for k in ("gate", "v_mix", "canon", "ngram"))]


@pytest.mark.parametrize("flag", sorted(FLAGS))
def test_switches_keep_the_model_causal(flag: str) -> None:
    torch.manual_seed(0)
    model = GPT(replace(TINY, **FLAGS[flag])).eval()
    for p in model.parameters():  # zero-init pieces (canon) must not hide a leak
        p.data.add_(0.05 * torch.randn_like(p))
    idx = torch.randint(0, TINY.vocab_size, (2, 12))
    changed = idx.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % TINY.vocab_size
    a, b = model(idx), model(changed)
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5)
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_canon_starts_as_identity() -> None:
    idx = torch.randint(0, TINY.vocab_size, (2, 12))
    torch.manual_seed(1)
    plain = GPT(TINY)
    torch.manual_seed(1)
    canon = GPT(replace(TINY, canon=True))
    assert torch.allclose(plain(idx), canon(idx), atol=1e-6)


def test_ngram_ids_are_deterministic_and_in_range() -> None:
    idx = torch.randint(0, 97, (2, 10))
    h = ngram_ids(idx, 3, buckets=101)
    assert torch.equal(h, ngram_ids(idx, 3, buckets=101))
    assert (h[:, :2] == 0).all() and (h[:, 2:] >= 1).all() and (h < 101).all()
    same = idx.clone()
    same[:, 0] = (same[:, 0] + 1) % 97  # only changes n-grams that include position 0
    assert torch.equal(ngram_ids(same, 3, 101)[:, 3:], h[:, 3:])


def test_orthogonalize_flattens_singular_values() -> None:
    torch.manual_seed(0)
    g = torch.randn(64, 32) @ torch.diag(torch.logspace(-1, 1, 32))
    s = torch.linalg.svdvals(orthogonalize(g).float())
    assert s.max() < 1.3 and s.min() > 0.5  # quintic NS lands roughly in [0.7, 1.2]


@pytest.mark.parametrize("normuon", [False, True])
def test_muon_fits_one_batch(normuon: bool) -> None:
    torch.manual_seed(0)
    model = GPT(TINY)
    mats = [p for n, p in model.named_parameters() if p.dim() == 2 and "embed" not in n]
    rest = [p for n, p in model.named_parameters() if not (p.dim() == 2 and "embed" not in n)]
    opt = MuonAdamW(
        [{"params": mats, "muon": True}, {"params": rest, "muon": False}],
        lr=3e-3,
        normuon=normuon,
    )
    x = torch.randint(0, TINY.vocab_size, (4, 16))
    y = torch.roll(x, -1, dims=1)
    for _ in range(150):
        loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2


def test_relu2_at_1_5x_width_matches_swiglu_size() -> None:
    swiglu = GPT(TINY).num_params()
    relu2 = GPT(replace(TINY, mlp="relu2", ffn_hidden=TINY.ffn_hidden * 3 // 2)).num_params()
    assert relu2 == swiglu
