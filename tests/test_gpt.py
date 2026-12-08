import math

import torch

from mekong.model.gpt import GPT, GPTConfig, apply_rope, rope_tables

TINY = GPTConfig(vocab_size=97, seq_len=16, d_model=32, n_layer=2, n_head=4, ffn_hidden=64)


def expected_params(c: GPTConfig) -> int:
    per_block = 4 * c.d_model**2 + 3 * c.d_model * c.ffn_hidden + 2 * c.d_model
    return c.vocab_size * c.d_model + c.n_layer * per_block + c.d_model


def test_param_count_matches_formula() -> None:
    assert GPT(TINY).num_params() == expected_params(TINY)


def test_default_config_is_about_10m() -> None:
    n = expected_params(GPTConfig())
    assert 9.5e6 < n < 10.5e6


def test_logits_shape() -> None:
    idx = torch.randint(0, TINY.vocab_size, (3, 10))
    assert GPT(TINY)(idx).shape == (3, 10, TINY.vocab_size)


def test_causal_future_tokens_do_not_change_past_logits() -> None:
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    idx = torch.randint(0, TINY.vocab_size, (1, 12))
    changed = idx.clone()
    changed[0, 8:] = (changed[0, 8:] + 1) % TINY.vocab_size
    a, b = model(idx), model(changed)
    assert torch.allclose(a[0, :8], b[0, :8], atol=1e-5)
    assert not torch.allclose(a[0, 8:], b[0, 8:])


def test_initial_loss_near_uniform() -> None:
    torch.manual_seed(0)
    idx = torch.randint(0, TINY.vocab_size, (8, 16))
    targets = torch.randint(0, TINY.vocab_size, (8, 16))  # independent of the input
    loss = GPT(TINY)(idx, targets)
    assert abs(loss.item() - math.log(TINY.vocab_size)) < 0.3


def test_rope_preserves_norm_and_encodes_relative_position() -> None:
    cos, sin = rope_tables(32, 8, 10_000.0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    rot = lambda x, p: apply_rope(x, cos[p : p + 1], sin[p : p + 1])  # noqa: E731
    assert torch.allclose(rot(q, 5).norm(), q.norm(), atol=1e-5)
    # Same distance (3) at different absolute positions gives the same score.
    s1 = (rot(q, 7) * rot(k, 4)).sum()
    s2 = (rot(q, 20) * rot(k, 17)).sum()
    assert torch.allclose(s1, s2, atol=1e-4)


def test_overfits_one_batch() -> None:
    torch.manual_seed(0)
    model = GPT(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, TINY.vocab_size, (4, 16))
    y = torch.roll(x, -1, dims=1)
    for _ in range(150):
        loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_generate_appends_tokens() -> None:
    model = GPT(TINY).eval()
    out = model.generate(torch.zeros(2, 3, dtype=torch.long), max_new=5, top_k=10)
    assert out.shape == (2, 8)


def test_100m_preset_size_and_head_dim() -> None:
    from mekong.train.trainer import PRESETS

    c = PRESETS["100m"]
    assert 90e6 < expected_params(c) < 92e6
    assert c.d_model % c.n_head == 0 and (c.d_model // c.n_head) % 2 == 0  # RoPE needs even dims


def test_30m_preset_sits_between_10m_and_100m() -> None:
    from mekong.train.trainer import PRESETS

    c = PRESETS["30m"]
    assert 27e6 < expected_params(c) < 33e6
    assert (c.d_model // c.n_head) % 2 == 0
