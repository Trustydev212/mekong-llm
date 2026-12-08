"""Muon / NorMuon for hidden weight matrices, AdamW for everything else, in one optimizer.

Muon (Jordan et al., 2024) replaces each matrix update by the nearest semi-orthogonal
matrix of its momentum, computed with a few Newton-Schulz iterations. All directions
of the update then move by the same amount, instead of a few dominant ones.
NorMuon (2025) additionally divides each output row by a running RMS of its update,
so no single neuron gets much larger steps than the others.

Updates are rescaled to an RMS of 0.2 (as in Moonlight, 2025), which matches a typical
AdamW update size, so one learning rate and schedule drive both kinds of parameters.
Param groups carry ``"muon": True`` for matrices that use Muon.
"""

from __future__ import annotations

import torch

# Quintic Newton-Schulz coefficients from the Muon reference implementation.
_NS_COEFFS = (3.4445, -4.7750, 2.0315)
UPDATE_RMS = 0.2


def orthogonalize(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate U V^T of g = U S V^T (all singular values pushed towards 1)."""
    a, b, c = _NS_COEFFS
    x = g.bfloat16()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return (x.T if tall else x).to(g.dtype)


class MuonAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        groups: list[dict],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        momentum: float = 0.95,
        normuon: bool = False,
    ) -> None:
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": 0.0, "muon": False}
        super().__init__(groups, defaults)
        self.momentum, self.normuon = momentum, normuon

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if wd:
                    p.mul_(1 - lr * wd)  # decoupled weight decay
                if group["muon"]:
                    self._muon(p, state, lr, group["betas"][1], group["eps"])
                else:
                    self._adamw(p, state, lr, group["betas"], group["eps"])

    def _muon(self, p: torch.Tensor, state: dict, lr: float, beta2: float, eps: float) -> None:
        assert p.grad is not None and p.dim() == 2, "Muon expects 2-D weight matrices"
        if "buf" not in state:
            state["buf"] = torch.zeros_like(p)
            if self.normuon:
                state["row_sq"] = torch.zeros(p.size(0), 1, device=p.device, dtype=torch.float32)
        buf = state["buf"].mul_(self.momentum).add_(p.grad)
        u = orthogonalize(p.grad.add(buf, alpha=self.momentum)).float()  # Nesterov momentum
        if self.normuon:
            state["row_sq"].mul_(beta2).add_(u.pow(2).mean(1, keepdim=True), alpha=1 - beta2)
            u = u / (state["row_sq"].sqrt() + eps)
        u = u * (UPDATE_RMS / (u.pow(2).mean().sqrt() + eps))
        p.add_(u.to(p.dtype), alpha=-lr)

    @staticmethod
    def _adamw(
        p: torch.Tensor, state: dict, lr: float, betas: tuple[float, float], eps: float
    ) -> None:
        assert p.grad is not None
        if "m" not in state:
            state["t"] = 0
            state["m"] = torch.zeros_like(p)
            state["v"] = torch.zeros_like(p)
        state["t"] += 1
        b1, b2 = betas
        state["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
        state["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
        m_hat = state["m"] / (1 - b1 ** state["t"])
        v_hat = state["v"] / (1 - b2 ** state["t"])
        p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
