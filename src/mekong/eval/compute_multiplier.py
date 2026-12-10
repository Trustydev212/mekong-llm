"""Express a bpb gain as a compute multiplier.

The multiplier is how much more training compute the baseline would need to reach the same bpb.
A bpb delta means different things at different scales: -0.01 is a lot near the loss floor and
little far from it. Converting through the measured scaling curve L(C) = E + B*C^-beta puts every
technique on one axis ("this trick is worth 1.2x compute") that can be compared across sizes and
against new ideas.

The curve is fitted exactly through three (compute, bpb) points of compute-optimal-ish runs. As a
sensitivity check, the same delta is also converted with a pure power law (E = 0) through the two
smallest points; the truth for small deltas usually lies between the two.

    python -m mekong.eval.compute_multiplier \
        --curve 1.207e16:0.9873 1.076e17:0.8692 1.095e18:0.7743 \
        --arms gate=-0.0119 normuon=-0.0133 --floor 0.009
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Curve:
    """L(C) = E + B * C**-beta."""

    e: float
    b: float
    beta: float

    def loss(self, c: float) -> float:
        return self.e + self.b * c**-self.beta

    def compute_for(self, loss: float) -> float:
        if loss <= self.e:
            return math.inf  # below the fitted floor: no amount of baseline compute gets there
        return ((loss - self.e) / self.b) ** (-1 / self.beta)


def fit_exact(points: list[tuple[float, float]]) -> Curve:
    """Exact fit through three (compute, loss) points; beta found by bisection."""
    (c1, l1), (c2, l2), (c3, l3) = sorted(points)
    target = (l1 - l2) / (l2 - l3)

    def ratio(beta: float) -> float:
        return (c1**-beta - c2**-beta) / (c2**-beta - c3**-beta)

    lo, hi = 1e-4, 2.0
    for _ in range(200):  # ratio(beta) grows with beta
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ratio(mid) < target else (lo, mid)
    beta = (lo + hi) / 2
    b = (l1 - l2) / (c1**-beta - c2**-beta)
    return Curve(e=l1 - b * c1**-beta, b=b, beta=beta)


def fit_power(points: list[tuple[float, float]]) -> Curve:
    """Pure power law (E = 0) through the two smallest-compute points."""
    (c1, l1), (c2, l2) = sorted(points)[:2]
    beta = math.log(l1 / l2) / math.log(c2 / c1)
    return Curve(e=0.0, b=l1 * c1**beta, beta=beta)


def multiplier(curve: Curve, c_base: float, delta: float) -> float:
    """Baseline compute, relative to c_base, to change its loss by ``delta`` (< 0 = better)."""
    return curve.compute_for(curve.loss(c_base) + delta) / c_base


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--curve", nargs=3, required=True, help="compute:bpb for three runs")
    ap.add_argument("--arms", nargs="+", required=True, help="name=delta_bpb at the smallest C")
    ap.add_argument("--floor", type=float, default=0.0, help="noise floor in bpb, also converted")
    args = ap.parse_args()
    points = []
    for p in args.curve:
        c, loss = p.split(":")
        points.append((float(c), float(loss)))
    exact, power = fit_exact(points), fit_power(points)
    c0 = min(c for c, _ in points)
    print(f"exact fit: E={exact.e:.3f} beta={exact.beta:.3f} | power law: beta={power.beta:.3f}")
    arms = [a.split("=") for a in args.arms]
    if args.floor:
        arms.append(["(noise floor)", str(-args.floor)])
    for name, d in arms:
        m1, m2 = multiplier(exact, c0, float(d)), multiplier(power, c0, float(d))
        print(f"{name:16s} {float(d):+.4f}  x{m1:.2f} (exact)  x{m2:.2f} (power law)")


if __name__ == "__main__":
    main()
