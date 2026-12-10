# ruff: noqa: RUF001  (the charts use the real multiplication sign)
"""Draw the charts of docs/history.md as plain SVG (no plotting library needed).

Every number here is copied from docs/results/stage-1.md, the phase-07 transfer check and the
long-run log; change them there first. Run from the repository root:

    python docs/images/make_history_charts.py
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

OUT = Path(__file__).parent
BLUE, ORANGE, RED, GRAY = "#257de0", "#f47230", "#ec4647", "#a3a3a3"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f1f1f1"
FONT = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"


def text(x, y, s, size=12, color=INK, anchor="start", weight="normal"):
    return (
        f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{color}' "
        f"text-anchor='{anchor}' font-weight='{weight}' {FONT}>{escape(s)}</text>"
    )


def svg(width, height, body, title):
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}' role='img' aria-label='{escape(title)}'>"
        f"<title>{escape(title)}</title>"
        f"<rect width='{width}' height='{height}' fill='#ffffff'/>" + "".join(body) + "</svg>\n"
    )


def ideas_as_compute() -> str:
    """Each idea at 10M as a compute multiplier, plus the 91M transfer check."""
    rows = [
        ("NorMuon optimizer", 1.24, "10M"),
        ("Attention output gate", 1.22, "10M"),
        ("Muon optimizer", 1.17, "10M"),
        ("N-gram memory", 1.12, "10M"),
        ("ReLU² MLP", 1.09, "10M"),
        ("Canon layers", 1.07, "10M"),
        ("Value residual", 1.07, "10M"),
        ("QK-norm", 1.06, "10M"),
        ("Anneal on 'edu' data", 0.81, "10M"),
        ("'Edu' quality filter", 0.33, "10M"),
        ("Gate + NorMuon at 91M", 2.06, "91M"),
    ]
    floor = 1.16
    w, left, right, top, row_h = 760, 190, 70, 70, 28
    h = top + row_h * (len(rows) + 1) + 64
    lo, hi = math.log2(0.25), math.log2(2.5)

    def x(v):
        return left + (math.log2(v) - lo) / (hi - lo) * (w - left - right)

    b = [
        text(16, 26, "Every idea as a compute multiplier", 16, weight="bold"),
        text(
            16,
            46,
            "How much more compute the baseline would need to match it (log scale).",
            12,
            INK2,
        ),
    ]
    y0, y1 = top - 8, top + row_h * (len(rows) + 1) - 8
    b.append(
        f"<rect x='{x(1 / floor):.1f}' y='{y0}' width='{x(floor) - x(1 / floor):.1f}' "
        f"height='{y1 - y0}' fill='{BAND}'/>"
    )
    b.append(
        text((x(1 / floor) + x(floor)) / 2, y1 + 14, "noise floor (3 seeds)", 11, INK2, "middle")
    )
    for v in (0.25, 0.5, 1, 2):
        b.append(f"<line x1='{x(v):.1f}' x2='{x(v):.1f}' y1='{y0}' y2='{y1}' stroke='{GRID}'/>")
        b.append(text(x(v), y1 + 30, f"{v:g}×", 11, INK2, "middle"))
    b.append(f"<line x1='{x(1):.1f}' x2='{x(1):.1f}' y1='{y0}' y2='{y1}' stroke='{INK2}'/>")
    for i, (name, v, size) in enumerate(rows):
        yy = top + row_h * (i + (1 if size == "91M" else 0))
        color = BLUE if v >= floor else RED if v <= 1 / floor else GRAY
        x_a, x_b = sorted((x(1), x(v)))
        b.append(
            f"<rect x='{x_a:.1f}' y='{yy:.1f}' width='{max(x_b - x_a, 2):.1f}' height='16' "
            f"rx='4' fill='{color}'/>"
        )
        b.append(text(left - 10, yy + 12, name, 12, INK, "end"))
        label = "2.1–2.3×" if size == "91M" else f"{v:g}×"
        lx = x_b + 6 if v >= 1 else x_a - 6
        b.append(text(lx, yy + 12, label, 12, INK, "start" if v >= 1 else "end", "bold"))
    sep = top + row_h * (len(rows) - 1) + 6
    b.append(f"<line x1='16' x2='{w - 16}' y1='{sep}' y2='{sep}' stroke='{GRID}'/>")
    legend_y = h - 12
    for k, (lab, col) in enumerate(
        [("beats the floor", BLUE), ("inside the floor", GRAY), ("worse than baseline", RED)]
    ):
        lx = 16 + k * 170
        b.append(f"<rect x='{lx}' y='{legend_y - 10}' width='12' height='12' rx='3' fill='{col}'/>")
        b.append(text(lx + 18, legend_y, lab, 12, INK2))
    return svg(w, h, b, "Every idea as a compute multiplier")


def predicted_vs_measured() -> str:
    """Pre-registered prediction vs measured change in val bpb, 10M, mean of 3 seeds."""
    rows = [
        ("NorMuon optimizer", -0.017, -0.0133),
        ("Attention output gate", -0.005, -0.0119),
        ("Muon optimizer", -0.015, -0.0096),
        ("N-gram memory", -0.020, -0.0070),
        ("ReLU² MLP", 0.003, -0.0051),
        ("Canon layers", -0.010, -0.0044),
        ("Value residual", -0.007, -0.0041),
        ("QK-norm", 0.000, -0.0036),
    ]
    w, left, right, top, row_h = 760, 190, 40, 76, 30
    h = top + row_h * len(rows) + 62
    lo, hi = -0.022, 0.006

    def x(v):
        return left + (v - lo) / (hi - lo) * (w - left - right)

    b = [
        text(16, 26, "Prediction (written first) vs result", 16, weight="bold"),
        text(16, 46, "Change in validation bits per byte at 10M. Lower is better.", 12, INK2),
    ]
    y0, y1 = top - 12, top + row_h * len(rows) - 6
    b.append(
        f"<rect x='{x(-0.009):.1f}' y='{y0}' width='{x(min(0.009, hi)) - x(-0.009):.1f}' "
        f"height='{y1 - y0}' fill='{BAND}'/>"
    )
    b.append(text(x(-0.009) + 4, y1 + 14, "inside the noise floor", 11, INK2))
    for v in (-0.02, -0.015, -0.01, -0.005, 0.0, 0.005):
        b.append(f"<line x1='{x(v):.1f}' x2='{x(v):.1f}' y1='{y0}' y2='{y1}' stroke='{GRID}'/>")
        b.append(text(x(v), y1 + 30, f"{v:+.3f}" if v else "0", 11, INK2, "middle"))
    for i, (name, pred, meas) in enumerate(rows):
        yy = top + row_h * i
        b.append(text(left - 10, yy + 4, name, 12, INK, "end"))
        b.append(
            f"<line x1='{x(pred):.1f}' x2='{x(meas):.1f}' y1='{yy}' y2='{yy}' "
            f"stroke='{GRAY}' stroke-width='2'/>"
        )
        b.append(
            f"<circle cx='{x(pred):.1f}' cy='{yy}' r='5' fill='#ffffff' stroke='{ORANGE}' "
            f"stroke-width='2'/>"
        )
        b.append(
            f"<circle cx='{x(meas):.1f}' cy='{yy}' r='5' fill='{BLUE}' stroke='#ffffff' "
            f"stroke-width='2'/>"
        )
    ly = h - 12
    b.append(
        f"<circle cx='22' cy='{ly - 4}' r='5' fill='#ffffff' stroke='{ORANGE}' stroke-width='2'/>"
    )
    b.append(text(32, ly, "predicted before the run", 12, INK2))
    b.append(f"<circle cx='212' cy='{ly - 4}' r='5' fill='{BLUE}'/>")
    b.append(text(222, ly, "measured (3 seeds)", 12, INK2))
    b.append(text(w - 16, ly, "mean error 0.006 bpb", 12, INK2, "end"))
    return svg(w, h, b, "Prediction vs result for eight ideas at 10M")


def bpb_vs_compute() -> str:
    """Validation bpb against training compute (6·N·D): size ladder and the 91M long run."""
    ladder = [(1.2e16, 0.987, "10M"), (1.1e17, 0.869, "30M"), (1.1e18, 0.774, "91M")]
    long_run = [
        (6 * 91e6 * t, v)
        for t, v in ((0.66e9, 0.833), (2.0e9, 0.793), (3.9e9, 0.765), (8.0e9, 0.718))
    ]
    w, h, left, right, top, bottom = 760, 420, 64, 150, 70, 56
    lx0, lx1, y_lo, y_hi = 16, 19, 0.68, 1.03

    def x(c):
        return left + (math.log10(c) - lx0) / (lx1 - lx0) * (w - left - right)

    def y(v):
        return top + (y_hi - v) / (y_hi - y_lo) * (h - top - bottom)

    b = [
        text(16, 26, "Validation bits per byte vs training compute", 16, weight="bold"),
        text(16, 46, "Lower is better. Compute = 6 × parameters × tokens (log scale).", 12, INK2),
    ]
    for v in (0.7, 0.8, 0.9, 1.0):
        b.append(
            f"<line x1='{left}' x2='{w - right}' y1='{y(v):.1f}' y2='{y(v):.1f}' stroke='{GRID}'/>"
        )
        b.append(text(left - 8, y(v) + 4, f"{v:.1f}", 11, INK2, "end"))
    for e in (16, 17, 18, 19):
        b.append(
            f"<text x='{x(10**e):.1f}' y='{h - bottom + 18}' font-size='11' fill='{INK2}' "
            f"text-anchor='middle' {FONT}>10<tspan dy='-5' font-size='9'>{e}</tspan>"
            "<tspan dy='5'> FLOPs</tspan></text>"
        )

    def series(points, color, dashed=False):
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{x(c):.1f},{y(v):.1f}" for i, (c, v) in enumerate(points)
        )
        dash = " stroke-dasharray='6 4'" if dashed else ""
        out = [f"<path d='{d}' fill='none' stroke='{color}' stroke-width='2'{dash}/>"]
        out += [
            f"<circle cx='{x(c):.1f}' cy='{y(v):.1f}' r='4.5' fill='{color}' stroke='#ffffff' "
            f"stroke-width='2'/>"
            for c, v in points
        ]
        return out

    b += series([(c, v) for c, v, _ in ladder], BLUE, dashed=True)
    for c, v, name in ladder:
        dy = 20 if name == "91M" else -8
        b.append(text(x(c) + 10, y(v) + dy, f"{name}: {v:.3f}", 12, INK))
    b += series(long_run, ORANGE)
    c, v = long_run[-1]
    b.append(text(x(c) + 10, y(v) + 4, "0.718", 12, INK, weight="bold"))
    b.append(text(x(long_run[0][0]) - 8, y(long_run[0][1]) - 10, "0.833", 11, INK2, "end"))
    lx = w - right + 20
    b.append(
        f"<line x1='{lx}' x2='{lx + 22}' y1='{top + 4}' y2='{top + 4}' stroke='{BLUE}' "
        f"stroke-width='2' stroke-dasharray='6 4'/>"
    )
    b.append(text(lx, top + 22, "Size ladder,", 12, INK2))
    b.append(text(lx, top + 37, "~20 tokens/param", 12, INK2))
    b.append(
        f"<line x1='{lx}' x2='{lx + 22}' y1='{top + 62}' y2='{top + 62}' stroke='{ORANGE}' "
        f"stroke-width='2'/>"
    )
    b.append(text(lx, top + 80, "91M long run,", 12, INK2))
    b.append(text(lx, top + 95, "gate + NorMuon,", 12, INK2))
    b.append(text(lx, top + 110, "8B tokens", 12, INK2))
    b.append(
        text(
            16,
            h - 12,
            "Long-run points before the end sit higher: the learning rate had not decayed yet.",
            11,
            INK2,
        )
    )
    return svg(w, h, b, "Validation bits per byte vs training compute")


def main() -> None:
    charts = {
        "history-ideas-as-compute.svg": ideas_as_compute(),
        "history-predicted-vs-measured.svg": predicted_vs_measured(),
        "history-bpb-vs-compute.svg": bpb_vs_compute(),
    }
    for name, body in charts.items():
        (OUT / name).write_text(body, encoding="utf-8", newline="\n")
        print(OUT / name)


if __name__ == "__main__":
    main()
