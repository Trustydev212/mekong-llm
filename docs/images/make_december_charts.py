# ruff: noqa: RUF001  (the charts use the real multiplication and minus signs)
"""Draw the December 2026 charts of docs/history.md as PNG files (needs matplotlib).

Every number is copied from the experiment records summarised in docs/history.md; the comment
above each data block names the record. Run from the repository root:

    python docs/images/make_december_charts.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
BLUE, ORANGE, RED, GRAY, GREEN, AMBER = (
    "#257de0",
    "#f47230",
    "#ec4647",
    "#a3a3a3",
    "#2e9e5b",
    "#d99a00",
)
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f1f1f1"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 10.5,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 160,
    }
)


def titled(fig, title: str, subtitle: str, top: float) -> None:
    fig.text(0.02, 0.975, title, fontsize=14, fontweight="bold", va="top")
    fig.text(
        0.02, 0.975 - 0.42 / fig.get_figheight(), subtitle, fontsize=10.5, color=INK2, va="top"
    )
    fig.subplots_adjust(top=top)


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)
    print(OUT / name)


def sft_gates() -> None:
    """Gate metrics of the multi-turn fine-tunes against the deployed v2."""
    # Source: sft-v3-results and sft-v3.1-results (2026-12-10). Means of 3 seeds; v3.1 = arm fix.
    # (metric, v2, v3, v3.1, gate value, pass side: +1 = at or above, -1 = at or below)
    rows = [
        ("Follow-up coverage", 48.5, 46.3, 50.4, 58.5, 1),
        ("Recall of a turn-1 detail", 1.2, 59.9, 62.2, 60, 1),
        ("Names the personal project", 0, 68.2, 65.1, 80, 1),
        ("Abstains when it should", 4, 85.3, 72.0, 50, 1),
        ("False abstain", 0, 19.5, 6.1, 10, -1),
        ("Invented numbers", 28.1, 11.2, 15.7, 28.1, -1),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.9))
    titled(
        fig,
        "Multi-turn fine-tunes against their gates",
        "Share of held-out answers, %. Shaded = the side of the gate that passes. "
        "v2 saw no earlier turns.",
        0.75,
    )
    for i, (_, v2, v3, v31, gate, side) in enumerate(rows):
        y = len(rows) - 1 - i
        lo, hi = (gate, 100) if side > 0 else (0, gate)
        ax.barh(y, hi - lo, left=lo, height=0.62, color=BAND, zorder=0)
        ax.plot([gate, gate], [y - 0.31, y + 0.31], color=INK2, lw=1.2, zorder=1)
        ax.plot([min(v2, v3, v31), max(v2, v3, v31)], [y, y], color=GRID, lw=2, zorder=1)
        for v, color, marker in ((v3, BLUE, "o"), (v31, ORANGE, "D"), (v2, GRAY, "s")):
            ax.scatter(v, y, s=42, color=color, marker=marker, edgecolor="white", lw=1.5, zorder=3)
        ax.text(102, y, f"{v2:g} → {v3:g} → {v31:g}", va="center", fontsize=9.5, color=INK2)
    ax.text(102, len(rows) - 0.42, "v2 → v3 → v3.1", va="center", fontsize=9.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], color=INK)
    ax.set_xlim(-3, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    handles = [
        plt.Line2D(
            [],
            [],
            marker=m,
            color="none",
            markerfacecolor=c,
            markeredgecolor="white",
            markersize=9,
            label=lab,
        )
        for lab, c, m in (("v2 (deployed)", GRAY, "s"), ("v3", BLUE, "o"), ("v3.1", ORANGE, "D"))
    ]
    handles.append(plt.Line2D([], [], color=INK2, lw=1.2, label="gate"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.84),
        ncol=4,
        frameon=False,
        fontsize=10,
        handletextpad=0.3,
        columnspacing=1.6,
    )
    fig.subplots_adjust(left=0.25, right=0.83, bottom=0.08)
    save(fig, "history-dec-sft-gates.png")


def seed_dots(ax, x: float, values, color: str, labels: bool = True) -> None:
    """One dot per seed, spread sideways a little so equal values stay visible."""
    offsets = [(-0.09, 0, 0.09)[k % 3] for k in range(len(values))]
    for k, v in enumerate(values):
        ax.scatter(x + offsets[k], v, s=60, color=color, edgecolor="white", lw=1.5, zorder=3)
    if labels:
        mean = sum(values) / len(values)
        ax.plot([x - 0.22, x + 0.22], [mean, mean], color=INK, lw=1.4, zorder=2)


def reading_seeds() -> None:
    """Pooled hit rate on the reading test, one dot per fine-tuning seed."""
    # Source: reading-test-baseline-and-error-map (2026-12-11), pooled hit, seeds 0 / 1 / 2.
    data = {"10M": [21.1, 21.9, 19.4], "91M": [40.4, 39.3, 40.1]}
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    titled(
        fig,
        "Reading test: three seeds per size",
        "Answers containing the gold span, %, on 2,180 answerable questions.",
        0.8,
    )
    for i, values in enumerate(data.values()):
        seed_dots(ax, i, values, BLUE)
        ax.text(i + 0.3, sum(values) / 3, f"{min(values):g}–{max(values):g}", va="center")
    ax.set_xticks(range(2), [f"{k} parameters" for k in data], color=INK)
    ax.set_xlim(-0.6, 1.8)
    ax.set_ylim(0, 50)
    ax.set_ylabel("Pooled hit rate, %")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.text(
        0.02,
        0.02,
        "Dot = one seed, bar = mean. Seed spread (SD): about 1.3 points at 10M, 0.6 at 91M.",
        fontsize=9.5,
        color=INK2,
    )
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.17)
    save(fig, "history-dec-reading-test-seeds.png")


def error_kinds() -> None:
    """Wrong answers of the 91M model by kind: the range over the 3 seeds."""
    # Source: reading-test-baseline-and-error-map (2026-12-11), "Wrong answers by kind".
    # The record gives the range over seeds, not per-seed values, so the range is what is drawn.
    rows = [
        ("Copies passage words\nfrom the wrong place", 49, 62),
        ("Different wording,\ngold span absent", 22, 29),
        ("Number or name\nnot in the passage", 11, 14),
        ("Abstains although the\npassage has the answer", 4, 7),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    titled(
        fig,
        "Where the 91M model's wrong answers come from",
        "Share of wrong answers, %. Each bar spans the lowest and highest of 3 seeds.",
        0.8,
    )
    for i, (_, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, hi - lo, left=lo, height=0.42, color=RED if i == 0 else GRAY, zorder=2)
        ax.text(hi + 1.5, y, f"{lo}–{hi}%", va="center", fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], color=INK)
    ax.set_xlim(0, 75)
    ax.set_xlabel("Share of wrong answers, %")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.28, right=0.97, bottom=0.15)
    save(fig, "history-dec-error-kinds.png")


def hit_by_condition() -> None:
    """Hit rate of the 91M model by question/passage condition (seeds 0 / 1 / 2)."""
    # Source: reading-test-baseline-and-error-map (2026-12-11), "Hit rate by condition".
    panels = [
        (
            "Question words found\nin the answer sentence",
            [("60%+", (46, 45, 45)), ("30–60%", (36, 35, 36)), ("under 30%", (28, 28, 29))],
        ),
        (
            "Where the answer sits\nin the passage",
            [("first third", (45, 44, 46)), ("middle", (39, 35, 35)), ("last third", (34, 36, 36))],
        ),
        (
            "Passage length,\ncharacters",
            [
                ("under 600", (45, 45, 43)),
                ("600–1,200", (41, 38, 40)),
                ("over 1,200", (30, 30, 36)),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.4), sharey=True)
    titled(
        fig,
        "91M hit rate falls when the answer is harder to locate",
        "Answers containing the gold span, %. Bar = mean of 3 seeds, dots = seeds.",
        0.72,
    )
    for ax, (title, groups) in zip(axes, panels, strict=True):
        for i, (_, seeds) in enumerate(groups):
            mean = sum(seeds) / 3
            ax.bar(i, mean, width=0.56, color=BLUE, zorder=2)
            ax.scatter(
                [i - 0.14, i, i + 0.14], seeds, s=26, color="white", edgecolor=INK, lw=1, zorder=3
            )
            ax.text(i, max(seeds) + 1.6, f"{mean:.0f}", ha="center", fontweight="bold")
        ax.set_xticks(range(3), [g[0] for g in groups], color=INK)
        ax.set_title(title, fontsize=10.5, color=INK2, loc="left")
        ax.set_ylim(0, 55)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Hit rate, %")
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, wspace=0.08)
    save(fig, "history-dec-hit-by-condition.png")


def read_more() -> None:
    """Follow-up coverage at 10M after reading the same text once or about four times."""
    # Source: 10m-read-more-followup-coverage-results (2026-12-11), seeds 0 / 1 / 2.
    # Thresholds from its pre-registration: +5 points = strong lever, +2 or less = not the lever.
    read1x, read4x = [26.0, 26.0, 24.6], [33.2, 27.1, 24.3]
    base = 25.5
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    titled(
        fig,
        "Reading the same text 4× at 10M: inside the undecided band",
        "Follow-up coverage, %, on 102 held-out turns. Thresholds were fixed before the run.",
        0.8,
    )
    ax.axhspan(base + 2, base + 5, color=BAND, zorder=0)
    for level, label in ((base + 5, "+5: strong lever"), (base + 2, "+2 or less: not the lever")):
        ax.axhline(level, color=INK2, lw=1, ls=(0, (5, 4)), zorder=1)
        ax.text(2.75, level + 0.2, label, ha="right", va="bottom", fontsize=9.5, color=INK2)
    ax.text(
        2.75, base + 3.3, "between: inconclusive", ha="right", va="center", fontsize=9.5, color=INK2
    )
    for i, (values, color) in enumerate(((read1x, GRAY), (read4x, BLUE))):
        seed_dots(ax, i, values, color)
        ax.text(i + 0.3, sum(values) / 3, f"mean {sum(values) / 3:.1f}", va="center")
    ax.set_xticks(
        range(2), ["Read once\n(200M tokens)", "Read about 4 times\n(890M tokens)"], color=INK
    )
    ax.set_xlim(-0.6, 2.8)
    ax.set_ylim(20, 36)
    ax.set_ylabel("Follow-up coverage, %")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.text(
        0.02,
        0.02,
        "Dot = one seed, bar = mean. One seed carries the whole gain (+7.2, +1.1, −0.3).",
        fontsize=9.5,
        color=INK2,
    )
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.2)
    save(fig, "history-dec-read-more.png")


def timeline() -> None:
    """The experiments of 10-11 December in the order their results came in."""
    # Source: the results record of each experiment (2026-12-10 and 2026-12-11).
    rows = [
        ("10 Dec", "Multi-turn fine-tune v3 (91M)", "failed gates", RED, "not deployed"),
        (
            "10 Dec",
            "Why is follow-up coverage low? (no training)",
            "answered",
            BLUE,
            "not a search problem",
        ),
        ("10 Dec", "Serving rules, round 1", "failed", RED, "not deployed"),
        ("10 Dec", "Attention limited to one document (10M)", "null", GRAY, "not taken to 91M"),
        ("10 Dec", "Serving rules, round 2", "failed", RED, "stopped"),
        ("10 Dec", "Serving rules, round 3", "passed old labels", GREEN, "fresh-chat test pending"),
        (
            "10 Dec",
            "Fine-tune v3.1: fewer abstain rows (91M)",
            "failed gates",
            RED,
            "false abstain fixed, coverage not",
        ),
        (
            "10 Dec",
            "Size ladder: 10M vs 91M, same fine-tune",
            "clear gap",
            BLUE,
            "+24.9, size and reading mixed",
        ),
        ("11 Dec", "Read the same text 4× (10M)", "inconclusive", AMBER, "+2.7, no decision"),
        ("11 Dec", "Reading test (2,680 questions) and error map", "built", BLUE, "noise measured"),
        ("11 Dec", "Data inventory", "done", BLUE, "about 1.6B unread tokens"),
        ("11 Dec", "New text vs re-reading (10M)", "running", AMBER, "no result yet"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    titled(
        fig,
        "Two days of experiments, in the order the results came in",
        "10–11 December 2026. Outcome as judged by the rule written before each run.",
        0.86,
    )
    ax.plot([0.9, 0.9], [-0.3, len(rows) - 0.7], color=GRID, lw=2, zorder=1)
    for i, (day, name, outcome, color, note) in enumerate(rows):
        y = len(rows) - 1 - i
        if i == 0 or rows[i - 1][0] != day:
            ax.text(0.0, y, day, va="center", fontweight="bold")
        hollow = outcome == "running"
        ax.scatter(
            0.9, y, s=95, color="white" if hollow else color, edgecolor=color, lw=2, zorder=3
        )
        ax.text(1.15, y, name, va="center")
        ax.text(5.75, y, outcome, va="center", fontweight="bold")
        ax.text(7.55, y, note, va="center", color=INK2)
    ax.set_xlim(-0.1, 10.6)
    ax.set_ylim(-0.7, len(rows) - 0.4)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.99, bottom=0.02)
    save(fig, "history-dec-timeline.png")


def main() -> None:
    sft_gates()
    reading_seeds()
    error_kinds()
    hit_by_condition()
    read_more()
    timeline()


if __name__ == "__main__":
    main()
