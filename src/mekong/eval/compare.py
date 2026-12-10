"""Summarise ``mekong.eval.bpb`` output: mean and seed spread per arm, and the change vs a baseline.

Runs named ``<arm>-s<seed>`` are grouped by arm. Δ is ``mean(arm) - mean(base)``, so a
negative Δ is better. ``spread`` is the largest minus the smallest seed, the same yardstick
as the noise floor used in the pre-registered decision rules.

Usage:
    python -m mekong.eval.compare runs/s1/bpb_split.jsonl runs/s1/bpb.jsonl --base base
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


def arm_of(run: str) -> str:
    return re.sub(r"-s\d+$", "", run)


def load_rows(paths: list[Path]) -> dict[str, dict[str, float]]:
    """run -> {val name -> bpb}; later files add val sets to runs already seen."""
    rows: dict[str, dict[str, float]] = defaultdict(dict)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                run = str(rec.pop("run"))
                rows[run].update({k: float(v) for k, v in rec.items()})
    return dict(rows)


def summarise(rows: dict[str, dict[str, float]], base: str) -> list[dict[str, object]]:
    by_arm: dict[str, list[dict[str, float]]] = defaultdict(list)
    for run, vals in rows.items():
        by_arm[arm_of(run)].append(vals)
    if base not in by_arm:
        raise ValueError(f"baseline arm {base!r} not found")
    sets = sorted({k for runs in by_arm.values() for r in runs for k in r})
    base_mean = {
        k: mean(r[k] for r in by_arm[base] if k in r)
        for k in sets
        if any(k in r for r in by_arm[base])
    }
    out = []
    for arm, runs in sorted(by_arm.items()):
        row: dict[str, object] = {"arm": arm, "seeds": len(runs)}
        for k in sets:
            xs = [r[k] for r in runs if k in r]
            if not xs:
                continue
            row[k] = round(mean(xs), 4)
            row[f"{k}:spread"] = round(max(xs) - min(xs), 4)
            if k in base_mean:
                row[f"{k}:delta"] = round(mean(xs) - base_mean[k], 4)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--base", default="base")
    args = ap.parse_args()
    for row in summarise(load_rows(args.files), args.base):
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
