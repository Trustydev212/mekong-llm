import json

import pytest

from mekong.eval.compare import arm_of, load_rows, summarise


def test_arm_of_strips_seed_suffix_only() -> None:
    assert arm_of("base-s2") == "base" and arm_of("t-best-s0") == "t-best"
    assert arm_of("s1-100m-seed0") == "s1-100m-seed0"


def test_summarise_means_spread_and_delta(tmp_path) -> None:
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    rows = [("base-s0", 1.00), ("base-s1", 1.02), ("muon-s0", 0.97), ("muon-s1", 0.99)]
    a.write_text("\n".join(json.dumps({"run": r, "val": v}) for r, v in rows), encoding="utf-8")
    b.write_text(json.dumps({"run": "muon-s0", "val-ted": 1.5}), encoding="utf-8")
    out = {r["arm"]: r for r in summarise(load_rows([a, b]), "base")}
    assert out["base"]["val"] == pytest.approx(1.01) and out["base"]["val:delta"] == 0
    assert out["muon"]["val:delta"] == pytest.approx(-0.03)
    assert out["muon"]["val:spread"] == pytest.approx(0.02)
    assert out["muon"]["val-ted"] == 1.5 and "val-ted:delta" not in out["muon"]
    with pytest.raises(ValueError):
        summarise(load_rows([a]), "nope")
