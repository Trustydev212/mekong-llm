import json
from pathlib import Path

import pytest

from mekong.data import pipeline
from mekong.data.download import read_shards, write_shards

GOOD = (
    "Đồng bằng sông Cửu Long là vùng đất được bồi đắp bởi phù sa của sông Mê Kông. "
    "Người dân ở đây sống chủ yếu bằng nghề trồng lúa, nuôi cá và làm vườn cây ăn trái. "
    "Mỗi năm, khi mùa nước nổi về, cánh đồng được tưới mát và đất đai trở nên màu mỡ hơn. "
    "Chợ nổi Cái Răng là một nét văn hoá đặc sắc, nơi thuyền ghe tụ họp từ sáng sớm để "
    "mua bán nông sản cho các tỉnh lân cận và khách du lịch trong nước cũng như quốc tế. "
    "Ẩm thực miền Tây nổi tiếng với cá lóc nướng trui, lẩu mắm và bánh xèo giòn rụm."
)
OTHER = (
    "Hà Nội là thủ đô của Việt Nam, có lịch sử hơn một nghìn năm từ thời Thăng Long. "
    "Phố cổ với ba mươi sáu phố phường là nơi lưu giữ nhiều nghề thủ công truyền thống. "
    "Hồ Hoàn Kiếm nằm ở trung tâm thành phố, gắn với truyền thuyết vua Lê trả gươm thần. "
    "Mùa thu Hà Nội được nhiều nhà thơ ca ngợi với hương hoa sữa và gió heo may se lạnh. "
    "Người Hà Nội nổi tiếng thanh lịch, và các món như phở, bún chả, chả cá Lã Vọng đã "
    "trở thành đặc sản mà du khách nhất định phải thử khi ghé thăm thành phố này."
)


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    docs = [
        {"id": "wiki:1", "text": GOOD + " " + GOOD},
        {"id": "wiki:2", "text": "Bài quá ngắn."},
    ]
    web = [
        {
            "id": "fw2hq:1",
            "text": (GOOD + " " + GOOD).upper().lower(),
        },  # exact copy (case-insensitive)
        {"id": "fw2hq:2", "text": OTHER},
        {"id": "fw2hq:3", "text": OTHER.replace("se lạnh", "lành lạnh")},  # near duplicate
        {"id": "fw2hq:4", "text": "The quick brown fox jumps over the lazy dog. " * 10},
    ]
    write_shards(iter(docs), tmp_path / "raw" / "wiki", target_chars=10**9)
    write_shards(iter(web), tmp_path / "raw" / "fw2hq", target_chars=10**9)
    monkeypatch.setattr(pipeline, "VAL_PER_MILLE", 0)  # everything to train
    return tmp_path


def test_pipeline_end_to_end(raw: Path) -> None:
    report = pipeline.run(["wiki", "fw2hq"], raw / "raw", raw / "clean", seed=0)
    kept = [d["id"] for d in read_shards(raw / "clean" / "train")]
    assert kept == ["wiki:1", "fw2hq:2"]
    docs = report["docs"]
    assert docs["wiki"]["too_short"] == 1
    assert docs["fw2hq"]["exact_duplicate"] == 1
    assert docs["fw2hq"]["near_duplicate"] == 1
    assert docs["fw2hq"]["not_vietnamese"] == 1
    assert (
        json.loads((raw / "clean" / "report.json").read_text(encoding="utf-8"))["train"]["docs"]
        == 2
    )


def test_split_is_deterministic() -> None:
    assert pipeline.is_val("fw2hq:abc") == pipeline.is_val("fw2hq:abc")
    share = sum(pipeline.is_val(f"doc:{i}") for i in range(20_000)) / 20_000
    assert 0.003 < share < 0.007


def test_parallel_workers_give_identical_output(raw: Path) -> None:
    serial = pipeline.run(["wiki", "fw2hq"], raw / "raw", raw / "serial", seed=0, workers=1)
    parallel = pipeline.run(["wiki", "fw2hq"], raw / "raw", raw / "parallel", seed=0, workers=2)
    assert serial == parallel
    assert list(read_shards(raw / "serial" / "train")) == list(
        read_shards(raw / "parallel" / "train")
    )
