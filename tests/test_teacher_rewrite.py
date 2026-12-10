import json

from mekong.data.teacher_rewrite import MAX_SOURCE_CHARS, STYLES, build_messages, jobs


def test_build_messages_truncates_and_wraps_source():
    msgs = build_messages("lecture", "a" * (MAX_SOURCE_CHARS + 500))
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    content = msgs[0]["content"]
    assert content.startswith(STYLES["lecture"])
    assert content.count("a" * MAX_SOURCE_CHARS) == 1
    assert "a" * (MAX_SOURCE_CHARS + 1) not in content
    assert content.endswith("\n>>>")


def test_jobs_skips_rows_already_written(tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text(
        "".join(json.dumps({"id": i, "text": "x"}) + "\n" for i in ["d1", "d2", "d3"]),
        encoding="utf-8",
    )
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "d1", "style": "qa", "text": "y"}) + "\n", encoding="utf-8")
    pending = [(d["id"], s) for d, s in jobs(src, out, ["qa", "summary"], limit=2)]
    assert pending == [("d1", "summary"), ("d2", "qa"), ("d2", "summary")]
