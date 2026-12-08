import zipfile

import numpy as np
import pytest

from mekong.data.mix import doc_bounds, mix, sample_docs
from mekong.data.opus_subtitles import clean_cue, cues, iter_documents, pick_files
from mekong.data.pack import DTYPE

FILM = """<?xml version="1.0" encoding="utf-8"?>
<document id="1">
  <s id="1"><time id="T1S" />[Ewan] Hồi năm 2004, tôi đi mô-tô.<time id="T1E" /></s>
  <s id="2"><time id="T2S" value="3" />[tiếng nhạc]<time id="T2E" value="4" /></s>
  <s id="3">- <i>Anh đây.</i></s>
  <s id="4">Phụ đề bởi nhóm dịch ABC - www.example.com</s>
  <s id="5">Chuyện đó là
thật sao?</s>
</document>"""


def test_clean_cue_drops_noise_and_keeps_dialogue() -> None:
    assert clean_cue("[Ewan] Xin chào") == "Xin chào"
    assert clean_cue("(Cười)") == ""
    assert clean_cue("♪ la la ♪") == ""
    assert clean_cue("Dịch bởi Nhóm X") == ""
    assert clean_cue("- <i>Đi thôi!</i>") == "Đi thôi!"


def test_cues_reads_text_between_time_markers() -> None:
    assert cues(FILM.encode()) == [
        "Hồi năm 2004, tôi đi mô-tô.",
        "Anh đây.",
        "Chuyện đó là thật sao?",
    ]


def test_one_subtitle_per_film_keeps_largest(tmp_path) -> None:
    path = tmp_path / "vi.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("raw/vi/2007/111/a.xml", FILM)
        z.writestr("raw/vi/2007/111/b.xml", FILM.replace("Anh đây.", "Anh đây rồi, em ơi."))
        z.writestr("raw/vi/2010/222/c.xml", FILM)
        z.writestr("raw/vi/2010/333/bad.xml", "<document><s>cut off")
    with zipfile.ZipFile(path) as z:
        assert [i.filename for i in pick_files(z.infolist(), True)] == [
            "raw/vi/2007/111/b.xml",
            "raw/vi/2010/222/c.xml",
            "raw/vi/2010/333/bad.xml",
        ]
    docs = list(iter_documents(path, "subs", one_per_folder=True))
    assert [d["id"] for d in docs] == ["subs:raw/vi/2007/111/b.xml", "subs:raw/vi/2010/222/c.xml"]
    assert "Anh đây rồi, em ơi." in str(docs[0]["text"])
    assert len(list(iter_documents(path, "subs", one_per_folder=False))) == 3


def _docs(n: int, length: int, token: int, eos: int = 0) -> np.ndarray:
    return np.array(([token] * (length - 1) + [eos]) * n, dtype=DTYPE)


def test_doc_bounds_and_sample_docs() -> None:
    starts, ends = doc_bounds(np.array([5, 0, 6, 6, 0], dtype=DTYPE), eos=0)
    assert starts.tolist() == [0, 2] and ends.tolist() == [1, 4]
    lengths = np.full(100, 10)
    idx = sample_docs(lengths, 250, np.random.default_rng(0))
    assert len(idx) == 25 and (np.diff(idx) > 0).all()  # just reaches the target, sorted
    assert len(sample_docs(lengths, 10_000, np.random.default_rng(0))) == 100


@pytest.mark.parametrize("n_extra", [500, 20])  # extra plentiful / extra scarce
def test_mix_hits_share_without_repeating_docs(tmp_path, n_extra: int) -> None:
    base, extra = tmp_path / "base.bin", tmp_path / "extra.bin"
    _docs(400, 10, token=1).tofile(base)
    _docs(n_extra, 10, token=2).tofile(extra)
    report = mix(base, extra, eos=0, share=0.1, seed=0, out=tmp_path / "out")
    out = np.fromfile(tmp_path / "out" / "train.bin", dtype=DTYPE)
    assert report["actual_share"] == pytest.approx(0.1, abs=0.01)
    assert (out == 2).sum() / 9 * 10 == report["extra_tokens"]
    assert report["base_tokens"] <= 4000 and report["extra_tokens"] <= n_extra * 10
    again = mix(base, extra, eos=0, share=0.1, seed=0, out=tmp_path / "again")
    assert again == report
    assert (np.fromfile(tmp_path / "again" / "train.bin", dtype=DTYPE) == out).all()


def test_speaker_documents_join_consecutive_utterances() -> None:
    from mekong.data.spoken_val import speaker_documents

    rows = [
        {"region": "Central", "filename": "40_0002.wav", "speakerID": "a", "text": "rứa hả"},
        {"region": "Central", "filename": "40_0001.wav", "speakerID": "a", "text": "mần chi"},
        {"region": "South", "filename": "79_0001.wav", "speakerID": "b", "text": "  "},
        {"region": "South", "filename": "79_0002.wav", "speakerID": "c", "text": "hông có"},
    ]
    assert speaker_documents(rows) == [("Central", "mần chi\nrứa hả"), ("South", "hông có")]
