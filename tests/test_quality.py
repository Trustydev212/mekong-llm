import json
from pathlib import Path

import numpy as np
import torch

from mekong.data.download import write_shards
from mekong.data.pack import pack
from mekong.data.quality import BUCKETS, features, fit, spearman
from mekong.data.select_quality import select, split_val
from mekong.tokenizer.bpe import train_bpe

GOOD = (
    "Định lý Pythagore phát biểu rằng bình phương cạnh huyền "
    "bằng tổng bình phương hai cạnh góc vuông."
)
BAD = "Mua ngay giảm giá sốc khuyến mãi click vào đây nhận quà miễn phí hôm nay."


def toy(n: int) -> tuple[list[str], list[float]]:
    texts, scores = [], []
    for i in range(n):
        good = i % 2 == 0
        texts.append((GOOD if good else BAD) + f" {i}")
        scores.append(4.0 if good else 0.5)
    return texts, scores


def test_features_are_deterministic_and_in_range() -> None:
    f = features("Hà Nội mùa thu")
    assert f == features("hà nội MÙA thu")  # lower-cased
    assert len(f) == 4 + 3 and all(0 <= x < BUCKETS for x in f)


def test_scorer_learns_to_rank() -> None:
    texts, scores = toy(80)
    model = fit(texts, scores, epochs=20)
    pred = model.score(texts)
    assert spearman(pred, scores) > 0.8
    assert model.score([GOOD])[0] > model.score([BAD])[0]


def test_select_keeps_best_documents_in_order(tmp_path: Path) -> None:
    texts, scores = toy(40)
    tok = train_bpe(texts, vocab_size=300)
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)
    counts = pack(texts, tok, tmp_path / "train.bin")
    model = fit(texts, scores, epochs=20)
    scorer = tmp_path / "scorer.pt"
    torch.save(model.state_dict(), scorer)
    good_tokens = sum(len(tok.encode(t)) + 1 for t in texts if t.startswith(GOOD))
    target = int(good_tokens * 0.9)  # reachable with high-scoring documents only
    report = select(tmp_path / "train.bin", tok_path, scorer, target, tmp_path / "edu", workers=2)
    kept = np.fromfile(tmp_path / "edu" / "train.bin", dtype=np.uint16).tolist()
    eos = tok.special_ids["<|eos|>"]
    docs, cur = [], []
    for t in kept:
        if t == eos:
            docs.append(tok.decode(cur))
            cur = []
        else:
            cur.append(t)
    assert counts["docs"] == len(texts)
    assert report["kept_tokens"] >= target and len(kept) == report["kept_tokens"]
    assert all(d.startswith(GOOD) for d in docs)  # only the high-scoring kind survives
    assert docs == sorted(docs, key=lambda d: int(d.split()[-1]))  # original order


def test_split_val_by_source(tmp_path: Path) -> None:
    docs = [
        {"id": "wiki:1", "source": "wiki", "text": GOOD},
        {"id": "fw2hq:1", "source": "fw2hq", "text": BAD},
        {"id": "fw2hq:2", "source": "fw2hq", "text": BAD},
    ]
    write_shards(iter(docs), tmp_path / "val", target_chars=10**9)
    tok = train_bpe([GOOD, BAD] * 5, vocab_size=300)
    counts = split_val(tmp_path / "val", tok, tmp_path)
    assert counts["wiki"]["docs"] == 1 and counts["web"]["docs"] == 2
    assert json.dumps(counts)
