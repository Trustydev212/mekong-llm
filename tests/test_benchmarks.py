from mekong.eval.benchmarks import belebele, hellaswag, include, xcopa


def test_belebele_answer_is_zero_based() -> None:
    row = {"flores_passage": "Đoạn văn.", "question": "Hỏi?", "correct_answer_num": "2"}
    row |= {f"mc_answer{i}": f"đáp án {i}" for i in range(1, 5)}
    it = belebele(row)
    assert it["answer"] == 1 and it["options"][1] == " đáp án 2"
    assert it["ctx"].endswith("Trả lời:")


def test_hellaswag_strips_wikihow_markup() -> None:
    row = {
        "activity_label": "Nấu ăn",
        "ctx_a": "[header] Cách nấu phở [title] Chuẩn bị xương.",
        "ctx_b": "",
        "endings": ["[title] Ninh xương. [step] Hớt bọt."] * 4,
        "label": "3",
    }
    it = hellaswag(row)
    assert "[" not in it["ctx"] and "[" not in it["options"][0]
    assert it["answer"] == 3 and it["ctx"].startswith("Nấu ăn:")


def test_include_and_xcopa() -> None:
    inc = include(
        {
            "question": "Thủ đô?",
            "option_a": "Huế",
            "option_b": "Hà Nội",
            "option_c": "Vinh",
            "option_d": "Đà Lạt",
            "answer": 1,
        }
    )
    assert inc["options"][inc["answer"]] == " Hà Nội"
    x = xcopa(
        {
            "premise": "Cốc bị vỡ.",
            "choice1": "Nó rơi.",
            "choice2": "Nó đầy.",
            "question": "cause",
            "label": 0,
        }
    )
    assert x["ctx"] == "Cốc bị vỡ bởi vì" and x["options"][0] == " nó rơi."
