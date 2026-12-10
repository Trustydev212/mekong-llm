from mekong.eval.error_metrics import coverage, has_loop, names, numbers, row_errors


def test_numbers_normalise_separators():
    assert numbers("năm 1.312 và 14,5") == {"1312", "145"}


def test_names_skip_sentence_start_and_lowercase_accents():
    assert names("Đoạn văn giới thiệu về nuôi dạy con.") == set()
    assert "Hán Cảnh Đế" in names("Ông là con của Hán Cảnh Đế.")


def test_loop_needs_three_repeats():
    assert has_loop("đồi St. George, " * 4)
    assert not has_loop("một hai ba bốn năm sáu bảy")


def test_row_errors_flags_invented_number_and_name():
    row = {
        "passage": "Lưu Việt mất năm 136 TCN.",
        "reference": "Lưu Việt mất năm 136 TCN.",
        "answer": "Ông được phong năm 208 TCN bởi Tần Thủy Hoàng.",
    }
    e = row_errors(row)
    assert e["num_halluc"] and e["name_halluc"]
    assert 0 < coverage(row["answer"], row["reference"]) < 1
