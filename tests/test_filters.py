from mekong.data.filters import (
    FilterConfig,
    dup_line_ratio,
    reject_reason,
    stopword_ratio,
    vn_marked_ratio,
)

GOOD = (
    "Đồng bằng sông Cửu Long là vùng đất được bồi đắp bởi phù sa của sông Mê Kông. "
    "Người dân ở đây sống chủ yếu bằng nghề trồng lúa, nuôi cá và làm vườn cây ăn trái. "
    "Mỗi năm, khi mùa nước nổi về, cánh đồng được tưới mát và đất đai trở nên màu mỡ hơn. "
    "Chợ nổi Cái Răng là một nét văn hoá đặc sắc, nơi thuyền ghe tụ họp từ sáng sớm để "
    "mua bán nông sản cho các tỉnh lân cận và khách du lịch trong nước cũng như quốc tế."
)


def test_good_vietnamese_text_is_kept() -> None:
    assert reject_reason(GOOD) is None


def test_too_short_and_too_long() -> None:
    assert reject_reason("Xin chào.") == "too_short"
    assert reject_reason(GOOD, FilterConfig(max_chars=100)) == "too_long"


def test_replacement_character_is_encoding_error() -> None:
    assert reject_reason(GOOD.replace("à", chr(0xFFFD), 1)) == "encoding_error"


def test_mojibake_is_encoding_error() -> None:
    broken = GOOD.encode("utf-8").decode("cp1252", errors="ignore")
    assert reject_reason(broken) == "encoding_error"


def test_symbol_soup_rejected() -> None:
    soup = GOOD + " ★☆♥♦♣♠ ►►► ▲▼ ✓✓✓ ★★★★★ ♥♥♥♥ " * 20
    assert reject_reason(soup) == "symbols"


def test_repeated_menu_lines_rejected() -> None:
    menu = "\n".join(["Trang chủ", "Giỏ hàng", "Đăng nhập"] * 10) + "\n" + GOOD
    assert dup_line_ratio(menu) > 0.3
    assert reject_reason(menu) == "repeated_lines"


def test_english_text_rejected_as_not_vietnamese() -> None:
    english = (
        "The Mekong Delta is a region in southwestern Vietnam where the Mekong River "
        "approaches and empties into the sea through a network of distributaries. "
    ) * 4
    assert vn_marked_ratio(english) == 0.0
    assert reject_reason(english) == "not_vietnamese"


def test_keyword_list_without_function_words_rejected() -> None:
    seo = " ".join(["điện thoại giá rẻ", "máy tính bảng", "tai nghe chính hãng", "sạc nhanh"] * 15)
    assert stopword_ratio(seo) < 0.03
    assert reject_reason(seo) == "few_function_words"


def test_vietnamese_without_some_marks_still_kept() -> None:
    # Proper names and loanwords lower the marked ratio but real prose stays above 0.08.
    text = GOOD + " Công ty Microsoft và Google mở văn phòng tại Thành phố Hồ Chí Minh năm 2024."
    assert reject_reason(text) is None


def test_legacy_vni_text_rejected() -> None:
    vni = "Töôøng thuaät chuyeán vieáng thaêm cuûa ÑTC taïi Coäng Hoøa vaø nhöõng ngöôøi daân. " * 5
    assert reject_reason(vni) == "legacy_vni_encoding"
