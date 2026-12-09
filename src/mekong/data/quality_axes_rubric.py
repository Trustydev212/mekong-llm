"""Judge v2 rubric: several quality axes and descriptive labels in ONE prompt per document.

Design (see the judge-v2 plan):
- Descriptive labels (topic, format, required expertise) are for balancing the mix, never for
  dropping documents. Quality axes are written to be topic-neutral: a match report or a recipe
  can get the top score.
- Every level has a written anchor, and level 3 is defined as "typical web text", so scores
  spread around the middle instead of piling up at the top (the stage-1 axes saturated).
- The fixed instructions come first and the document last, so an inference server can reuse the
  cached instruction prefix and only read the document for each call.
- The answer is a fixed list of "KEY: value" lines. The score of a numeric key is the expected
  value over the judge's probabilities for the digits 1-5 at that position, not the sampled digit.
"""

from __future__ import annotations

TOPICS = (
    "Khoa học tự nhiên",
    "Công nghệ, máy tính",
    "Y tế, sức khỏe",
    "Giáo dục, học tập",
    "Kinh tế, tài chính, kinh doanh",
    "Chính trị, nhà nước",
    "Pháp luật, hành chính",
    "Xã hội, đời sống cộng đồng",
    "Lịch sử",
    "Địa lý, du lịch",
    "Văn hóa, tôn giáo, phong tục",
    "Văn học, nghệ thuật",
    "Giải trí, người nổi tiếng",
    "Thể thao",
    "Ẩm thực, nấu ăn",
    "Gia đình, nuôi dạy con, quan hệ",
    "Nhà cửa, xây dựng, bất động sản",
    "Xe cộ, giao thông",
    "Nông nghiệp, môi trường",
    "Mua sắm, quảng cáo sản phẩm",
    "Khác",
)
FORMATS = (
    "Tin tức, tường thuật",
    "Hướng dẫn, cách làm",
    "Bài giải thích, kiến thức",
    "Bách khoa, tra cứu",
    "Ý kiến, bình luận, phân tích",
    "Hỏi đáp, diễn đàn",
    "Truyện, văn chương",
    "Văn bản pháp luật, hành chính",
    "Quảng cáo, giới thiệu sản phẩm",
    "Danh sách, liệt kê, mục lục",
    "Hội thoại, phỏng vấn, lời nói",
    "Khác",
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

INSTRUCTIONS = (
    "Bạn là người chấm chất lượng dữ liệu tiếng Việt để huấn luyện mô hình ngôn ngữ. "
    "Đọc văn bản ở cuối và chấm từng mục độc lập với nhau.\n\n"
    "Bốn trục chất lượng (1-5). Mức 3 là văn bản web bình thường; "
    "chỉ cho 5 khi thật sự xuất sắc. Chủ đề KHÔNG ảnh hưởng điểm: tin thể thao, "
    "công thức nấu ăn hay chuyện đời thường đều có thể đạt 5.\n\n"
    "LANG - tiếng Việt:\n"
    "1 = không đọc được: thiếu dấu, lỗi mã hóa, phần lớn không phải tiếng Việt.\n"
    "2 = nhiều lỗi chính tả hoặc câu què, hoặc rõ là máy dịch từng chữ.\n"
    "3 = đọc được, vài lỗi nhỏ, câu chữ bình thường.\n"
    "4 = đúng chính tả và ngữ pháp, diễn đạt tự nhiên.\n"
    "5 = viết hay, chuẩn mực, câu văn đa dạng như người viết chuyên nghiệp.\n\n"
    "CLEAN - độ sạch:\n"
    "1 = chủ yếu là rác: menu, nút bấm, quảng cáo, chuỗi từ khóa, lặp lại.\n"
    "2 = nội dung bị rác chen nhiều hoặc bị cắt cụt.\n"
    "3 = có ít rác (đầu/cuối trang, chia sẻ, liên hệ) nhưng phần chính liền mạch.\n"
    "4 = gần như sạch hoàn toàn.\n"
    "5 = sạch hoàn toàn, trọn vẹn một bài.\n\n"
    "INFO - mật độ thông tin (sự kiện, số liệu, tên, giải thích, bước làm cụ thể):\n"
    "1 = không có thông tin.\n"
    "2 = ít thông tin, phần lớn là câu đệm, sáo rỗng, câu chữ SEO.\n"
    "3 = có thông tin cụ thể nhưng còn loãng.\n"
    "4 = câu nào cũng mang thông tin, có ngữ cảnh.\n"
    "5 = dày đặc và sâu, người trong nghề thấy có giá trị.\n\n"
    "LOGIC - mạch lạc và lập luận:\n"
    "1 = các câu rời rạc, không liên quan nhau.\n"
    "2 = nhảy ý, mâu thuẫn hoặc lan man.\n"
    "3 = theo được một chủ đề nhưng chỉ là liệt kê, ít liên kết.\n"
    "4 = ý nối ý rõ ràng, có nguyên nhân-kết quả hoặc diễn biến.\n"
    "5 = lập luận chặt chẽ hoặc kể chuyện có cấu trúc, mỗi câu dựa trên câu trước.\n\n"
    "Ba nhãn mô tả (không phải điểm chất lượng):\n"
    "EXPERT - cần hiểu biết đến đâu để đọc: 1 = ai cũng hiểu, 3 = cần học phổ thông, "
    "5 = cần chuyên môn sâu.\n"
    "FORMAT - một chữ cái: "
    + "; ".join(f"{LETTERS[i]} = {f}" for i, f in enumerate(FORMATS))
    + ".\nTOPIC - một chữ cái: "
    + "; ".join(f"{LETTERS[i]} = {t}" for i, t in enumerate(TOPICS))
    + ".\n\n"
    # one short line: answer tokens are the slow part on a home GPU (about 4 tokens/s per slot)
    "Trả lời bằng ĐÚNG MỘT DÒNG gồm 7 giá trị cách nhau bởi một dấu cách, theo thứ tự "
    "LANG CLEAN INFO LOGIC EXPERT FORMAT TOPIC, không giải thích. Ví dụ: 3 4 2 3 1 C H\n\n"
    "Văn bản:\n"
)
NUMERIC = ("LANG", "CLEAN", "INFO", "LOGIC", "EXPERT")
KEYS = (*NUMERIC, "FORMAT", "TOPIC")
CHOICES: dict[str, tuple[str, ...]] = {
    **{k: tuple("12345") for k in NUMERIC},
    "FORMAT": tuple(LETTERS[: len(FORMATS)]),
    "TOPIC": tuple(LETTERS[: len(TOPICS)]),
}
MAX_CHARS = 2000  # same cut as stage 1, so documents cost about the same to read


def build_prompt(text: str) -> str:
    """The fixed instructions, then the document (cut to MAX_CHARS at a word boundary)."""
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit(" ", 1)[0] + " ..."
    return INSTRUCTIONS + "<<<\n" + text.strip() + "\n>>>"


def score_from_probs(key: str, probs: dict[str, float]) -> float | str | None:
    """Expected value (numeric keys) or most likely letter, from token probabilities at one spot.

    Only tokens that are valid choices for ``key`` count; they are renormalised. None if the
    judge put no probability on any valid choice.
    """
    valid = {c: p for c, p in probs.items() if c in CHOICES[key]}
    total = sum(valid.values())
    if total <= 0:
        return None
    if key in NUMERIC:
        return round(sum(int(c) * p for c, p in valid.items()) / total, 4)
    return max(valid, key=lambda c: valid[c])
