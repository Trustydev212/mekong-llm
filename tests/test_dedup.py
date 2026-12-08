import numpy as np

from mekong.data.dedup import MinHasher, exact_key, lsh_duplicates, near_duplicate_flags, shingles

BASE = (
    "Chợ nổi Cái Răng họp từ sáng sớm trên sông Cần Thơ. Thuyền ghe chở đầy trái cây, "
    "rau củ và nông sản từ khắp các tỉnh miền Tây. Người bán treo hàng mẫu lên cây sào "
    "để khách nhìn từ xa là biết ghe bán gì. Du khách thường đi xuồng nhỏ len giữa các "
    "ghe lớn, vừa ăn hủ tiếu vừa ngắm cảnh mua bán tấp nập trên mặt nước mênh mông."
)
OTHER = (
    "Phở là món ăn truyền thống của Việt Nam, gồm bánh phở, nước dùng hầm từ xương và "
    "thịt bò hoặc gà. Mỗi vùng có cách nấu riêng, từ phở Nam Định đến phở Hà Nội, và "
    "món ăn này đã trở nên nổi tiếng trên khắp thế giới qua các nhà hàng của người Việt."
)


def jaccard(x: str, y: str) -> float:
    a, b = shingles(x), shingles(y)
    return len(a & b) / len(a | b)


def test_exact_key_ignores_case_and_spacing() -> None:
    assert exact_key("Xin  chào\nbạn") == exact_key("xin chào bạn ")
    assert exact_key("xin chào") != exact_key("xin chao")


def test_shingles_of_short_text() -> None:
    assert shingles("một hai ba") == {"một hai ba"}
    assert len(shingles("a b c d e f")) == 2


def test_signature_agreement_estimates_jaccard() -> None:
    hasher = MinHasher(num_perm=256, seed=1)
    near = BASE.replace("mênh mông", "rộng lớn")
    est = float(np.mean(hasher.signature(BASE) == hasher.signature(near)))
    assert abs(est - jaccard(BASE, near)) < 0.1


def test_near_duplicate_found_and_first_copy_kept() -> None:
    near = BASE.replace("hủ tiếu", "bánh canh")
    flags = near_duplicate_flags([BASE, OTHER, near])
    assert flags == [False, False, True]


def test_different_documents_not_merged() -> None:
    assert near_duplicate_flags([BASE, OTHER]) == [False, False]


def test_clusters_are_transitive() -> None:
    sigs = np.array([[1, 2], [1, 3], [4, 3], [9, 9]], dtype=np.uint32)
    # bands of 1 value: doc1 shares band0 with doc0, doc2 shares band1 with doc1
    assert lsh_duplicates(sigs, bands=2, rows=1) == [False, True, True, False]
