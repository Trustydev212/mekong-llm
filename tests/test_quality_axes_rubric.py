from mekong.data.quality_axes_rubric import (
    CHOICES,
    INSTRUCTIONS,
    KEYS,
    MAX_CHARS,
    build_prompt,
    score_from_probs,
)


def test_prompt_puts_fixed_instructions_first_and_cuts_long_text():
    p = build_prompt("xin chào " * 1000)
    assert p.startswith(INSTRUCTIONS)  # shared prefix, cacheable by the server
    assert len(p) - len(INSTRUCTIONS) < MAX_CHARS + 20
    for key in KEYS:
        assert key in INSTRUCTIONS


def test_expected_value_ignores_invalid_tokens():
    assert score_from_probs("LANG", {"4": 0.5, "5": 0.5, "x": 0.9}) == 4.5
    assert score_from_probs("LANG", {"0": 1.0}) is None  # 0 is not on the 1-5 scale


def test_letter_labels_take_the_most_likely_valid_choice():
    assert score_from_probs("FORMAT", {"B": 0.2, "C": 0.7, "Z": 0.9}) == "C"
    assert "Z" not in CHOICES["FORMAT"]
