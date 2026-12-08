"""Tests for normalize_text. Each test matches one rule in the docstring."""

import unicodedata

import pytest

from mekong.data.normalize import normalize_text


def test_nfd_becomes_nfc() -> None:
    nfd = unicodedata.normalize("NFD", "tiếng Việt")
    assert len(nfd) > len("tiếng Việt")  # same look, more code points
    assert normalize_text(nfd) == "tiếng Việt"


def test_windows_and_old_mac_line_breaks() -> None:
    assert normalize_text("dòng 1\r\ndòng 2\rdòng 3") == "dòng 1\ndòng 2\ndòng 3"


@pytest.mark.parametrize("space", ["\t", "\u00a0", "\u2003", "\u202f"])
def test_unusual_spaces_become_normal_space(space: str) -> None:
    assert normalize_text(f"Hà{space}Nội") == "Hà Nội"


@pytest.mark.parametrize("zw", ["\u200b", "\u200c", "\u200d", "\ufeff"])
def test_zero_width_characters_removed(zw: str) -> None:
    assert normalize_text(f"Sài{zw}Gòn") == "SàiGòn"


def test_control_characters_removed_but_newline_kept() -> None:
    assert normalize_text("a\x00b\x07c\nd\x1fe") == "abc\nde"


def test_spaces_collapsed_and_lines_trimmed() -> None:
    assert normalize_text("  xin    chào  \n   bạn  ") == "xin chào\nbạn"


def test_many_blank_lines_become_one_paragraph_break() -> None:
    assert normalize_text("đoạn 1\n\n\n\n\nđoạn 2") == "đoạn 1\n\nđoạn 2"
    assert normalize_text("đoạn 1\n \n \t \nđoạn 2") == "đoạn 1\n\nđoạn 2"


def test_whole_text_stripped() -> None:
    assert normalize_text("\n\n  nội dung  \n\n") == "nội dung"


def test_tone_placement_not_rewritten() -> None:
    assert normalize_text("hoà") == "hoà"
    assert normalize_text("hòa") == "hòa"


def test_empty_and_whitespace_only() -> None:
    assert normalize_text("") == ""
    assert normalize_text(" \n\t\u200b ") == ""


def test_idempotent() -> None:
    messy = unicodedata.normalize("NFD", " Trường\u00a0 Sa\r\n\r\n\r\n\x00Hoàng  Sa\ufeff ")
    once = normalize_text(messy)
    assert normalize_text(once) == once
    assert once == "Trường Sa\n\nHoàng Sa"
