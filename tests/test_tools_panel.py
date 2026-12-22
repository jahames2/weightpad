# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest

from weightpad.tools_panel import parse_indices, to_ranges


def test_parse_indices():
    assert parse_indices("5, 100-102", 200) == [5, 100, 101, 102]
    assert parse_indices("3,3,1-2", 10) == [1, 2, 3]
    assert parse_indices("", 10) == []
    assert parse_indices("1,,2,", 10) == [1, 2]


@pytest.mark.parametrize("text", ["200", "5, 100-200", "199-201"])
def test_parse_indices_out_of_range(text):
    with pytest.raises(ValueError):
        parse_indices(text, 200)


def test_huge_range_is_refused_before_it_is_built():
    with pytest.raises(ValueError, match="outside"):
        parse_indices("5-99999999999999999999", 200)


def test_parse_indices_garbage():
    with pytest.raises(ValueError):
        parse_indices("abc", 10)


def test_to_ranges():
    assert to_ranges([1, 2, 3, 7]) == [(1, 4), (7, 8)]
    assert to_ranges([]) == []
    assert to_ranges([4]) == [(4, 5)]
    assert to_ranges([0, 2, 4]) == [(0, 1), (2, 3), (4, 5)]
