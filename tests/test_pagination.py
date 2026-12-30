"""Shared pagination and sorting parameter tests."""

from __future__ import annotations

import pytest

from app.utils.pagination import pagination_meta, parse_pagination, parse_positive_int


def test_parse_pagination_uses_defaults():
    assert parse_pagination(None, None) == (1, 25)


def test_parse_pagination_enforces_maximum():
    with pytest.raises(ValueError, match="cannot exceed 100"):
        parse_pagination("3", "999")


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_parse_positive_int_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        parse_positive_int(value, default=1)


def test_pagination_meta_calculates_navigation():
    meta = pagination_meta(page=2, page_size=25, total=51)
    assert meta == {
        "page": 2,
        "page_size": 25,
        "total": 51,
        "total_pages": 3,
        "has_previous": True,
        "has_next": True,
    }
