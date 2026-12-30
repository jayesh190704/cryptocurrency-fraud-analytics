"""Shared pagination and sorting parameter validation."""

from __future__ import annotations


DEFAULT_PAGE = 1
DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 100


def parse_positive_int(value, *, default: int, maximum: int | None = None) -> int:
    if value in (None, ""):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("Page parameters must be integers.")
    if number < 1:
        raise ValueError("Page parameters must be positive integers.")
    if maximum is not None:
        if number > maximum:
            raise ValueError(f"page_size cannot exceed {maximum}.")
    return number


def parse_pagination(value_page, value_page_size) -> tuple[int, int]:
    page = parse_positive_int(value_page, default=DEFAULT_PAGE)
    page_size = parse_positive_int(
        value_page_size,
        default=DEFAULT_PAGE_SIZE,
        maximum=MAX_PAGE_SIZE,
    )
    return page, page_size


def pagination_meta(*, page: int, page_size: int, total: int) -> dict:
    total_pages = max(1, (total + page_size - 1) // page_size)
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "has_previous": page > 1,
        "has_next": page < total_pages,
    }
