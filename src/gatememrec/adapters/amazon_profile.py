"""Normalize the Amazon fields used by the ranking and memory agents."""

from __future__ import annotations

import math
from typing import Any


AMAZON_ITEM_FIELDS = (
    "title", "categories", "main_category", "description", "price",
    "average_rating", "rating_number",
)


def _text(value: object) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _text_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [text for entry in value if (text := _text(entry)) is not None]


def _nonnegative_number(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if value >= 0 else None


def _stars(value: object) -> int | float | None:
    value = _nonnegative_number(value)
    return value if value is not None and 1 <= value <= 5 else None


def normalize_amazon_item(item: dict[str, Any]) -> dict[str, Any]:
    """Project a candidate record to a consistent profile with explicit missing values."""
    categories = _text_list(item.get("categories"))
    main_category = _text(item.get("main_category"))
    if not categories and main_category is not None:
        categories = [main_category]
    rating_count = item.get("rating_number")
    return {
        "item_id": item["item_id"],
        "metadata_missing": item.get("metadata_missing") is True,
        "title": _text(item.get("title")),
        "categories": categories,
        "description": _text_list(item.get("description")),
        "price": _nonnegative_number(item.get("price")),
        "average_rating": _stars(item.get("average_rating")),
        "rating_count": rating_count if type(rating_count) is int and rating_count >= 0 else None,
    }


def normalize_amazon_review(review: dict[str, Any]) -> dict[str, Any]:
    """Keep visible review evidence and its identity, in the dataset's time unit."""
    timestamp = review.get("timestamp")
    verified = review.get("verified_purchase")
    return {
        "review_id": review.get("review_id"),
        "item_id": review.get("item_id"),
        "title": _text(review.get("title")),
        "text": _text(review.get("text")),
        "rating": _stars(review.get("stars")),
        "timestamp_ms": timestamp if type(timestamp) is int and timestamp > 0 else None,
        "verified_purchase": verified if isinstance(verified, bool) else None,
    }
