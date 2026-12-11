"""Build task-local preference evidence from an explicitly dated snapshot."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal


DAY_MS = 86_400_000
Polarity = Literal["positive", "negative", "neutral", "unknown"]


@dataclass(frozen=True)
class PreferenceEvidence:
    review_id: str | None
    item_id: str | None
    timestamp_ms: int
    category_path: tuple[str, ...]
    rating: int | float | None
    title: str | None
    text: str | None
    verified_purchase: bool | None

    @property
    def polarity(self) -> Polarity:
        if self.rating is None:
            return "unknown"
        if self.rating >= 4:
            return "positive"
        if self.rating <= 2:
            return "negative"
        return "neutral"


@dataclass(frozen=True)
class LongTermPreference:
    category_path: tuple[str, ...]
    polarity: Literal["positive", "negative"]
    distinct_item_count: int
    evidence: tuple[PreferenceEvidence, ...]


@dataclass(frozen=True)
class ReviewSnapshot:
    as_of_ms: int
    reviews: tuple[Mapping[str, Any], ...]
    missing_timestamp_count: int
    at_or_after_cutoff_count: int


@dataclass(frozen=True)
class TemporalMemory:
    as_of_ms: int
    short_start_ms: int
    short_term: tuple[PreferenceEvidence, ...]
    long_term: tuple[LongTermPreference, ...]
    older_review_count: int
    missing_timestamp_count: int
    at_or_after_cutoff_count: int


def select_review_snapshot(
    reviews: Sequence[Mapping[str, Any]],
    *,
    as_of_ms: int,
) -> ReviewSnapshot:
    """Keep reviews whose timestamps can be established as strictly before the request."""
    if type(as_of_ms) is not int or as_of_ms <= 0:
        raise ValueError("as_of_ms must be a positive integer supplied by the caller")
    eligible = []
    missing_timestamp_count = at_or_after_cutoff_count = 0
    for review in reviews:
        timestamp_ms = review.get("timestamp_ms")
        if type(timestamp_ms) is not int or timestamp_ms <= 0:
            missing_timestamp_count += 1
        elif timestamp_ms >= as_of_ms:
            at_or_after_cutoff_count += 1
        else:
            eligible.append(review)
    return ReviewSnapshot(as_of_ms, tuple(eligible), missing_timestamp_count, at_or_after_cutoff_count)


def layer_review_snapshot(
    snapshot: ReviewSnapshot,
    categories_by_item: Mapping[str, Sequence[str]],
    *,
    short_window_days: int = 30,
) -> TemporalMemory:
    """Build recent evidence and long-term preferences from a filtered snapshot."""
    if type(short_window_days) is not int or short_window_days <= 0:
        raise ValueError("short_window_days must be a positive integer")

    short_start_ms = snapshot.as_of_ms - short_window_days * DAY_MS
    short_term: list[PreferenceEvidence] = []
    older_by_category: dict[tuple[str, ...], list[PreferenceEvidence]] = defaultdict(list)
    older_review_count = 0

    for review in snapshot.reviews:
        timestamp_ms = review["timestamp_ms"]
        item_id = review.get("item_id")
        category_path = tuple(categories_by_item.get(item_id, ())) if item_id else ()
        evidence = PreferenceEvidence(
            review_id=review.get("review_id"),
            item_id=item_id,
            timestamp_ms=timestamp_ms,
            category_path=category_path,
            rating=review.get("rating"),
            title=review.get("title"),
            text=review.get("text"),
            verified_purchase=review.get("verified_purchase"),
        )
        if timestamp_ms >= short_start_ms:
            short_term.append(evidence)
        else:
            older_review_count += 1
            if item_id and evidence.review_id and category_path:
                older_by_category[category_path].append(evidence)

    long_term = []
    for category_path, records in sorted(older_by_category.items()):
        directional = [record for record in records if record.polarity in {"positive", "negative"}]
        if not directional:
            continue
        polarity = directional[0].polarity
        distinct_items = {record.item_id for record in directional}
        if len(distinct_items) < 2 or any(record.polarity != polarity for record in directional):
            continue
        long_term.append(LongTermPreference(category_path, polarity, len(distinct_items), tuple(directional)))

    return TemporalMemory(
        as_of_ms=snapshot.as_of_ms,
        short_start_ms=short_start_ms,
        short_term=tuple(sorted(short_term, key=lambda record: record.timestamp_ms, reverse=True)),
        long_term=tuple(long_term),
        older_review_count=older_review_count,
        missing_timestamp_count=snapshot.missing_timestamp_count,
        at_or_after_cutoff_count=snapshot.at_or_after_cutoff_count,
    )


def build_temporal_memory(
    reviews: Sequence[Mapping[str, Any]],
    categories_by_item: Mapping[str, Sequence[str]],
    *,
    as_of_ms: int,
    short_window_days: int = 30,
) -> TemporalMemory:
    snapshot = select_review_snapshot(reviews, as_of_ms=as_of_ms)
    return layer_review_snapshot(snapshot, categories_by_item, short_window_days=short_window_days)
