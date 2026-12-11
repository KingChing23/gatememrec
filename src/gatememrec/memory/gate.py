"""Replay evidence and decide which changes reach long-term memory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from gatememrec.memory.temporal import DAY_MS, LongTermPreference, PreferenceEvidence


Direction = Literal["positive", "negative"]
WriteAction = Literal["COMMIT", "SHORT_ONLY", "QUARANTINE", "DISCARD"]
NEW_PREFERENCE_WEIGHT = 2.0
REVERSAL_WEIGHT = 3.0


@dataclass(frozen=True)
class WriteDecision:
    source_review_id: str | None
    category_path: tuple[str, ...]
    timestamp_ms: int
    action: WriteAction
    reason: str
    before: Direction | None
    after: Direction | None
    supporting_review_ids: tuple[str, ...] = ()
    support_weight: float = 0.0
    required_weight: float | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class GateCommit:
    trigger_review_id: str
    preference: LongTermPreference


@dataclass(frozen=True)
class GateReplay:
    long_term: tuple[LongTermPreference, ...]
    decisions: tuple[WriteDecision, ...]
    commits: tuple[GateCommit, ...]


def replay_write_gate(
    initial: Sequence[LongTermPreference],
    incoming: Sequence[PreferenceEvidence],
    *,
    window_days: int = 30,
) -> GateReplay:
    """Replay the recent window against an existing profile for a single user."""
    if type(window_days) is not int or window_days <= 0:
        raise ValueError("window_days must be a positive integer")
    profile = {preference.category_path: preference for preference in initial}
    pending: dict[tuple[str, ...], dict[str, PreferenceEvidence]] = {}
    seen = {record.review_id for preference in initial for record in preference.evidence}
    decisions: list[WriteDecision] = []
    commits: list[GateCommit] = []
    window_ms = window_days * DAY_MS

    for record in sorted(incoming, key=lambda event: (event.timestamp_ms, event.review_id or "")):
        category = record.category_path
        current = profile.get(category)
        before = current.polarity if current else None
        direction = record.polarity
        review_id = record.review_id
        common = (review_id, category, record.timestamp_ms)
        if not review_id or review_id in seen:
            decisions.append(WriteDecision(*common, "DISCARD", "missing_or_replayed_review_id", before, before))
            continue
        seen.add(review_id)
        if not record.item_id or not category or direction not in ("positive", "negative"):
            decisions.append(WriteDecision(*common, "DISCARD", "missing_direction_or_category", before, before))
            continue
        if direction == before:
            pending.pop(category, None)
            decisions.append(WriteDecision(*common, "SHORT_ONLY", "confirms_current_direction", before, before))
            continue

        # Each product contributes at most one vote. Only recent votes in the
        # same direction as the incoming review can support this update.
        oldest_ms = record.timestamp_ms - window_ms
        votes = {
            item_id: event
            for item_id, event in pending.get(category, {}).items()
            if event.polarity == direction and event.timestamp_ms >= oldest_ms
        }
        votes[record.item_id] = record
        pending[category] = votes
        support_weight = sum(1.0 if event.verified_purchase is True else 0.5 for event in votes.values())
        required_weight = REVERSAL_WEIGHT if current else NEW_PREFERENCE_WEIGHT
        confidence = min(1.0, support_weight / required_weight)
        if confidence >= 1.0:
            preference = LongTermPreference(category, direction, len(votes), tuple(votes.values()))
            profile[category] = preference
            commits.append(GateCommit(review_id, preference))
            del pending[category]
            action, reason, after = "COMMIT", "support_threshold_reached", direction
        elif current:
            action, reason, after = "QUARANTINE", "conflict_needs_more_support", before
        else:
            action, reason, after = "SHORT_ONLY", "new_preference_needs_more_support", before
        decisions.append(WriteDecision(
            *common, action, reason, before, after,
            supporting_review_ids=tuple(event.review_id for event in votes.values()),
            support_weight=support_weight, required_weight=required_weight, confidence=confidence,
        ))

    return GateReplay(tuple(profile[key] for key in sorted(profile)), tuple(decisions), tuple(commits))
