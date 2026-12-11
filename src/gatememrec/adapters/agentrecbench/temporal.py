"""Rank with an explicit review cutoff, with or without temporal memory."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from gatememrec.ranking.context import ContextBuildError, RecommendationContext
from gatememrec.adapters.agentrecbench.profile import ProfileAgent
from gatememrec.memory.temporal import (
    DAY_MS, LongTermPreference, ReviewSnapshot, TemporalMemory, layer_review_snapshot, select_review_snapshot,
)
from websocietysimulator.tasks import RecommendationTask


@dataclass(frozen=True)
class SnapshotPolicy:
    as_of_ms: int
    short_window_days: int
    categories_by_item: Mapping[str, Sequence[str]]

    def __post_init__(self) -> None:
        if type(self.short_window_days) is not int or self.short_window_days <= 0:
            raise ValueError("short_window_days must be a positive integer")


class SnapshotRecommendationTask(RecommendationTask):
    """Attach replay settings while retaining the official task contract."""

    def __init__(self, task: RecommendationTask, policy: SnapshotPolicy) -> None:
        super().__init__(task.user_id, task.candidate_category, task.candidate_list, task.loc)
        self.policy = policy

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "as_of_ms": self.policy.as_of_ms,
            "short_window_days": self.policy.short_window_days,
        }


class SnapshotProfileAgent(ProfileAgent):
    """Use the same eligible, categorized reviews as A2, without the memory summary."""

    baseline_id = "A1-as-of"
    policy: SnapshotPolicy | None = None

    def insert_task(self, task: RecommendationTask) -> None:
        super().insert_task(task)
        self.policy = task.policy if isinstance(task, SnapshotRecommendationTask) else None

    def _select_context(self, context: RecommendationContext) -> RecommendationContext:
        policy = self.policy
        if policy is None:
            raise ContextBuildError("an explicit review snapshot is required")
        context = super()._select_context(context)
        snapshot = self._review_snapshot(context, policy)
        reviews = [
            {**review, "category_path": list(policy.categories_by_item.get(review["item_id"], ()))}
            for review in snapshot.reviews
        ]
        return replace(
            context, historical_reviews=reviews,
            temporal_memory=self._memory_payload(snapshot, policy),
        )

    def _review_snapshot(self, context: RecommendationContext, policy: SnapshotPolicy) -> ReviewSnapshot:
        return select_review_snapshot(context.historical_reviews, as_of_ms=policy.as_of_ms)

    def _memory_payload(self, snapshot: ReviewSnapshot, policy: SnapshotPolicy) -> dict[str, Any]:
        return {
            "as_of_ms": snapshot.as_of_ms,
            "short_start_ms": snapshot.as_of_ms - policy.short_window_days * DAY_MS,
        }


class TemporalMemoryAgent(SnapshotProfileAgent):
    """A2 exposes derived preferences while retaining the source reviews in the prompt."""

    baseline_id = "A2"

    def _long_term_preferences(
        self, memory: TemporalMemory, policy: SnapshotPolicy,
    ) -> tuple[LongTermPreference, ...]:
        return memory.long_term

    def _memory_payload(self, snapshot: ReviewSnapshot, policy: SnapshotPolicy) -> dict[str, Any]:
        memory = layer_review_snapshot(
            snapshot, policy.categories_by_item, short_window_days=policy.short_window_days,
        )
        return {
            "as_of_ms": memory.as_of_ms,
            "short_start_ms": memory.short_start_ms,
            "short_term": [
                {"source_review_id": review.review_id, "polarity": review.polarity}
                for review in memory.short_term
            ],
            "long_term": [
                {
                    "category_path": preference.category_path,
                    "polarity": preference.polarity,
                    "distinct_item_count": preference.distinct_item_count,
                    "source_review_ids": [review.review_id for review in preference.evidence],
                }
                for preference in self._long_term_preferences(memory, policy)
            ],
        }
