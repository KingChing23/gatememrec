"""A4 applies explicit evidence withdrawals before ranking from the active memory branch."""

from dataclasses import asdict
from typing import Any

from gatememrec.ranking.context import ContextBuildError, RecommendationContext
from gatememrec.adapters.agentrecbench.temporal import SnapshotPolicy, SnapshotRecommendationTask
from gatememrec.memory.temporal import LongTermPreference, ReviewSnapshot, TemporalMemory
from gatememrec.adapters.agentrecbench.gated import GatedMemoryAgent
from gatememrec.memory.versions import EvidenceWithdrawal, MemoryVersionStore
from websocietysimulator.tasks import RecommendationTask


class VersionedRecommendationTask(SnapshotRecommendationTask):
    def __init__(
        self,
        task: RecommendationTask,
        policy: SnapshotPolicy,
        withdrawals: tuple[EvidenceWithdrawal, ...] = (),
    ) -> None:
        super().__init__(task, policy)
        self.withdrawals = tuple(sorted(withdrawals, key=lambda event: (event.observed_at_ms, event.review_id)))

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "withdrawals": [asdict(event) for event in self.withdrawals]}


class VersionedMemoryAgent(GatedMemoryAgent):
    baseline_id = "A4"
    last_version_store: MemoryVersionStore | None = None
    withdrawals: tuple[EvidenceWithdrawal, ...] = ()

    def insert_task(self, task: RecommendationTask) -> None:
        self.last_version_store = None
        self.withdrawals = task.withdrawals if isinstance(task, VersionedRecommendationTask) else ()
        super().insert_task(task)

    def _review_snapshot(self, context: RecommendationContext, policy: SnapshotPolicy) -> ReviewSnapshot:
        source = super()._review_snapshot(context, policy)
        store = MemoryVersionStore(source, policy.categories_by_item, window_days=policy.short_window_days)
        for withdrawal in self.withdrawals:
            store.withdraw(withdrawal)
        self.last_version_store = store
        self.last_gate_replay = store.replay
        return store.active_snapshot

    def _long_term_preferences(
        self, memory: TemporalMemory, policy: SnapshotPolicy,
    ) -> tuple[LongTermPreference, ...]:
        if self.last_version_store is None:
            raise ContextBuildError("a versioned snapshot is required")
        return self.last_version_store.head.profile
