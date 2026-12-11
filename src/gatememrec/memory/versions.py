"""Version long-term preference writes and replay a fixed snapshot after evidence withdrawal."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

from gatememrec.memory.temporal import LongTermPreference, ReviewSnapshot, layer_review_snapshot
from gatememrec.memory.gate import GateReplay, replay_write_gate


Profile = tuple[LongTermPreference, ...]


@dataclass(frozen=True)
class EvidenceWithdrawal:
    review_id: str
    observed_at_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.review_id, str) or not self.review_id:
            raise ValueError("withdrawal review_id must be a non-empty string")
        if type(self.observed_at_ms) is not int or self.observed_at_ms <= 0:
            raise ValueError("withdrawal observed_at_ms must be a positive integer")


@dataclass(frozen=True)
class MemoryVersion:
    version_id: int
    parent_version_id: int | None
    trigger_review_id: str | None
    profile: Profile


@dataclass(frozen=True)
class RollbackRecord:
    withdrawal: EvidenceWithdrawal
    outcome: Literal["applied", "already_withdrawn", "unknown_review", "at_or_after_cutoff"]
    previous_head_id: int
    current_head_id: int
    checkpoint_id: int | None = None
    directly_affected_ids: tuple[int, ...] = ()
    replaced_version_ids: tuple[int, ...] = ()
    replayed_version_ids: tuple[int, ...] = ()


class MemoryVersionStore:
    """Maintain an active branch and immutable previous versions for a single review snapshot."""

    def __init__(
        self,
        snapshot: ReviewSnapshot,
        categories_by_item: Mapping[str, Sequence[str]],
        *,
        window_days: int,
    ) -> None:
        self._source = replace(snapshot, reviews=tuple(MappingProxyType(dict(row)) for row in snapshot.reviews))
        self._categories = {item_id: tuple(path) for item_id, path in categories_by_item.items()}
        self._window_days = window_days
        self._review_ids = {review.get("review_id") for review in self._source.reviews}
        self._withdrawn: set[str] = set()
        self._versions: list[MemoryVersion] = []
        self._active_ids: tuple[int, ...] = ()
        self._history: list[RollbackRecord] = []
        self._active_snapshot, self._replay, candidates = self._rebuild(self._withdrawn)
        self._active_ids = self._record_branch(candidates, prefix=())

    @property
    def versions(self) -> tuple[MemoryVersion, ...]:
        return tuple(self._versions)

    @property
    def active_ids(self) -> tuple[int, ...]:
        return self._active_ids

    @property
    def head(self) -> MemoryVersion:
        return self._versions[self._active_ids[-1]]

    @property
    def active_snapshot(self) -> ReviewSnapshot:
        return self._active_snapshot

    @property
    def replay(self) -> GateReplay:
        return self._replay

    @property
    def rollback_history(self) -> tuple[RollbackRecord, ...]:
        return tuple(self._history)

    def _rebuild(self, withdrawn: set[str]) -> tuple[ReviewSnapshot, GateReplay, list[tuple[str | None, Profile]]]:
        snapshot = replace(
            self._source,
            reviews=tuple(review for review in self._source.reviews if review.get("review_id") not in withdrawn),
        )
        memory = layer_review_snapshot(snapshot, self._categories, short_window_days=self._window_days)
        replay = replay_write_gate(memory.long_term, memory.short_term, window_days=self._window_days)
        candidates: list[tuple[str | None, Profile]] = [(None, memory.long_term)]
        profile = {preference.category_path: preference for preference in memory.long_term}
        for commit in replay.commits:
            profile[commit.preference.category_path] = commit.preference
            candidates.append((commit.trigger_review_id, tuple(profile[key] for key in sorted(profile))))
        return snapshot, replay, candidates

    def _record_branch(
        self,
        candidates: Sequence[tuple[str | None, Profile]],
        *,
        prefix: tuple[int, ...],
    ) -> tuple[int, ...]:
        active = list(prefix)
        for trigger, profile in candidates[len(prefix):]:
            version_id = len(self._versions)
            version = MemoryVersion(version_id, active[-1] if active else None, trigger, profile)
            self._versions.append(version)
            active.append(version_id)
        return tuple(active)

    def withdraw(self, withdrawal: EvidenceWithdrawal) -> RollbackRecord:
        """Recompute the branch without a known, causally visible withdrawal's evidence."""
        review_id = withdrawal.review_id
        previous_head = self.head.version_id
        if withdrawal.observed_at_ms >= self._source.as_of_ms:
            record = RollbackRecord(withdrawal, "at_or_after_cutoff", previous_head, previous_head)
        elif review_id in self._withdrawn:
            record = RollbackRecord(withdrawal, "already_withdrawn", previous_head, previous_head)
        elif review_id not in self._review_ids:
            record = RollbackRecord(withdrawal, "unknown_review", previous_head, previous_head)
        else:
            withdrawn = self._withdrawn | {review_id}
            snapshot, replay, candidates = self._rebuild(withdrawn)
            directly_affected = tuple(
                version_id for version_id in self._active_ids
                if any(
                    evidence.review_id == review_id
                    for preference in self._versions[version_id].profile
                    for evidence in preference.evidence
                )
            )
            # Replay also captures indirect dependencies such as an event that
            # reset pending votes without ever being cited by a version.
            prefix_size = 0
            for version_id, candidate in zip(self._active_ids, candidates):
                version = self._versions[version_id]
                if (version.trigger_review_id, version.profile) != candidate:
                    break
                prefix_size += 1
            prefix = self._active_ids[:prefix_size]
            replaced = self._active_ids[prefix_size:]
            active = self._record_branch(candidates, prefix=prefix)
            self._withdrawn = withdrawn
            self._active_snapshot, self._replay, self._active_ids = snapshot, replay, active
            record = RollbackRecord(
                withdrawal, "applied", previous_head, self.head.version_id,
                checkpoint_id=prefix[-1] if prefix else None,
                directly_affected_ids=directly_affected,
                replaced_version_ids=replaced,
                replayed_version_ids=active[prefix_size:],
            )
        self._history.append(record)
        return record
