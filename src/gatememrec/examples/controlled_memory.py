"""Controlled evidence shared by the memory demo and reliability evaluation."""

from dataclasses import asdict, replace

from gatememrec.memory.gate import replay_write_gate
from gatememrec.memory.temporal import (
    DAY_MS, PreferenceEvidence, ReviewSnapshot, layer_review_snapshot, select_review_snapshot,
)
from gatememrec.memory.versions import EvidenceWithdrawal, MemoryVersion, MemoryVersionStore


def example_evidence() -> tuple[tuple[PreferenceEvidence, ...], list[PreferenceEvidence]]:
    category = ("Electronics", "Cameras")
    start_ms = 1_672_531_200_000

    def review(review_id: str, item_id: str, day: int, rating: int) -> PreferenceEvidence:
        return PreferenceEvidence(
            review_id, item_id, start_ms + day * DAY_MS, category, rating,
            title=None, text=None, verified_purchase=True,
        )

    old = (review("old_1", "camera_a", -90, 5), review("old_2", "camera_b", -60, 4))
    incoming = [
        review("reverse_1", "camera_x", 1, 1),
        review("repeat_same_item", "camera_x", 2, 1),
        review("reverse_2", "camera_y", 3, 2),
        review("reverse_3", "camera_z", 4, 1),
    ]
    return old, incoming


def example_snapshot() -> tuple[ReviewSnapshot, dict[str, tuple[str, ...]]]:
    old, incoming = example_evidence()
    office = ("Office Products", "Keyboards")
    last_camera = incoming[-1]
    keyboard_reviews = [
        replace(
            last_camera, item_id=f"keyboard_{offset}", review_id=f"office_{offset}",
            timestamp_ms=last_camera.timestamp_ms + offset * DAY_MS,
            category_path=office, rating=5,
        )
        for offset in (1, 2)
    ]
    evidence = (*old, *incoming, *keyboard_reviews)
    reviews = [asdict(review) for review in evidence]
    categories = {record.item_id: record.category_path for record in evidence}
    cutoff = keyboard_reviews[-1].timestamp_ms + 2 * DAY_MS
    return select_review_snapshot(reviews, as_of_ms=cutoff), categories


def _summarize_version(version: MemoryVersion) -> dict:
    return {
        "version_id": version.version_id,
        "parent_version_id": version.parent_version_id,
        "trigger_review_id": version.trigger_review_id,
        "preferences": [
            {
                "category_path": preference.category_path,
                "polarity": preference.polarity,
                "source_review_ids": [review.review_id for review in preference.evidence],
            }
            for preference in version.profile
        ],
    }


def replay_example(*, window_days: int = 30) -> dict:
    snapshot, categories = example_snapshot()
    cutoff = snapshot.as_of_ms
    store = MemoryVersionStore(snapshot, categories, window_days=window_days)
    before = store.active_ids
    withdrawal = EvidenceWithdrawal("reverse_2", cutoff - DAY_MS)
    rollback = store.withdraw(withdrawal)

    filtered = [review for review in snapshot.reviews if review["review_id"] != withdrawal.review_id]
    memory = layer_review_snapshot(
        select_review_snapshot(filtered, as_of_ms=cutoff), categories, short_window_days=window_days,
    )
    clean_replay = replay_write_gate(memory.long_term, memory.short_term, window_days=window_days)
    if store.head.profile != clean_replay.long_term:
        raise RuntimeError("rollback result differs from a clean replay")
    return {
        "cutoff_ms": cutoff,
        "active_before": before,
        "active_after": store.active_ids,
        "rollback": asdict(rollback),
        "versions": [_summarize_version(version) for version in store.versions],
        "matches_clean_replay": True,
    }
