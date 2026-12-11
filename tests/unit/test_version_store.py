from gatememrec.memory.temporal import DAY_MS, select_review_snapshot
from gatememrec.examples.controlled_memory import replay_example
from gatememrec.memory.versions import EvidenceWithdrawal, MemoryVersionStore


AS_OF = 1_672_531_200_000
CATEGORY = ("Cameras",)


def review(review_id, days_ago, rating):
    return {
        "review_id": review_id, "item_id": review_id, "rating": rating,
        "timestamp_ms": AS_OF - days_ago * DAY_MS, "verified_purchase": True,
    }


def make_store(reviews):
    categories = {row["item_id"]: CATEGORY for row in reviews}
    return MemoryVersionStore(
        select_review_snapshot(reviews, as_of_ms=AS_OF), categories, window_days=30,
    )


def test_retraction_replays_unrelated_later_write_from_clean_checkpoint():
    example = replay_example()
    assert example["active_before"] == (0, 1, 2)
    assert example["active_after"] == (0, 3)
    assert example["matches_clean_replay"] is True
    rollback = example["rollback"]
    assert rollback["checkpoint_id"] == 0
    assert rollback["directly_affected_ids"] == (1, 2)
    assert rollback["replayed_version_ids"] == (3,)
    versions = example["versions"]
    assert versions[2]["preferences"][0]["polarity"] == "negative"
    assert versions[3]["parent_version_id"] == 0
    assert versions[3]["preferences"][0]["polarity"] == "positive"
    assert versions[3]["preferences"][1] == versions[2]["preferences"][1]


def test_withdrawal_rebuilds_seed_and_is_idempotent():
    store = make_store([review("old1", 60, 5), review("old2", 45, 4)])
    old_head = store.head
    event = EvidenceWithdrawal("old1", AS_OF - 1)
    result = store.withdraw(event)
    assert result.directly_affected_ids == (0,)
    assert result.checkpoint_id is None
    assert store.active_ids == (1,)
    assert store.head.profile == ()
    assert store.head.parent_version_id is None
    assert store.versions[0] == old_head

    assert store.withdraw(event).outcome == "already_withdrawn"
    assert store.withdraw(EvidenceWithdrawal("unknown", AS_OF - 1)).outcome == "unknown_review"
    assert len(store.versions) == 2
    assert store.active_ids == (1,)


def test_withdrawal_can_change_a_later_decision_without_a_direct_citation():
    store = make_store([
        review("old1", 60, 5), review("old2", 45, 4),
        review("neg1", 20, 1), review("confirm", 19, 5),
        review("neg2", 18, 1), review("neg3", 17, 1),
    ])
    assert store.head.profile[0].polarity == "positive"
    result = store.withdraw(EvidenceWithdrawal("confirm", AS_OF - 1))

    assert result.directly_affected_ids == ()
    assert result.checkpoint_id == 0
    assert result.replayed_version_ids == (1,)
    assert store.head.profile[0].polarity == "negative"


def test_withdrawal_at_prediction_cutoff_does_not_change_snapshot():
    store = make_store([review("old1", 60, 5), review("old2", 45, 4)])
    result = store.withdraw(EvidenceWithdrawal("old1", AS_OF))

    assert result.outcome == "at_or_after_cutoff"
    assert store.active_ids == (0,)
    assert len(store.active_snapshot.reviews) == 2
