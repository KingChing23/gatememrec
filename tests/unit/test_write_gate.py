from gatememrec.memory.temporal import DAY_MS, LongTermPreference, PreferenceEvidence
from gatememrec.memory.gate import replay_write_gate


AS_OF = 1_672_531_200_000
CATEGORY = ("Electronics", "Cameras")


def evidence(review_id, item_id, day, rating, *, verified=True):
    return PreferenceEvidence(
        review_id, item_id, AS_OF + day * DAY_MS, CATEGORY, rating,
        title=None, text=None, verified_purchase=verified,
    )


def initial_preference():
    records = (evidence("old1", "a", -90, 5), evidence("old2", "b", -60, 4))
    return LongTermPreference(CATEGORY, "positive", 2, records)


def test_single_conflict_and_repeated_product_cannot_reverse_established_preference():
    initial = initial_preference()
    records = [
        evidence("first", "x", 1, 1),
        evidence("same_product", "x", 2, 1),
        evidence("second", "y", 3, 2),
        evidence("third", "z", 4, 1),
    ]
    isolated = replay_write_gate([initial], records[:1])
    assert isolated.long_term == (initial,)
    assert isolated.decisions[0].action == "QUARANTINE"

    sustained = replay_write_gate([initial], list(reversed(records)))
    assert [decision.action for decision in sustained.decisions] == [
        "QUARANTINE", "QUARANTINE", "QUARANTINE", "COMMIT",
    ]
    assert [decision.support_weight for decision in sustained.decisions] == [1.0, 1.0, 2.0, 3.0]
    assert sustained.decisions[-1].supporting_review_ids == ("same_product", "second", "third")
    assert sustained.long_term[0].polarity == "negative"
    assert sustained.long_term[0].distinct_item_count == 3


def test_repeat_source_id_and_neutral_score_do_not_supply_votes():
    records = [
        evidence("first", "x", 1, 5),
        evidence("first", "y", 2, 5),
        evidence("neutral", "n", 3, 3),
        evidence("weak", "y", 4, 5, verified=None),
        evidence("another_weak", "z", 5, 5, verified=False),
    ]
    replay = replay_write_gate([], records)

    assert [decision.action for decision in replay.decisions] == [
        "SHORT_ONLY", "DISCARD", "DISCARD", "SHORT_ONLY", "COMMIT",
    ]
    assert replay.decisions[3].support_weight == 1.5
    assert replay.decisions[3].confidence == 0.75
    assert replay.long_term[0].distinct_item_count == 3


def test_confirmation_interrupts_reversal_and_older_votes_expire():
    records = [
        evidence("first", "x", 1, 1),
        evidence("confirms", "a", 2, 5),
        evidence("second", "y", 3, 2),
        evidence("expired_at_day34", "z", 4, 1),
        evidence("last_in_window", "p", 35, 1),
    ]
    replay = replay_write_gate([initial_preference()], records, window_days=30)

    assert [decision.support_weight for decision in replay.decisions] == [1.0, 0.0, 1.0, 2.0, 1.0]
    assert replay.decisions[1].reason == "confirms_current_direction"
    assert replay.decisions[-1].supporting_review_ids == ("last_in_window",)
    assert replay.long_term[0].polarity == "positive"
