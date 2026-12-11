import pytest

from gatememrec.benchmark.freeze import SourceTask, prepare_request


TASK = SourceTask(
    "short_term/task_0", "short_term", 0,
    {"user_id": "u1", "candidate_category": "product", "candidate_list": ["target", "other"], "loc": [-1, -1]},
    "target", "task_hash", "judgment_hash",
)


def review(review_id, item_id, timestamp):
    return {
        "review_id": review_id, "user_id": "u1", "item_id": item_id,
        "timestamp": timestamp, "text": review_id, "helpful_vote": 100,
    }


def test_prepare_request_uses_earliest_target_event_and_clips_other_reviews_strictly():
    rows = [
        review("later_target", "target", 200),
        review("equal", "other", 100),
        review("old", "other", 99),
        review("earliest_target", "target", 100),
        review("later", "other", 110),
        review("undated", "other", None),
    ]
    request, kept, audit = prepare_request(TASK, rows)

    assert request["as_of_ms"] == 100
    assert request["candidate_list"] == ["target", "other"]
    assert "relevant_item_id" not in request
    assert "ground truth" not in request
    assert "source_judgment_sha256" not in request
    assert [row["review_id"] for row in kept] == ["old"]
    assert "helpful_vote" not in kept[0]
    assert audit["excluded_target_pair"] == 2
    assert audit["excluded_at_or_after_cutoff"] == 2
    assert audit["excluded_missing_timestamp"] == 1


@pytest.mark.parametrize("rows", [
    [review("old", "other", 99)],
    [review("target", "target", 100), review("unknown_time", "target", None)],
])
def test_preparation_raises_when_earliest_target_time_is_undetermined(rows):
    with pytest.raises(ValueError, match="earliest target timestamp"):
        prepare_request(TASK, rows)
