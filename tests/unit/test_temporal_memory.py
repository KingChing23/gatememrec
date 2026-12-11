import pytest

from gatememrec.memory.temporal import DAY_MS, build_temporal_memory


AS_OF = 1_672_531_200_000
SHORT_START = AS_OF - 30 * DAY_MS


def review(review_id, item_id, timestamp_ms, rating=5):
    return {
        "review_id": review_id,
        "item_id": item_id,
        "timestamp_ms": timestamp_ms,
        "rating": rating,
    }


def test_cutoff_excludes_ties_future_and_unknown_times_before_layering():
    records = [
        review("equal", "i1", AS_OF),
        review("no_time", "i1", None),
        review("window_start", "i1", SHORT_START),
        review("just_before", "i1", AS_OF - 1),
        review("future", "i1", AS_OF + 1),
        review("older", "i1", SHORT_START - 1),
    ]
    memory = build_temporal_memory(records, {"i1": ("Cameras",)}, as_of_ms=AS_OF)

    assert [e.review_id for e in memory.short_term] == ["just_before", "window_start"]
    assert memory.older_review_count == 1
    assert memory.missing_timestamp_count == 1
    assert memory.at_or_after_cutoff_count == 2
    assert memory.long_term == ()


def test_long_term_requires_distinct_items_and_consistent_direction():
    old = SHORT_START - DAY_MS
    categories = {
        "i1": ("Cameras",), "i2": ("Cameras",),
        "i3": ("Games",), "i4": ("Games",), "i5": ("Cases",),
    }
    older = [
        review("camera1", "i1", old),
        review("camera2", "i2", old, 4),
        review("game1", "i3", old),
        review("game2", "i4", old, 1),
        review("case1", "i5", old),
        review("case_duplicate", "i5", old - DAY_MS),
    ]
    newer = [
        review("recent_camera_dislike", "i1", AS_OF - DAY_MS, 2),
        review("future_camera_dislike", "i2", AS_OF + DAY_MS, 1),
    ]
    memory = build_temporal_memory(older + newer, categories, as_of_ms=AS_OF)

    [preference] = memory.long_term
    assert preference.category_path == ("Cameras",)
    assert preference.polarity == "positive"
    assert preference.distinct_item_count == 2
    assert {e.review_id for e in preference.evidence} == {"camera1", "camera2"}
    assert memory.short_term[0].review_id == "recent_camera_dislike"
    assert memory.short_term[0].polarity == "negative"


@pytest.mark.parametrize("as_of_ms", [None, True, 0, "1672531200000"])
def test_request_time_must_be_explicit_integer(as_of_ms):
    with pytest.raises(ValueError, match="as_of_ms"):
        build_temporal_memory([], {}, as_of_ms=as_of_ms)
