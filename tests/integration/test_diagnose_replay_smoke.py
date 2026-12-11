import pytest

from gatememrec.benchmark.diagnose import inspect_output


def test_permutation_diagnosis_counts_each_error_with_candidate_count_length():
    diagnostics = inspect_output(
        '["historical", "i3", "i3", "i1"]',
        ["i1", "i2", "i3", "i4"],
        {"historical"},
        "i1",
    )

    assert diagnostics["raw_count"] == 4
    assert diagnostics["error_kinds"] == ["duplicate", "outside", "missing"]
    assert diagnostics["duplicate_positions_by_id"] == {"i3": 1}
    assert diagnostics["outside_ids_in_visible_history"] == ["historical"]
    assert diagnostics["missing_candidate_ids"] == ["i2", "i4"]
    assert diagnostics["target_rank_in_retained_prefix"] == 2


@pytest.mark.parametrize(("raw", "error"), [
    ('["i1"', "invalid_json"),
    ('{"ranking": ["i1"]}', "invalid_shape"),
])
def test_unusable_output_does_not_receive_prefix_rank(raw, error):
    assert inspect_output(raw, ["i1"], set(), "i1") == {"error_kinds": [error], "raw_count": None}
