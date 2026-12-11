from gatememrec.benchmark.reliability import run


def test_gate_replay_separates_noise_resistance_from_adaptation_delay():
    report = run()
    metrics = report["gate_metrics"]
    assert metrics["immediate"]["false_preference_changes"] == 2
    assert metrics["gated"]["false_preference_changes"] == 0
    assert metrics["immediate"]["events_to_first_correct_change"] == [1]
    assert metrics["gated"]["events_to_first_correct_change"] == [3]

    same_item = report["episodes"]["repeated feedback for one product"]["arms"]
    assert same_item["immediate"]["write_count"] == 3
    assert same_item["immediate"]["false_preference_changes"] == 1
    assert [event["support_weight"] for event in same_item["gated"]["trace"]] == [1, 1, 1]


def test_rollback_replay_checks_clean_reference_and_cutoff_boundaries():
    report = run()
    metrics = report["rollback_metrics"]
    assert metrics["version_without_rollback_matches_clean_rebuild"] is False
    assert metrics["rollback_matches_clean_rebuild"] is True
    assert metrics["independent_writes_retained"] == metrics["independent_writes_before"] == 1
    assert metrics["unchanged_at_or_after_cutoff"] == metrics["cutoff_boundary_checks"] == 2
