"""Measure gate and rollback behavior on the preregistered synthetic episodes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from gatememrec.benchmark.artifacts import _sha256, _write_json
from gatememrec.memory.temporal import DAY_MS, LongTermPreference, PreferenceEvidence
from gatememrec.memory.gate import Direction, replay_write_gate
from gatememrec.examples.controlled_memory import example_evidence, example_snapshot, replay_example
from gatememrec.memory.versions import EvidenceWithdrawal, MemoryVersionStore
from gatememrec.benchmark.settings import PLAN


def replay_immediate(
    initial: Sequence[LongTermPreference], events: Sequence[PreferenceEvidence],
) -> list[dict]:
    """Overwrite the category direction on every eligible directional event."""
    profile = {preference.category_path: preference.polarity for preference in initial}
    seen_ids = {record.review_id for preference in initial for record in preference.evidence}
    trace = []
    for event in sorted(events, key=lambda item: (item.timestamp_ms, item.review_id or "")):
        review_id = event.review_id
        category = event.category_path
        before = profile.get(category)
        after = before
        valid = event.item_id and category and event.polarity in ("positive", "negative")
        action = "DISCARD"
        if review_id and review_id not in seen_ids:
            seen_ids.add(review_id)
            if valid:
                after = event.polarity
                profile[category] = after
                action = "COMMIT"
        trace.append({
            "source_review_id": review_id, "category_path": category, "timestamp_ms": event.timestamp_ms,
            "action": action, "before": before, "after": after,
        })
    return trace


def score_episode(trace: list[dict], expected: Direction, *, true_drift: bool) -> dict:
    changes = [(i, event["after"]) for i, event in enumerate(trace, start=1) if event["before"] != event["after"]]
    first_correct_change = next((i for i, after in changes if after == expected), None)
    final_direction = trace[-1]["after"]
    return {
        "write_count": sum(event["action"] == "COMMIT" for event in trace),
        "false_preference_changes": None if true_drift else sum(after != expected for _, after in changes),
        "events_to_first_correct_change": first_correct_change if true_drift else None,
        "final_direction": final_direction,
        "final_direction_correct": final_direction == expected,
    }


def compare_gate(
    initial: Sequence[LongTermPreference], events: Sequence[PreferenceEvidence],
    *, expected: Direction, true_drift: bool, window_days: int,
) -> dict:
    gated = replay_write_gate(initial, events, window_days=window_days)
    traces = {
        "immediate": replay_immediate(initial, events),
        "gated": [asdict(decision) for decision in gated.decisions],
    }
    keys = ("source_review_id", "category_path", "timestamp_ms")
    if any(
        tuple(a[key] for key in keys) != tuple(b[key] for key in keys)
        for a, b in zip(traces["immediate"], traces["gated"], strict=True)
    ):
        raise RuntimeError("gate and control saw different events")
    return {
        "scripted_drift": true_drift,
        "expected_direction": expected,
        "initial_direction": initial[0].polarity,
        "events": [asdict(event) for event in events],
        "arms": {
            name: {**score_episode(trace, expected, true_drift=true_drift), "trace": trace}
            for name, trace in traces.items()
        },
    }


def compare_rollback(window_days: int) -> tuple[dict, dict]:
    applied = replay_example(window_days=window_days)
    before_head = applied["rollback"]["previous_head_id"]
    after_head = applied["rollback"]["current_head_id"]
    before = {tuple(row["category_path"]): row for row in applied["versions"][before_head]["preferences"]}
    after = {tuple(row["category_path"]): row for row in applied["versions"][after_head]["preferences"]}
    affected = {
        category for category, row in before.items()
        if applied["rollback"]["withdrawal"]["review_id"] in row["source_review_ids"]
    }
    unaffected = before.keys() - affected
    if applied["rollback"]["outcome"] != "applied" or not affected or not unaffected:
        raise RuntimeError("rollback fixture must exercise both a retracted and an independent preference")
    applied["metrics"] = {
        "version_without_rollback_matches_clean_rebuild": before == after,
        "rollback_matches_clean_rebuild": applied["matches_clean_replay"],
        "independent_writes_before": len(unaffected),
        "independent_writes_retained": sum(before[category] == after.get(category) for category in unaffected),
    }

    snapshot, categories = example_snapshot()
    store = MemoryVersionStore(snapshot, categories, window_days=window_days)
    original = (store.head, store.active_ids, store.active_snapshot.reviews)
    boundary = []
    for offset_ms in (0, 1):
        record = store.withdraw(EvidenceWithdrawal("reverse_2", snapshot.as_of_ms + offset_ms))
        boundary.append({
            "offset_from_cutoff_ms": offset_ms, "record": asdict(record),
            "matches_unmodified_snapshot": (store.head, store.active_ids, store.active_snapshot.reviews) == original,
        })
    return applied, {
        "cutoff_ms": snapshot.as_of_ms,
        "checks": boundary,
        "unchanged_snapshot_count": sum(row["matches_unmodified_snapshot"] for row in boundary),
    }


def run(plan_path: Path = PLAN) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cases = plan["reliability_replay"]["cases"]
    window_days = plan["review_window_days"]
    old, incoming = example_evidence()
    initial = [LongTermPreference(old[0].category_path, "positive", len(old), old)]
    same_item = [
        *incoming[:2],
        replace(incoming[1], review_id="repeat_same_item_3", timestamp_ms=incoming[1].timestamp_ms + DAY_MS),
    ]
    gate_cases = [
        compare_gate(initial, incoming[:1], expected="positive", true_drift=False, window_days=window_days),
        compare_gate(initial, same_item, expected="positive", true_drift=False, window_days=window_days),
        compare_gate(initial, [incoming[0], *incoming[2:]], expected="negative", true_drift=True, window_days=window_days),
    ]
    rollback, boundary = compare_rollback(window_days)
    episodes = dict(zip(cases, [*gate_cases, rollback, boundary], strict=True))
    no_drift = [episode for episode in gate_cases if not episode["scripted_drift"]]
    drift = [episode for episode in gate_cases if episode["scripted_drift"]]
    return {
        "plan_sha256": _sha256(plan_path),
        "scope": "synthetic deterministic memory replay",
        "window_days": window_days,
        "model_calls": 0,
        "gate_metrics": {
            arm: {
                "no_drift_episodes": len(no_drift),
                "false_preference_changes": sum(case["arms"][arm]["false_preference_changes"] for case in no_drift),
                "scripted_drift_episodes": len(drift),
                "events_to_first_correct_change": [case["arms"][arm]["events_to_first_correct_change"] for case in drift],
            }
            for arm in ("immediate", "gated")
        },
        "rollback_metrics": {
            **rollback["metrics"],
            "cutoff_boundary_checks": len(boundary["checks"]),
            "unchanged_at_or_after_cutoff": boundary["unchanged_snapshot_count"],
        },
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"choose a new output file: {output}")
    report = run()
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, report)
    print(json.dumps({key: report[key] for key in ("gate_metrics", "rollback_metrics", "model_calls")}, indent=2))


if __name__ == "__main__":
    main()
