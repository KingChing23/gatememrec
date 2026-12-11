"""Explain saved permutation failures and replay a fixed offline repair policy."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from gatememrec.ranking.contract import RankingParseError, parse_model_output, validate_ranking
from gatememrec.benchmark.artifacts import _sha256
from gatememrec.ranking.repair import MAX_EDITS, recover_ranking
from gatememrec.benchmark.metrics import KS
from gatememrec.benchmark.generate import _writer_lock, save_json
from gatememrec.benchmark.score import scores


def inspect_output(raw: str, candidates: list[str], history_ids: set[str], target: str) -> dict:
    """Count structural errors without granting a score to an incomplete ordering."""
    try:
        values = parse_model_output(raw)
    except RankingParseError:
        return {"error_kinds": ["invalid_json"], "raw_count": None}
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        return {"error_kinds": ["invalid_shape"], "raw_count": None}

    allowed = set(candidates)
    counts = Counter(values)
    retained = list(dict.fromkeys(item_id for item_id in values if item_id in allowed))
    outside = [item_id for item_id in values if item_id not in allowed]
    missing = [item_id for item_id in candidates if item_id not in counts]
    duplicates = {item_id: count - 1 for item_id, count in counts.items() if count > 1}
    return {
        "error_kinds": [
            kind for kind, items in (("duplicate", duplicates), ("outside", outside), ("missing", missing))
            if items
        ],
        "raw_count": len(values),
        "duplicate_positions_by_id": duplicates,
        "missing_candidate_ids": missing,
        "outside_ids": outside,
        "outside_ids_in_visible_history": [item_id for item_id in outside if item_id in history_ids],
        "target_rank_in_retained_prefix": retained.index(target) + 1 if target in retained else None,
    }


def error_counts(rows: list[dict]) -> dict:
    failures = [row for row in rows if row["error_kinds"]]
    return {
        "response_count": len(rows),
        "failures": len(failures),
        "failure_patterns": dict(Counter("+".join(row["error_kinds"]) for row in failures)),
        "failures_with_candidate_count_length": sum(
            row["raw_count"] == row["candidate_count"] for row in failures
        ),
        "outside_id_positions": sum(len(row.get("outside_ids", [])) for row in failures),
        "outside_id_positions_in_visible_history": sum(
            len(row.get("outside_ids_in_visible_history", [])) for row in failures
        ),
    }


def analyze(bundle: Path, run: Path) -> dict:
    score_path = run / "score_report.json"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    predictions_path = run / "predictions.json"
    if _sha256(predictions_path) != score["predictions_sha256"]:
        raise ValueError("saved predictions differ from the score report")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    manifest_path = run / "run_manifest.json"
    if _sha256(manifest_path) != score["run_manifest_sha256"]:
        raise ValueError("saved manifest differs from the score report")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    requests_path = bundle / "inference" / "requests.jsonl"
    reviews_path = bundle / "inference" / "review.json"
    for path in (requests_path, reviews_path):
        if _sha256(path) != manifest["inference_files_sha256"][path.name]:
            raise ValueError(f"{path.name} differs from the source run")
    requests = {
        row["task_key"]: row
        for row in map(json.loads, requests_path.read_text(encoding="utf-8").splitlines())
    }
    history = defaultdict(set)
    for review in map(json.loads, reviews_path.read_text(encoding="utf-8").splitlines()):
        history[review["user_id"]].add(review["item_id"])

    rows = []
    unique = {}
    for result in score["rows"]:
        digest = result["prompt_sha256"]
        if digest not in unique:
            raw_path = run / "responses" / f"{digest}.json"
            if _sha256(raw_path) != predictions["responses_sha256"][digest]:
                raise ValueError(f"{raw_path.name} differs from saved predictions")
            raw = json.loads(raw_path.read_text(encoding="utf-8"))["raw_output"]
        else:
            raw = unique[digest]["raw_output"]
        request = requests[result["task_key"]]
        candidates = request["candidate_list"]
        if candidates != result["candidate_ids"]:
            raise ValueError(f"{result['task_key']} candidate list differs from the scored result")

        # Both recovery paths finish before the label is used for diagnosis or scoring.
        recovered = recover_ranking(raw, candidates)
        strict = recovered.ranking if recovered.source == "model" else candidates
        if strict != result["ranking"] or (not result["failure_type"]) != (recovered.source == "model"):
            raise ValueError(f"{result['task_key']} {result['arm']} failed strict replay")
        target = result["target"]
        if strict.index(target) + 1 != result["rank"]:
            raise ValueError(f"{result['task_key']} {result['arm']} strict rank differs")
        diagnostics = inspect_output(raw, candidates, history[request["user_id"]], target)
        repaired_rank = validate_ranking(recovered.ranking, candidates).index(target) + 1
        row = {
            "task_key": result["task_key"],
            "arm": result["arm"],
            "prompt_sha256": digest,
            "candidate_count": len(candidates),
            "strict_rank": result["rank"],
            "strict_source": result["final_ranking_source"],
            "replay_rank": repaired_rank,
            "replay_source": recovered.source,
            "target_appended": target in recovered.appended_ids,
            **diagnostics,
        }
        if digest in unique:
            first = unique[digest]["row"]
            if first["task_key"] != row["task_key"] or any(
                first[key] != value for key, value in row.items() if key != "arm"
            ):
                raise ValueError("shared response has inconsistent diagnosis")
        else:
            unique[digest] = {"raw_output": raw, "row": row}
        rows.append(row)

    by_arm = {}
    per_task = {}
    for arm in dict.fromkeys(row["arm"] for row in rows):
        arm_rows = [row for row in rows if row["arm"] == arm]
        per_task[arm] = {row["task_key"]: row for row in arm_rows}
        by_arm[arm] = {
            **error_counts(arm_rows),
            "repaired": sum(row["replay_source"] == "repaired" for row in arm_rows),
            "strict_scores": scores([{"rank": row["strict_rank"]} for row in arm_rows]),
            "replay_scores": scores([{"rank": row["replay_rank"]} for row in arm_rows]),
        }

    contrast_losses = []
    for contrast in score["contrasts"]:
        old, new = contrast["before"], contrast["after"]
        for key, before in per_task[old].items():
            after = per_task[new][key]
            lost = [k for k in KS if before["strict_rank"] <= k < after["strict_rank"]]
            if lost:
                contrast_losses.append({
                    "before_arm": old, "after_arm": new, "task_key": key, "lost_hit_at": lost,
                    "before_rank": before["strict_rank"], "after_rank": after["strict_rank"],
                    "before_source": before["strict_source"], "after_source": after["strict_source"],
                    "after_error_kinds": after["error_kinds"], "after_replay_rank": after["replay_rank"],
                })
    changes = [
        {
            "task_key": row["task_key"], "arm": row["arm"],
            "before_rank": row["strict_rank"], "replay_rank": row["replay_rank"],
            "gained_hit_at": [k for k in KS if row["replay_rank"] <= k < row["strict_rank"]],
            "lost_hit_at": [k for k in KS if row["strict_rank"] <= k < row["replay_rank"]],
        }
        for row in rows
        if any((row["strict_rank"] <= k) != (row["replay_rank"] <= k) for k in KS)
    ]
    return {
        "score_report_sha256": _sha256(score_path),
        "model_calls": 0,
        "logical_responses": error_counts(rows),
        "unique_responses": error_counts([entry["row"] for entry in unique.values()]),
        "bounded_repair": {
            "max_deletions": MAX_EDITS, "max_appends": MAX_EDITS,
            "repaired_logical_responses": sum(row["replay_source"] == "repaired" for row in rows),
            "repaired_unique_responses": sum(entry["row"]["replay_source"] == "repaired" for entry in unique.values()),
            "hit_changes": changes,
        },
        "by_arm": by_arm,
        "strict_contrast_losses": contrast_losses,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "run-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    output = args.output.resolve()
    with _writer_lock(run / "writer.lock"):
        if output.exists():
            parser.error(f"choose a new output file: {output}")
        report = analyze(args.bundle.resolve(strict=True), run)
        save_json(output, report)
    print(json.dumps({key: report[key] for key in (
        "logical_responses", "unique_responses", "bounded_repair", "strict_contrast_losses",
    )}, indent=2))


if __name__ == "__main__":
    main()
