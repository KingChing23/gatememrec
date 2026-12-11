"""Build a fixed three-scenario Amazon cohort and a target-event-time replay dataset."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gatememrec.ranking.contract import validate_ranking
from gatememrec.benchmark.jsonl import _stream_select_jsonl
from gatememrec.benchmark.artifacts import _git_commit, _sha256, _write_json
from gatememrec.adapters.amazon_profile import normalize_amazon_item


SCENARIOS = ("classic", "short_term", "user_cold_start")
INDICES = tuple(range(20))
CATALOG_FIELDS = ("item_id", "title", "categories", "main_category", "description")
REVIEW_FIELDS = ("review_id", "user_id", "item_id", "title", "text", "stars", "timestamp", "verified_purchase")


@dataclass(frozen=True)
class SourceTask:
    key: str
    scenario: str
    index: int
    task: dict[str, Any]
    target_item_id: str
    task_sha256: str
    judgment_sha256: str


def read_tasks(data: Path) -> list[SourceTask]:
    tasks = []
    for scenario in SCENARIOS:
        track = data / "task" / scenario / "amazon"
        for index in INDICES:
            task_path = track / "tasks" / f"task_{index}.json"
            judgment_path = track / "groundtruth" / f"groundtruth_{index}.json"
            task = json.loads(task_path.read_text(encoding="utf-8"))
            judgment = json.loads(judgment_path.read_text(encoding="utf-8"))
            candidates = validate_ranking(task["candidate_list"], task["candidate_list"])
            target = judgment["ground truth"]
            if (
                task["type"] != "recommendation" or task.get("data type") not in (None, "real")
                or len(candidates) != 20 or target not in candidates
            ):
                raise ValueError(f"invalid recommendation task: {task_path}")
            tasks.append(SourceTask(
                f"{scenario}/task_{index}", scenario, index, task, target,
                _sha256(task_path), _sha256(judgment_path),
            ))
    if len({task.task["user_id"] for task in tasks}) != len(tasks):
        raise ValueError("the frozen cohort must contain one task per user")
    return tasks


def prepare_request(task: SourceTask, reviews: list[dict[str, Any]]) -> tuple[dict, list[dict], dict]:
    """Use labels during offline reconstruction, keeping positive review records out of inference."""
    def valid_time(row: dict[str, Any]) -> bool:
        return type(row.get("timestamp")) is int and row["timestamp"] > 0

    targets = [row for row in reviews if row["item_id"] == task.target_item_id]
    if not targets or not all(valid_time(row) for row in targets):
        raise ValueError(f"{task.key}: cannot establish an earliest target timestamp")
    cutoff = min(row["timestamp"] for row in targets)
    kept = []
    counts: Counter[str] = Counter()
    for row in reviews:
        if row["item_id"] == task.target_item_id:
            counts["excluded_target_pair"] += 1
        elif not valid_time(row):
            counts["excluded_missing_timestamp"] += 1
        elif row["timestamp"] >= cutoff:
            counts["excluded_at_or_after_cutoff"] += 1
        else:
            kept.append({field: row[field] for field in REVIEW_FIELDS if field in row})
    request = {
        "task_key": task.key,
        "scenario": task.scenario,
        "index": task.index,
        **{field: task.task[field] for field in ("user_id", "candidate_category", "candidate_list", "loc")},
        "as_of_ms": cutoff,
    }
    audit = {
        "task_key": task.key,
        "source_task_sha256": task.task_sha256,
        "source_judgment_sha256": task.judgment_sha256,
        "target_pair_match_count": len(targets),
        "eligible_review_count": len(kept),
        "excluded_target_pair": counts["excluded_target_pair"],
        "excluded_missing_timestamp": counts["excluded_missing_timestamp"],
        "excluded_at_or_after_cutoff": counts["excluded_at_or_after_cutoff"],
    }
    return request, kept, audit


def _read_source_reviews(data: Path, tasks: list[SourceTask], scratch: Path) -> tuple[dict, dict]:
    groups: dict[Path, set[str]] = {}
    for scenario in SCENARIOS:
        path = data / "runtime" / scenario / "review.json"
        common = next((source for source in groups if source.samefile(path)), path)
        groups.setdefault(common, set()).add(scenario)
    reviews: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sources = {}
    for source, scenarios in groups.items():
        users = frozenset(task.task["user_id"] for task in tasks if task.scenario in scenarios)
        target = scratch / f"{source.parent.name}_reviews.json"
        stats = _stream_select_jsonl(
            source=source, destination=target, key_field="user_id",
            wanted_ids=users, require_all_ids=True, allow_multiple_rows_per_id=True,
            on_selected=lambda review: reviews[review["user_id"]].append(review),
            progress_every=0,
        )
        sources[source.relative_to(data).as_posix()] = {
            **asdict(stats), "scenarios": sorted(scenarios),
        }
        print(f"Read review source for {', '.join(sorted(scenarios))}: {stats.selected_rows} rows.", flush=True)
    return reviews, sources


def _write_jsonl(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def freeze(repo: Path, destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError(f"choose a new output directory: {destination}")
    data = repo / "data" / "official"
    tasks = read_tasks(data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".freeze-t10-") as temporary:
        scratch = Path(temporary)
        reviews_by_user, review_sources = _read_source_reviews(data, tasks, scratch)
        bundle = scratch / "bundle"
        inference, evaluation = bundle / "inference", bundle / "evaluation"
        inference.mkdir(parents=True)
        evaluation.mkdir()
        requests, audits, clipped_reviews = [], [], []
        for task in tasks:
            request, reviews, audit = prepare_request(task, reviews_by_user[task.task["user_id"]])
            requests.append(request)
            audits.append(audit)
            clipped_reviews.extend(reviews)

        candidate_ids = {item_id for request in requests for item_id in request["candidate_list"]}
        reviewed_ids = {row["item_id"] for row in clipped_reviews}
        item_catalog = {}

        def collect_item(item: dict[str, Any]) -> None:
            item_catalog[item["item_id"]] = {field: item[field] for field in CATALOG_FIELDS if field in item}

        item_source = data / "runtime" / "classic" / "item.json"
        catalog = _stream_select_jsonl(
            source=item_source, destination=scratch / "item_source_rows.json",
            key_field="item_id", wanted_ids=frozenset(candidate_ids | reviewed_ids),
            require_all_ids=False, allow_multiple_rows_per_id=False, progress_every=0,
            on_selected=collect_item,
        )
        if candidate_ids - item_catalog.keys():
            raise ValueError("published catalog is missing frozen candidates")
        _write_jsonl(inference / "requests.jsonl", requests)
        _write_jsonl(inference / "review.json", clipped_reviews)
        _write_jsonl(inference / "item.json", item_catalog.values())
        _write_jsonl(inference / "user.json", ({"user_id": row["user_id"]} for row in requests))
        _write_json(inference / "history_item_categories.json", {
            item_id: normalize_amazon_item(item_catalog[item_id])["categories"]
            for item_id in sorted(reviewed_ids & item_catalog.keys())
        })
        _write_jsonl(evaluation / "judgments.jsonl", (
            {"task_key": task.key, "relevant_item_id": task.target_item_id}
            for task in tasks
        ))
        tracks = {}
        for scenario in SCENARIOS:
            per_task = [audit for task, audit in zip(tasks, audits, strict=True) if task.scenario == scenario]
            tracks[scenario] = {
                "tasks": len(per_task),
                "eligible_reviews": sum(row["eligible_review_count"] for row in per_task),
                "empty_histories": sum(not row["eligible_review_count"] for row in per_task),
                "multiple_target_rows": sum(row["target_pair_match_count"] > 1 for row in per_task),
                "excluded_target_pair": sum(row["excluded_target_pair"] for row in per_task),
                "excluded_at_or_after_cutoff": sum(row["excluded_at_or_after_cutoff"] for row in per_task),
            }
        manifest = {
            "protocol": "Amazon target-event-time replay v1",
            "official_repo_commit": _git_commit(repo),
            "cutoff_rule": "Earliest valid recorded event for the held-out user-item pair in its scenario review source.",
            "visible_review_rule": "Exclude all target-pair rows and retain only known timestamps strictly before cutoff.",
            "catalog_fields": list(CATALOG_FIELDS),
            "catalog_time": "Published snapshot; historical availability of descriptive metadata is unverified.",
            "review_sources": review_sources,
            "catalog_source": asdict(catalog),
            "historical_items_missing_catalog_records": len(reviewed_ids - item_catalog.keys()),
            "tracks": tracks,
            "task_audit": audits,
            "files_sha256": {
                path.relative_to(bundle).as_posix(): _sha256(path)
                for directory in (inference, evaluation)
                for path in sorted(directory.iterdir())
            },
        }
        _write_json(bundle / "manifest.json", manifest)
        bundle.rename(destination)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = freeze(args.repo_root.resolve(strict=True), args.output_dir.resolve())
    print(json.dumps(manifest["tracks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
