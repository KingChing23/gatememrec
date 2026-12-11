"""Load recommendation requests and tools from the inference partition alone."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from gatememrec.ranking.contract import validate_ranking
from gatememrec.adapters.agentrecbench.temporal import SnapshotPolicy, SnapshotRecommendationTask
from websocietysimulator.tasks import RecommendationTask
from websocietysimulator.tools import InteractionTool


@dataclass(frozen=True)
class ReplayRequest:
    key: str
    scenario: str
    index: int
    task: SnapshotRecommendationTask


def load_inference_inputs(
    directory: Path, *, window_days: int,
) -> tuple[InteractionTool, list[ReplayRequest]]:
    tool = InteractionTool(data_dir=str(directory))
    categories = json.loads((directory / "history_item_categories.json").read_text(encoding="utf-8"))
    rows = (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    requests: list[ReplayRequest] = []
    keys = set()
    for line in rows:
        row = json.loads(line)
        key = row["task_key"]
        if key != f"{row['scenario']}/task_{row['index']}" or key in keys:
            raise ValueError(f"invalid or repeated task key: {key}")
        keys.add(key)
        candidates = validate_ranking(row["candidate_list"], row["candidate_list"])
        if len(candidates) != 20:
            raise ValueError(f"{key} must have 20 candidates")
        as_of_ms = row["as_of_ms"]
        if type(as_of_ms) is not int or as_of_ms <= 0:
            raise ValueError(f"{key} has an invalid timestamp")
        user = row["user_id"]
        for review in tool.get_reviews(user_id=user):
            timestamp = review.get("timestamp")
            if type(timestamp) is not int or not 0 < timestamp < as_of_ms:
                raise ValueError(f"{key} contains a review outside the eligible history")
        task = RecommendationTask(user, row["candidate_category"], candidates, row["loc"])
        policy = SnapshotPolicy(as_of_ms, window_days, categories)
        requests.append(ReplayRequest(key, row["scenario"], row["index"], SnapshotRecommendationTask(task, policy)))
    return tool, requests
