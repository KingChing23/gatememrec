"""Tests for aligned context collection, strict prompts, and stable paths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gatememrec.ranking.context import (
    ContextBuildError,
    build_ranking_prompt,
    collect_recommendation_context,
    resolve_track_paths,
)


class FakeInteractionTool:
    def __init__(self, items: dict[str, dict[str, Any] | None]) -> None:
        self.items = items
        self.user_calls: list[str] = []
        self.item_calls: list[str] = []
        self.review_calls: list[str] = []

    def get_user(self, *, user_id: str) -> dict[str, Any]:
        self.user_calls.append(user_id)
        return {"user_id": user_id, "profile": "likes cameras"}

    def get_item(self, *, item_id: str) -> dict[str, Any] | None:
        self.item_calls.append(item_id)
        return self.items.get(item_id)

    def get_reviews(self, *, user_id: str) -> list[dict[str, Any]]:
        self.review_calls.append(user_id)
        return [{"review_id": "R1", "item_id": "HISTORY", "text": "great"}]


def make_task() -> dict[str, Any]:
    return {
        "user_id": "U1",
        "candidate_category": "product",
        "candidate_list": ["I1", "I2", "I3"],
        "loc": [-1, -1],
    }


def make_context():
    tool = FakeInteractionTool(
        {
            "I1": {"item_id": "I1", "title": "Camera", "ignored": "large field"},
            "I2": None,
            "I3": {"item_id": "I3", "title": "Tripod"},
        }
    )
    return tool, collect_recommendation_context(tool, make_task())


def test_context_preserves_candidate_alignment_and_missing_item() -> None:
    tool, context = make_context()

    assert context.candidate_ids == ["I1", "I2", "I3"]
    assert len(context.item_profiles) == len(context.candidate_ids)
    assert [item["item_id"] for item in context.item_profiles] == context.candidate_ids
    assert context.item_profiles[1] == {"item_id": "I2", "metadata_missing": True}
    assert tool.item_calls == ["I1", "I2", "I3"]
    assert tool.user_calls == ["U1"]
    assert tool.review_calls == ["U1"]
    assert context.user_profile == {"user_id": "U1", "profile": "likes cameras"}
    assert context.historical_reviews[0]["review_id"] == "R1"


def test_context_rejects_mismatched_item_id() -> None:
    tool = FakeInteractionTool({"I1": {"item_id": "WRONG", "title": "Camera"}, "I2": None, "I3": None})

    with pytest.raises(ContextBuildError, match="I1"):
        collect_recommendation_context(tool, make_task())


def test_prompt_contains_structured_complete_context_and_dynamic_count() -> None:
    _, context = make_context()

    prompt = build_ranking_prompt(context)

    assert "Rank all 3 candidate IDs" in prompt
    assert "Return ONLY a JSON array of strings using double quotes" in prompt
    assert "each candidate ID exactly once" in prompt
    context_json = prompt.split("CONTEXT_JSON:\n", maxsplit=1)[1]
    payload = json.loads(context_json)
    assert payload["candidate_ids"] == ["I1", "I2", "I3"]
    assert [item["item_id"] for item in payload["item_profiles"]] == payload["candidate_ids"]
    assert payload["user_profile"]["user_id"] == "U1"
    assert payload["historical_reviews"][0]["review_id"] == "R1"
    assert "ignored" not in payload["item_profiles"][0]


def test_resolve_track_paths_does_not_depend_on_cwd(tmp_path: Path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    track_dir = repo_root / "example" / "track2" / "amazon"
    (track_dir / "tasks").mkdir(parents=True)
    (track_dir / "groundtruth").mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    paths = resolve_track_paths(repo_root, "amazon")

    assert paths.track_dir == track_dir.resolve()
    assert paths.task_dir == (track_dir / "tasks").resolve()
    assert paths.groundtruth_dir == (track_dir / "groundtruth").resolve()
    assert paths.block_set_dir == track_dir.resolve()


def test_resolve_track_paths_rejects_missing_directories(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="tasks"):
        resolve_track_paths(tmp_path, "amazon")


@pytest.mark.parametrize("task_set", ["", ".", "..", "../amazon", "x/y", "x\\y"])
def test_resolve_track_paths_rejects_unsafe_task_set(tmp_path: Path, task_set: str) -> None:
    with pytest.raises(ValueError, match="task_set"):
        resolve_track_paths(tmp_path, task_set)
