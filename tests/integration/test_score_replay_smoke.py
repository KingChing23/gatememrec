import hashlib
import json
from unittest.mock import Mock

import pytest

from gatememrec.benchmark.artifacts import _sha256
from gatememrec.adapters.agentrecbench.temporal import SnapshotPolicy, SnapshotRecommendationTask, TemporalMemoryAgent
from gatememrec.adapters.agentrecbench.gated import GatedMemoryAgent
from gatememrec.adapters.agentrecbench.inputs import ReplayRequest
from gatememrec.benchmark.generate import PreparedPrompt, save_json
from gatememrec.benchmark.score import materialize_predictions, ndcg_at_5, paired_intervals
from websocietysimulator.tasks import RecommendationTask


def test_ndcg_uses_the_one_relevant_items_rank():
    assert ndcg_at_5(1) == 1
    assert ndcg_at_5(3) == 0.5
    assert ndcg_at_5(6) == 0


def test_bootstrap_preserves_paired_scenario_counts():
    pairs = [
        ({"task_key": "a", "scenario": "s1", "rank": 1}, {"task_key": "a", "scenario": "s1", "rank": 7}),
        ({"task_key": "b", "scenario": "s2", "rank": 7}, {"task_key": "b", "scenario": "s2", "rank": 1}),
    ]
    report = paired_intervals(pairs, seed=42, samples=100, confidence_level=0.95)

    assert all(metric == {"delta": 0, "interval": [0, 0]} for metric in report.values())
    pairs[1][1]["task_key"] = "mispaired"
    with pytest.raises(ValueError, match="identical task keys"):
        paired_intervals(pairs, seed=42, samples=100, confidence_level=0.95)


def test_shared_response_materializes_separate_validated_rankings_without_judgments(tmp_path, monkeypatch):
    tool = Mock()
    tool.get_user.return_value = None
    tool.get_item.return_value = None
    tool.get_reviews.return_value = []
    task = RecommendationTask("u", "product", ["i1", "i2"], [-1, -1])
    request = ReplayRequest("classic/task_0", "classic", 0, SnapshotRecommendationTask(task, SnapshotPolicy(100, 30, {})))
    prepared = []
    for arm, agent_class in (("A2", TemporalMemoryAgent), ("A3", GatedMemoryAgent)):
        agent = agent_class(None)
        agent.set_interaction_tool(tool)
        agent.insert_task(request.task)
        prompt, _, _ = agent.prepare_model_input()
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        prepared.append(PreparedPrompt(request, arm, prompt, digest, 123))
    assert prepared[0].sha256 == prepared[1].sha256

    plan = {"model": "fixture", "temperature": 0.0, "max_new_tokens": 384}
    preflight = {"plan_sha256": "plan", "inference_files_sha256": {}}
    monkeypatch.setattr(
        "gatememrec.benchmark.score.prepare_smoke", lambda *_: (tool, prepared, plan, preflight),
    )
    preflight_path = tmp_path / "preflight.json"
    save_json(preflight_path, preflight)
    save_json(tmp_path / "run_manifest.json", {
        "arms": [{"task_key": request.key, "arm": entry.arm, "prompt_sha256": digest} for entry in prepared],
        "preflight_sha256": _sha256(preflight_path),
        "plan_sha256": "plan",
        "inference_files_sha256": {},
        "backend": {},
        **plan,
    })
    shards = tmp_path / "responses"
    shards.mkdir()
    save_json(shards / f"{digest}.json", {
        "raw_output": json.dumps(["i1", "outside"]),
        "call": {"prompt_sha256": digest, "input_tokens": 123, "max_new_tokens": 384, "finish_reason": "stop"},
    })

    artifact, _ = materialize_predictions(tmp_path, preflight_path, tmp_path)

    assert len(artifact["responses_sha256"]) == 1
    assert [p["arm"] for p in artifact["predictions"]] == ["A2", "A3"]
    assert all(p["final_ranking_source"] == "fallback" for p in artifact["predictions"])
    assert all(p["failure_type"] == "validation_error" for p in artifact["predictions"])
    assert all(p["ranking"] == ["i1", "i2"] for p in artifact["predictions"])
