import json
from unittest.mock import Mock

from gatememrec.adapters.agentrecbench.temporal import SnapshotPolicy, SnapshotRecommendationTask, TemporalMemoryAgent
from gatememrec.memory.temporal import DAY_MS
from gatememrec.adapters.agentrecbench.gated import GatedMemoryAgent
from websocietysimulator.tasks import RecommendationTask


def test_a3_exposes_committed_preference_only_in_long_term_payload():
    cutoff = 1_672_531_200_000
    ratings = [(-60, 5), (-45, 4), (-20, 1), (-10, 2), (-1, 1), (0, 5)]
    reviews = [
        {
            "review_id": f"review{index}", "item_id": f"past{index}",
            "timestamp": cutoff + day * DAY_MS, "stars": rating, "verified_purchase": True,
        }
        for index, (day, rating) in enumerate(ratings)
    ]
    tool = Mock()
    tool.get_user.return_value = None
    tool.get_item.side_effect = lambda *, item_id: {"item_id": item_id, "title": "Camera"}
    tool.get_reviews.return_value = reviews
    model = Mock(return_value='["i2","i1"]')
    a2, a3 = TemporalMemoryAgent(None), GatedMemoryAgent(model)
    request = RecommendationTask("u1", "product", ["i1", "i2"], [-1, -1])
    policy = SnapshotPolicy(cutoff, 30, {r["item_id"]: ["Cameras"] for r in reviews})
    task = SnapshotRecommendationTask(request, policy)
    for agent in (a2, a3):
        agent.set_interaction_tool(tool)
        agent.insert_task(task)

    a2_prompt, _, _ = a2.prepare_model_input()
    assert a3.workflow() == ["i2", "i1"]
    model.assert_called_once()
    a3_prompt = model.call_args.kwargs["messages"][0]["content"]
    a2_prefix, a2_json = a2_prompt.split("CONTEXT_JSON:\n", 1)
    a3_prefix, a3_json = a3_prompt.split("CONTEXT_JSON:\n", 1)
    old, gated = json.loads(a2_json), json.loads(a3_json)
    assert a2_prefix == a3_prefix
    assert old["temporal_memory"].pop("long_term")[0]["polarity"] == "positive"
    assert gated["temporal_memory"].pop("long_term") == [
        {
            "category_path": ["Cameras"], "polarity": "negative",
            "distinct_item_count": 3, "source_review_ids": ["review2", "review3", "review4"],
        },
    ]
    assert "review5" not in a3_prompt
    assert old == gated
    assert a3.last_gate_replay is not None
    assert a3.last_gate_replay.decisions[-1].action == "COMMIT"
    a3.insert_task(request)
    assert a3.last_gate_replay is None
