import json
from unittest.mock import Mock

from gatememrec.adapters.agentrecbench.temporal import SnapshotPolicy, SnapshotRecommendationTask
from gatememrec.memory.temporal import DAY_MS
from gatememrec.adapters.agentrecbench.gated import GatedMemoryAgent
from gatememrec.memory.versions import EvidenceWithdrawal
from gatememrec.adapters.agentrecbench.versioned import VersionedMemoryAgent, VersionedRecommendationTask
from websocietysimulator.tasks import RecommendationTask


def test_a4_ranks_from_the_rebuilt_branch_at_the_requested_cutoff():
    cutoff = 1_672_531_200_000
    raw_ratings = [(-60, 5), (-40, 4), (-20, 1), (-10, 1), (-5, 1)]
    reviews = [
        {
            "review_id": f"review{i}", "item_id": f"past{i}",
            "timestamp": cutoff + day * DAY_MS, "stars": rating, "verified_purchase": True,
        }
        for i, (day, rating) in enumerate(raw_ratings)
    ]
    tool = Mock()
    tool.get_user.return_value = None
    tool.get_item.return_value = None
    tool.get_reviews.return_value = reviews
    model = Mock(return_value='["i2","i1"]')
    base, a4 = GatedMemoryAgent(None), VersionedMemoryAgent(model)
    for agent in (base, a4):
        agent.set_interaction_tool(tool)
    request = RecommendationTask("u1", "product", ["i1", "i2"], [-1, -1])
    policy = SnapshotPolicy(cutoff, 30, {r["item_id"]: ["Cameras"] for r in reviews})
    base.insert_task(SnapshotRecommendationTask(request, policy))
    _, original, _ = base.prepare_model_input()
    assert original.temporal_memory["long_term"][0]["polarity"] == "negative"

    future = EvidenceWithdrawal("review0", cutoff)
    withdrawal = EvidenceWithdrawal("review3", cutoff - 1)
    a4.insert_task(VersionedRecommendationTask(request, policy, (future, withdrawal)))
    assert a4.workflow() == ["i2", "i1"]
    model.assert_called_once()
    prompt = model.call_args.kwargs["messages"][0]["content"]
    payload = json.loads(prompt.split("CONTEXT_JSON:\n", 1)[1])
    assert "review3" not in prompt
    assert "review0" in prompt
    assert payload["temporal_memory"]["long_term"] == [
        {
            "category_path": ["Cameras"], "distinct_item_count": 2,
            "polarity": "positive", "source_review_ids": ["review0", "review1"],
        },
    ]
    assert [entry.outcome for entry in a4.last_version_store.rollback_history] == [
        "applied", "at_or_after_cutoff",
    ]
    a4.insert_task(SnapshotRecommendationTask(request, policy))
    assert a4.last_version_store is None
    reset_prompt, _, _ = a4.prepare_model_input()
    baseline_prompt, _, _ = base.prepare_model_input()
    assert reset_prompt == baseline_prompt
