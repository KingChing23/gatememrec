import json
from unittest.mock import Mock

from gatememrec.adapters.agentrecbench.temporal import SnapshotPolicy, SnapshotProfileAgent, SnapshotRecommendationTask, TemporalMemoryAgent
from gatememrec.memory.temporal import DAY_MS
from websocietysimulator.tasks import RecommendationTask


AS_OF = 1_672_531_200_000
CANDIDATES = ["i1", "i2"]


def test_a2_adds_only_memory_layers_to_the_shared_visible_prompt():
    task = RecommendationTask("u1", "product", CANDIDATES, [-1, -1])
    categories = {
        "past1": ["Cameras"], "past2": ["Cameras"], "past3": ["Cameras"],
        "later": ["future category"],
    }
    snapshot_task = SnapshotRecommendationTask(task, SnapshotPolicy(AS_OF, 30, categories))
    assert "categories_by_item" not in snapshot_task.to_dict()
    tool = Mock()
    tool.get_user.return_value = {"user_id": "u1"}
    tool.get_item.side_effect = lambda *, item_id: {"item_id": item_id, "title": "Camera"}
    tool.get_reviews.return_value = [
        {"review_id": "old1", "item_id": "past1", "timestamp": AS_OF - 60 * DAY_MS, "stars": 5},
        {"review_id": "old2", "item_id": "past2", "timestamp": AS_OF - 40 * DAY_MS, "stars": 4},
        {"review_id": "recent", "item_id": "past3", "timestamp": AS_OF - DAY_MS, "stars": 1},
        {"review_id": "later", "item_id": "later", "timestamp": AS_OF, "text": "future review text"},
        {"review_id": "undated", "item_id": "later"},
    ]
    control = SnapshotProfileAgent(None)
    model = Mock(return_value='["i2","i1"]')
    a2 = TemporalMemoryAgent(model)
    for agent in (control, a2):
        agent.set_interaction_tool(tool)
        agent.insert_task(snapshot_task)
    control_prompt, _, _ = control.prepare_model_input()
    assert a2.workflow() == ["i2", "i1"]
    model.assert_called_once()
    a2_prompt = model.call_args.kwargs["messages"][0]["content"]
    control_instructions, control_json = control_prompt.split("CONTEXT_JSON:\n", 1)
    a2_instructions, a2_json = a2_prompt.split("CONTEXT_JSON:\n", 1)
    flat, layered = json.loads(control_json), json.loads(a2_json)

    assert control_instructions == a2_instructions
    assert "future review text" not in a2_prompt
    assert "future category" not in a2_prompt
    assert [review["review_id"] for review in layered["historical_reviews"]] == ["old1", "old2", "recent"]
    assert layered["temporal_memory"].pop("short_term") == [
        {"source_review_id": "recent", "polarity": "negative"},
    ]
    assert layered["temporal_memory"].pop("long_term") == [
        {
            "category_path": ["Cameras"], "polarity": "positive",
            "distinct_item_count": 2, "source_review_ids": ["old1", "old2"],
        },
    ]
    assert layered == flat


def test_a2_needs_an_explicit_cutoff_each_time_a_task_is_inserted():
    task = RecommendationTask("u1", "product", CANDIDATES, [-1, -1])
    tool = Mock()
    tool.get_user.return_value = None
    tool.get_reviews.return_value = []
    tool.get_item.return_value = None
    model = Mock()
    agent = TemporalMemoryAgent(model)
    agent.set_interaction_tool(tool)
    agent.insert_task(SnapshotRecommendationTask(task, SnapshotPolicy(AS_OF, 30, {})))
    _, context, _ = agent.prepare_model_input()
    assert context.temporal_memory["short_term"] == []
    assert context.temporal_memory["long_term"] == []

    agent.insert_task(task)
    assert agent.workflow() == CANDIDATES
    assert agent.last_run_record.failure_type == "context_error"
    model.assert_not_called()
