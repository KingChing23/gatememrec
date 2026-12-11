from unittest.mock import Mock

from gatememrec.adapters.agentrecbench.baseline import CleanBaseAgent
from gatememrec.adapters.amazon_profile import normalize_amazon_item, normalize_amazon_review
from gatememrec.adapters.agentrecbench.profile import ProfileAgent
from websocietysimulator.tasks import RecommendationTask


def test_amazon_item_uses_primary_category_only_when_path_is_empty():
    raw = {
        "item_id": "I1",
        "title": " Compact camera ",
        "categories": [" Cameras ", "Digital cameras"],
        "main_category": "Electronics",
        "description": ["", " Optical zoom ", None],
        "price": 0.0,
        "average_rating": 4.8,
        "rating_number": 42,
    }

    assert normalize_amazon_item(raw) == {
        "item_id": "I1",
        "metadata_missing": False,
        "title": "Compact camera",
        "categories": ["Cameras", "Digital cameras"],
        "description": ["Optical zoom"],
        "price": 0.0,
        "average_rating": 4.8,
        "rating_count": 42,
    }
    assert normalize_amazon_item({**raw, "categories": []})["categories"] == ["Electronics"]


def test_numeric_fields_keep_missing_and_invalid_values_distinct_from_zero():
    missing = normalize_amazon_item({"item_id": "missing", "metadata_missing": True})
    invalid = normalize_amazon_item({
        "item_id": "invalid", "price": float("nan"), "average_rating": 6, "rating_number": False,
    })

    assert missing["item_id"] == "missing"
    assert missing["metadata_missing"] is True
    assert invalid["metadata_missing"] is False
    for key in ("price", "average_rating", "rating_count"):
        assert missing[key] is None
        assert invalid[key] is None


def test_review_preserves_provenance_and_timestamp_unit():
    raw = {
        "review_id": "R1",
        "item_id": "past",
        "title": " Compact ",
        "text": "Fits in a pocket",
        "stars": 2.0,
        "timestamp": 1631980490894,
        "verified_purchase": False,
        "images": ["image-url"],
    }

    assert normalize_amazon_review(raw) == {
        "review_id": "R1",
        "item_id": "past",
        "title": "Compact",
        "text": "Fits in a pocket",
        "rating": 2.0,
        "timestamp_ms": 1631980490894,
        "verified_purchase": False,
    }
    assert normalize_amazon_review({"timestamp": True})["timestamp_ms"] is None


def test_a1_projects_context_and_uses_original_ranking_contract():
    tool = Mock()
    tool.get_user.return_value = {"user_id": "U1"}
    items = {
        "I1": {"item_id": "I1", "main_category": "Electronics", "title": "Camera"},
        "I2": None,
    }
    tool.get_item.side_effect = lambda *, item_id: items[item_id]
    tool.get_reviews.return_value = [{"review_id": "R1", "item_id": "past", "stars": 5}]
    task = RecommendationTask("U1", "product", ["I1", "I2"], [-1, -1])
    model = Mock(return_value='["I2","I1"]')
    base = CleanBaseAgent(model)
    a1 = ProfileAgent(model)
    for agent in (base, a1):
        agent.set_interaction_tool(tool)
        agent.insert_task(task)

    base_prompt, base_context, _ = base.prepare_model_input()
    prompt, context, id_map = a1.prepare_model_input()
    assert prompt.split("CONTEXT_JSON:", 1)[0] == base_prompt.split("CONTEXT_JSON:", 1)[0]
    assert base_context.item_profiles[0] == {"item_id": "I1", "title": "Camera"}
    assert context.candidate_ids == [item["item_id"] for item in context.item_profiles]
    assert id_map == {"I1": "I1", "I2": "I2"}
    assert context.item_profiles[0]["categories"] == ["Electronics"]
    assert context.item_profiles[1]["metadata_missing"] is True
    assert context.historical_reviews[0]["rating"] == 5
    assert tool.get_reviews.return_value[0]["stars"] == 5

    assert a1.workflow() == ["I2", "I1"]
    model.assert_called_once()
    model.reset_mock(return_value=True)
    model.return_value = '["I2","I2"]'
    assert a1.workflow() == ["I1", "I2"]
    assert a1.last_run_record.failure_type == "validation_error"
    model.assert_called_once()
