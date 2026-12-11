"""End-to-end tests for CleanBaseAgent through the official Simulator."""

from __future__ import annotations

import importlib
import json
import logging
from typing import Any

import pytest

from gatememrec.ranking.contract import RankingValidationError
from gatememrec.adapters.agentrecbench.baseline import (
    RUN_LOGGER_NAME,
    RUN_LOG_PREFIX,
    CleanBaseAgent,
)
from websocietysimulator.llm import LLMBase
from websocietysimulator.tasks import RecommendationTask


class NoOpSimulationEvaluator:
    def __init__(self, device: str = "auto") -> None:
        self.device = device


class MockLLM(LLMBase):
    def __init__(self, response: str | None = None, error: Exception | None = None):
        super().__init__(model="mock-model")
        self.response = response
        self.error = error
        self.calls: list[list[dict[str, str]]] = []

    def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


class FakeInteractionTool:
    def __init__(self, mismatched_item: bool = False) -> None:
        self.mismatched_item = mismatched_item

    def get_user(self, *, user_id: str) -> dict[str, Any]:
        return {"user_id": user_id, "profile": "likes cameras"}

    def get_item(self, *, item_id: str) -> dict[str, Any]:
        returned_id = "WRONG" if self.mismatched_item and item_id == "I1" else item_id
        return {"item_id": returned_id, "title": f"Title {item_id}"}

    def get_reviews(self, *, user_id: str) -> list[dict[str, Any]]:
        return [{"review_id": "R1", "user_id": user_id, "text": "great"}]


def make_task(candidates: list[str] | None = None) -> RecommendationTask:
    return RecommendationTask(
        user_id="U1",
        candidate_category="product",
        candidate_list=candidates or ["I1", "I2", "I3"],
        loc=[-1, -1],
    )


def make_simulator(monkeypatch, llm: MockLLM, tool=None):
    simulator_module = importlib.import_module("websocietysimulator.simulator")
    monkeypatch.setattr(
        simulator_module,
        "SimulationEvaluator",
        NoOpSimulationEvaluator,
    )
    simulator = simulator_module.Simulator(data_dir=None, device="cpu")
    simulator.set_agent(CleanBaseAgent)
    simulator.set_llm(llm)
    simulator.set_interaction_tool(tool or FakeInteractionTool())
    simulator.tasks = [make_task()]
    simulator.groundtruth_data = [{"ground truth": "I2"}]
    simulator.sim_number = 0
    simulator.real_number = 1
    return simulator


def get_run_record(caplog) -> dict[str, Any]:
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == RUN_LOGGER_NAME
        and record.getMessage().startswith(RUN_LOG_PREFIX)
    ]
    assert len(messages) == 1
    return json.loads(messages[0][len(RUN_LOG_PREFIX):])


def run_and_evaluate(simulator, caplog):
    with caplog.at_level(logging.INFO, logger=RUN_LOGGER_NAME):
        outputs = simulator.run_simulation(enable_threading=False)
    metrics, errors = simulator.evaluate()
    return outputs, metrics["metrics"], errors, get_run_record(caplog)


def test_success_path_through_official_simulator(monkeypatch, caplog) -> None:
    llm = MockLLM(response='["I2", "I1", "I3"]')
    simulator = make_simulator(monkeypatch, llm)

    outputs, metrics, errors, record = run_and_evaluate(simulator, caplog)

    assert outputs[0]["output"] == ["I2", "I1", "I3"]
    assert metrics["top_1_hit_rate"] == 1.0
    assert metrics["top_3_hit_rate"] == 1.0
    assert metrics["top_5_hit_rate"] == 1.0
    assert errors == []
    assert len(llm.calls) == 1
    assert "CONTEXT_JSON" in llm.calls[0][0]["content"]
    assert record["status"] == "success"
    assert record["fallback_used"] is False
    assert record["failure_type"] is None
    assert record["raw_output"] == '["I2", "I1", "I3"]'


@pytest.mark.parametrize(
    ("response", "failure_type"),
    [
        ("not JSON", "parse_error"),
        ('["OUTSIDE", "I2", "I1"]', "validation_error"),
    ],
)
def test_bad_model_output_uses_legal_fallback(
    monkeypatch,
    caplog,
    response: str,
    failure_type: str,
) -> None:
    simulator = make_simulator(monkeypatch, MockLLM(response=response))

    outputs, metrics, errors, record = run_and_evaluate(simulator, caplog)

    assert outputs[0]["output"] == ["I1", "I2", "I3"]
    assert metrics["top_1_hit_rate"] == 0.0
    assert metrics["top_3_hit_rate"] == 1.0
    assert metrics["top_5_hit_rate"] == 1.0
    assert errors == []
    assert record["status"] == "fallback"
    assert record["fallback_used"] is True
    assert record["failure_type"] == failure_type
    assert record["raw_output"] == response


def test_llm_exception_does_not_abort_serial_simulator(monkeypatch, caplog) -> None:
    simulator = make_simulator(
        monkeypatch,
        MockLLM(error=RuntimeError("mock API failure")),
    )

    outputs, metrics, errors, record = run_and_evaluate(simulator, caplog)

    assert outputs[0]["output"] == ["I1", "I2", "I3"]
    assert metrics["top_1_hit_rate"] == 0.0
    assert errors == []
    assert record["failure_type"] == "model_error"
    assert record["error_message"] == "mock API failure"
    assert record["raw_output"] is None


def test_context_error_uses_fallback_without_calling_llm(monkeypatch, caplog) -> None:
    llm = MockLLM(response='["I2", "I1", "I3"]')
    simulator = make_simulator(
        monkeypatch,
        llm,
        tool=FakeInteractionTool(mismatched_item=True),
    )

    outputs, _, _, record = run_and_evaluate(simulator, caplog)

    assert outputs[0]["output"] == ["I1", "I2", "I3"]
    assert llm.calls == []
    assert record["failure_type"] == "context_error"


def test_invalid_task_candidates_are_not_used_as_fallback(caplog) -> None:
    llm = MockLLM(response='["I1", "I2", "I2"]')
    agent = CleanBaseAgent(llm=llm)
    agent.set_interaction_tool(FakeInteractionTool())
    agent.insert_task(make_task(["I1", "I2", "I2"]))

    with caplog.at_level(logging.INFO, logger=RUN_LOGGER_NAME):
        with pytest.raises(RankingValidationError, match="candidates"):
            agent.workflow()

    assert llm.calls == []
    assert agent.last_run_record is not None
    assert agent.last_run_record.status == "failed"
    assert agent.last_run_record.fallback_used is False
    assert agent.last_run_record.failure_type == "task_error"
