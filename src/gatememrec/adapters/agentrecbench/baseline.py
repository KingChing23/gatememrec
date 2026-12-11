"""Clean AgentRecBench recommendation baseline assembled from T04 components."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass

from gatememrec.ranking.contract import (
    RankingParseError,
    RankingValidationError,
    parse_model_output,
    validate_ranking,
)
from gatememrec.ranking.context import (
    ITEM_PROFILE_FIELDS,
    ContextBuildError,
    RecommendationContext,
    build_ranking_prompt,
    collect_recommendation_context,
)
from websocietysimulator.agent import RecommendationAgent
from websocietysimulator.llm import LLMBase


RUN_LOGGER_NAME = "agentrec.clean_base_agent"
RUN_LOG_PREFIX = "clean_agent_run="
RUN_LOGGER = logging.getLogger(RUN_LOGGER_NAME)


@dataclass(frozen=True)
class AgentRunRecord:
    user_id: str | None
    candidate_count: int
    status: str
    fallback_used: bool
    failure_type: str | None
    error_message: str | None
    raw_output: str | None
    model: str
    duration_ms: float


class CleanBaseAgent(RecommendationAgent):
    """Recommendation agent with strict validation and deterministic recovery."""

    candidate_id_encoding = "original"
    baseline_id = "R1"
    item_profile_fields = ITEM_PROFILE_FIELDS

    def __init__(self, llm: LLMBase):
        super().__init__(llm=llm)
        self.last_run_record: AgentRunRecord | None = None

    def _encode_candidates(
        self, context: RecommendationContext
    ) -> tuple[RecommendationContext, dict[str, str]]:
        """Return the model-facing context and a mapping back to real item IDs."""
        return context, {item_id: item_id for item_id in context.candidate_ids}

    def prepare_model_input(self) -> tuple[str, RecommendationContext, dict[str, str]]:
        context = collect_recommendation_context(
            self.interaction_tool, self.task, item_fields=self.item_profile_fields,
        )
        context = self._select_context(context)
        model_context, item_id_by_model_id = self._encode_candidates(context)
        return self._build_prompt(model_context), model_context, item_id_by_model_id

    def _select_context(self, context: RecommendationContext) -> RecommendationContext:
        return context

    def _build_prompt(self, context: RecommendationContext) -> str:
        return build_ranking_prompt(context)

    def _validate_model_ranking(self, parsed_output: object, model_ids: list[str]) -> list[str]:
        return validate_ranking(parsed_output, model_ids)

    def _record_run(
        self,
        *,
        started_at: float,
        candidates: object,
        status: str,
        fallback_used: bool,
        failure_type: str | None,
        error: Exception | None = None,
        raw_output: object = None,
    ) -> None:
        if isinstance(raw_output, str) or raw_output is None:
            logged_raw_output = raw_output
        else:
            logged_raw_output = repr(raw_output)

        user_id = self.task.get("user_id") if isinstance(self.task, dict) else None
        candidate_count = len(candidates) if isinstance(candidates, list) else 0
        record = AgentRunRecord(
            user_id=user_id if isinstance(user_id, str) else None,
            candidate_count=candidate_count,
            status=status,
            fallback_used=fallback_used,
            failure_type=failure_type,
            error_message=str(error) if error is not None else None,
            raw_output=logged_raw_output,
            model=str(getattr(self.llm, "model", type(self.llm).__name__)),
            duration_ms=round((time.perf_counter() - started_at) * 1000, 3),
        )
        self.last_run_record = record
        RUN_LOGGER.info(
            "%s%s",
            RUN_LOG_PREFIX,
            json.dumps(asdict(record), ensure_ascii=False, sort_keys=True),
        )

    def _fallback(
        self,
        *,
        started_at: float,
        candidates: list[str],
        failure_type: str,
        error: Exception,
        raw_output: object = None,
    ) -> list[str]:
        self._record_run(
            started_at=started_at,
            candidates=candidates,
            status="fallback",
            fallback_used=True,
            failure_type=failure_type,
            error=error,
            raw_output=raw_output,
        )
        return list(candidates)

    def workflow(self) -> list[str]:
        started_at = time.perf_counter()
        if not isinstance(self.task, dict):
            error = RankingValidationError("agent task must be a dictionary")
            self._record_run(
                started_at=started_at,
                candidates=[],
                status="failed",
                fallback_used=False,
                failure_type="task_error",
                error=error,
            )
            raise error

        candidate_value = self.task.get("candidate_list")
        try:
            # This validates the task-side candidate contract before any fallback
            # can use the original order.
            candidates = validate_ranking(candidate_value, candidate_value)
        except RankingValidationError as error:
            self._record_run(
                started_at=started_at,
                candidates=candidate_value,
                status="failed",
                fallback_used=False,
                failure_type="task_error",
                error=error,
            )
            raise

        try:
            prompt, model_context, item_id_by_model_id = self.prepare_model_input()
        except (ContextBuildError, TypeError, ValueError) as error:
            return self._fallback(
                started_at=started_at,
                candidates=candidates,
                failure_type="context_error",
                error=error,
            )

        try:
            raw_output = self.llm(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=1000,
            )
        except Exception as error:
            return self._fallback(
                started_at=started_at,
                candidates=candidates,
                failure_type="model_error",
                error=error,
            )

        try:
            parsed_output = parse_model_output(raw_output)
        except RankingParseError as error:
            return self._fallback(
                started_at=started_at,
                candidates=candidates,
                failure_type="parse_error",
                error=error,
                raw_output=raw_output,
            )

        try:
            model_ranking = self._validate_model_ranking(parsed_output, model_context.candidate_ids)
            ranking = [item_id_by_model_id[model_id] for model_id in model_ranking]
        except RankingValidationError as error:
            return self._fallback(
                started_at=started_at,
                candidates=candidates,
                failure_type="validation_error",
                error=error,
                raw_output=raw_output,
            )

        self._record_run(
            started_at=started_at,
            candidates=candidates,
            status="success",
            fallback_used=False,
            failure_type=None,
            raw_output=raw_output,
        )
        return ranking
