"""Safe parsing and validation for AgentRecBench recommendation rankings."""

from __future__ import annotations

import json
from collections import Counter


class RankingParseError(ValueError):
    """The model response is not syntactically valid JSON text."""


class RankingValidationError(ValueError):
    """The parsed value is not a complete permutation of the candidates."""


def parse_model_output(raw_output: str) -> object:
    """Parse model text without executing it."""
    if not isinstance(raw_output, str):
        raise RankingParseError("raw model output must be a string")

    try:
        return json.loads(raw_output)
    except json.JSONDecodeError as error:
        raise RankingParseError(
            f"model output is not valid JSON: {error.msg}"
        ) from error


def validate_ranking(
    parsed_output: object,
    candidates: list[str],
) -> list[str]:
    """Return a validated ranking, or raise RankingValidationError."""
    if not isinstance(candidates, list):
        raise RankingValidationError("candidates must be a list")
    if not all(isinstance(item, str) for item in candidates):
        raise RankingValidationError("all candidates must be strings")
    if len(set(candidates)) != len(candidates):
        raise RankingValidationError("candidates must contain unique item IDs")

    if not isinstance(parsed_output, list):
        raise RankingValidationError("parsed model output must be a list")
    if not all(isinstance(item, str) for item in parsed_output):
        raise RankingValidationError("all predicted item IDs must be strings")

    expected = Counter(candidates)
    actual = Counter(parsed_output)
    if actual != expected:
        missing = list((expected - actual).elements())
        unexpected = list((actual - expected).elements())
        raise RankingValidationError(
            "prediction must be a complete permutation of candidates; "
            f"missing={missing}, unexpected={unexpected}"
        )

    return list(parsed_output)
