"""Contract tests for safe recommendation-output handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from gatememrec.ranking.contract import (
    RankingParseError,
    RankingValidationError,
    parse_model_output,
    validate_ranking,
)


CANDIDATES = ["I1", "I2", "I3"]


def test_valid_ranking_round_trip() -> None:
    parsed = parse_model_output('["I2", "I1", "I3"]')

    ranking = validate_ranking(parsed, CANDIDATES)

    assert ranking == ["I2", "I1", "I3"]
    assert ranking is not parsed


@pytest.mark.parametrize(
    "raw_output",
    [
        "not JSON",
        'The answer is ["I2", "I1", "I3"]',
        '["I2", "I1", "I3"',
    ],
)
def test_parser_rejects_non_json_text(raw_output: str) -> None:
    with pytest.raises(RankingParseError):
        parse_model_output(raw_output)


def test_parser_rejects_non_string_input() -> None:
    with pytest.raises(RankingParseError):
        parse_model_output(["I2", "I1", "I3"])  # type: ignore[arg-type]


def test_parser_never_executes_model_text(tmp_path: Path) -> None:
    marker = tmp_path / "eval_was_executed.txt"
    payload = (
        '__import__("pathlib").Path('
        f"{str(marker)!r}"
        ').write_text("executed")'
    )

    with pytest.raises(RankingParseError):
        parse_model_output(payload)

    assert not marker.exists()


@pytest.mark.parametrize(
    "raw_output",
    [
        '"I2"',
        "123",
        '{"ranking": ["I2", "I1", "I3"]}',
        "null",
    ],
)
def test_valid_json_scalar_or_object_fails_validation(raw_output: str) -> None:
    parsed = parse_model_output(raw_output)

    with pytest.raises(RankingValidationError, match="list"):
        validate_ranking(parsed, CANDIDATES)


@pytest.mark.parametrize(
    "prediction",
    [
        ["I2", "I2", "I1"],
        ["OUTSIDE", "I2", "I1"],
        ["I2", "I1"],
        ["I2", "I1", "I3", "I4"],
        ["I2", 1, "I3"],
    ],
)
def test_invalid_ranking_is_rejected(prediction: object) -> None:
    with pytest.raises(RankingValidationError):
        validate_ranking(prediction, CANDIDATES)


def test_duplicate_candidates_are_rejected() -> None:
    with pytest.raises(RankingValidationError, match="candidates"):
        validate_ranking(["I1", "I2", "I2"], ["I1", "I2", "I2"])
