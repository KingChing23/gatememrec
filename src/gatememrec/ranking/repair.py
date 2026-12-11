"""Replay bounded repairs as an offline diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from gatememrec.ranking.contract import (
    RankingParseError, RankingValidationError, parse_model_output, validate_ranking,
)

MAX_EDITS = 2


@dataclass(frozen=True)
class RankingDecision:
    ranking: list[str]
    source: Literal["model", "repaired", "fallback"]
    dropped_unknown_count: int = 0
    dropped_duplicate_count: int = 0
    appended_ids: tuple[str, ...] = ()


def recover_ranking(raw_output: str | None, candidates: list[str]) -> RankingDecision:
    """Keep the first occurrence of known IDs, then append missing IDs in task order."""
    candidates = validate_ranking(candidates, candidates)
    fallback = RankingDecision(candidates, "fallback")
    if raw_output is None:
        return fallback
    try:
        parsed = parse_model_output(raw_output)
    except RankingParseError:
        return fallback
    try:
        return RankingDecision(validate_ranking(parsed, candidates), "model")
    except RankingValidationError:
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            return fallback

    allowed = set(candidates)
    seen = set()
    retained = []
    unknown = duplicate = 0
    for item_id in parsed:
        if item_id not in allowed:
            unknown += 1
        elif item_id in seen:
            duplicate += 1
        else:
            retained.append(item_id)
            seen.add(item_id)

    missing = [item_id for item_id in candidates if item_id not in seen]
    if not retained or unknown + duplicate > MAX_EDITS or len(missing) > MAX_EDITS:
        return fallback
    ranking = validate_ranking(retained + missing, candidates)
    return RankingDecision(ranking, "repaired", unknown, duplicate, tuple(missing))
