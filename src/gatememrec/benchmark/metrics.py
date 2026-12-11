"""Ranking summaries shared by the T10 evaluation and diagnostics."""

from typing import Any

KS = (1, 3, 5)


def _ranking_metrics(rows: list[dict[str, Any]], rank_field: str) -> dict[str, Any]:
    counts = {f"hit_at_{k}": sum(row[rank_field] <= k for row in rows) for k in KS}
    return {
        "task_count": len(rows),
        "hit_counts": counts,
        "hit_rates": {
            f"hr_at_{k}": counts[f"hit_at_{k}"] / len(rows) if rows else None for k in KS
        },
    }
