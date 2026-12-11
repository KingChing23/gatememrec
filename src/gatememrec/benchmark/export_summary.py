"""Project an archived evaluation into the fields displayed by the public demo."""

import argparse
import json
from pathlib import Path

from gatememrec.benchmark.artifacts import _sha256, _write_json


ROW_FIELDS = ("task_key", "scenario", "arm", "rank", "final_ranking_source", "failure_type")
METRIC_FIELDS = ("task_count", "hit_counts", "hit_rates", "ndcg_at_5")


def public_metrics(metrics: dict) -> dict:
    return {
        **{key: metrics[key] for key in METRIC_FIELDS},
        "by_source": {
            source: {key: group[key] for key in METRIC_FIELDS}
            for source, group in metrics["by_source"].items()
        },
    }


def export_summary(run_dir: Path) -> dict:
    report_path = run_dir / "score_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["scope"] != "full" or _sha256(manifest_path) != report["run_manifest_sha256"]:
        raise ValueError("expected a matching full experiment report and manifest")
    return {
        "schema_version": 1,
        "model": manifest["model"],
        "source_score_sha256": _sha256(report_path),
        "rows": [{field: row[field] for field in ROW_FIELDS} for row in report["rows"]],
        "arms": {
            arm: {
                "pooled": public_metrics(result["pooled"]),
                "scenarios": {scope: public_metrics(group) for scope, group in result["scenarios"].items()},
            }
            for arm, result in report["arms"].items()
        },
        "contrasts": report["contrasts"],
        "original_candidate_order": report["original_candidate_order"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _write_json(args.output, export_summary(args.run_dir))


if __name__ == "__main__":
    main()
