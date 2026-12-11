"""Validate frozen completions, then evaluate the selected paired tasks."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from gatememrec.ranking.contract import validate_ranking
from gatememrec.benchmark.artifacts import _sha256
from gatememrec.benchmark.metrics import KS, _ranking_metrics
from gatememrec.benchmark.preflight import ARMS
from gatememrec.benchmark.generate import PreparedPrompt, _writer_lock, prepare_replay, prepare_smoke, read_response, save_json
from websocietysimulator.tools.evaluation_tool import RecommendationEvaluator


class SavedCompletion:
    """Return the frozen model text through the normal Agent workflow."""

    def __init__(self, entry: PreparedPrompt, model: str, raw: str, temperature: float) -> None:
        self.model = model
        self.entry = entry
        self.raw = raw
        self.temperature = temperature
        self.calls = 0

    def __call__(self, messages, *, temperature, max_tokens):
        self.calls += 1
        if messages != [{"role": "user", "content": self.entry.prompt}] or temperature != self.temperature:
            raise ValueError("replayed workflow generated a different request")
        return self.raw


def materialize_predictions(bundle: Path, preflight_path: Path, run: Path) -> tuple[dict, dict]:
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("scope") == "full":
        tool, prepared, plan, preflight = prepare_replay(bundle / "inference", preflight_path, all_tasks=True)
    else:
        tool, prepared, plan, preflight = prepare_smoke(bundle / "inference", preflight_path)
    expected_arms = [
        {"task_key": entry.request.key, "arm": entry.arm, "prompt_sha256": entry.sha256}
        for entry in prepared
    ]
    if (
        manifest["arms"] != expected_arms or manifest["preflight_sha256"] != _sha256(preflight_path)
        or manifest["plan_sha256"] != preflight["plan_sha256"]
        or manifest["inference_files_sha256"] != preflight["inference_files_sha256"]
        or any(preflight.get(key) != value for key, value in manifest["backend"].items())
        or manifest["model"] != plan["model"] or manifest["temperature"] != plan["temperature"]
        or manifest["max_new_tokens"] != plan["max_new_tokens"]
    ):
        raise ValueError("run is different from the frozen plan")

    responses = {}
    reused = manifest.get("reused_responses_sha256", {})
    for entry in prepared:
        if entry.sha256 not in responses:
            path = run / "responses" / f"{entry.sha256}.json"
            if entry.sha256 in reused and _sha256(path) != reused[entry.sha256]:
                raise ValueError(f"reused response changed: {path}")
            responses[entry.sha256] = read_response(path, entry, plan["max_new_tokens"])
    predictions = []
    for entry in prepared:
        response = responses[entry.sha256]
        llm = SavedCompletion(entry, manifest["model"], response["raw_output"], manifest["temperature"])
        agent = ARMS[entry.arm](llm)
        agent.set_interaction_tool(tool)
        agent.insert_task(entry.request.task)
        candidates = entry.request.task.candidate_list
        ranking = validate_ranking(agent.workflow(), candidates)
        record = agent.last_run_record
        if (
            llm.calls != 1 or record is None or record.raw_output != response["raw_output"]
            or record.failure_type not in (None, "parse_error", "validation_error")
            or (record.fallback_used and ranking != candidates)
        ):
            raise RuntimeError(f"{entry.request.key} {entry.arm}: unexpected replay outcome")
        predictions.append({
            "task_key": entry.request.key,
            "scenario": entry.request.scenario,
            "arm": entry.arm,
            "candidate_ids": candidates,
            "ranking": ranking,
            "final_ranking_source": "fallback" if record.fallback_used else "model",
            "failure_type": record.failure_type,
            "error_message": record.error_message,
            "response_file": f"responses/{entry.sha256}.json",
            "prompt_sha256": entry.sha256,
            "call": response["call"],
        })
    artifact = {
        "run_manifest_sha256": _sha256(run / "run_manifest.json"),
        "responses_sha256": {
            digest: _sha256(run / "responses" / f"{digest}.json") for digest in sorted(responses)
        },
        "predictions": predictions,
    }
    if manifest.get("scope") == "full":
        artifact["scope"] = "full"
        artifact["reused_prompt_hashes"] = sorted(reused)
    save_json(run / "predictions.json", artifact)
    return artifact, plan


def ndcg_at_5(rank: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank <= 5 else 0.0


def scores(rows: list[dict]) -> dict:
    metrics = _ranking_metrics(rows, "rank")
    metrics["ndcg_at_5"] = fmean(ndcg_at_5(row["rank"]) for row in rows) if rows else None
    return metrics


def summarize(rows: list[dict]) -> dict:
    groups = {
        source: scores([row for row in rows if row["final_ranking_source"] == source])
        for source in ("model", "fallback")
    }
    overall = scores(rows)
    official = RecommendationEvaluator().calculate_hr_at_n(
        [row["target"] for row in rows], [row["ranking"] for row in rows], 0,
    )
    for k in KS:
        if getattr(official, f"top_{k}_hits") != overall["hit_counts"][f"hit_at_{k}"]:
            raise RuntimeError(f"offline ranking differs from official evaluator at K={k}")
    calls = [row["call"] for row in rows]
    return {
        **overall, "by_source": groups, "raw_model_pass_rate": groups["model"]["task_count"] / len(rows),
        "legal_final_output_rate": 1.0,
        "failure_counts": dict(Counter(row["failure_type"] for row in rows if row["failure_type"])),
        "input_tokens": sum(call["input_tokens"] for call in calls),
        "output_tokens": sum(call["output_tokens"] for call in calls),
        "mean_model_latency_ms": fmean(call["duration_ms"] for call in calls),
        "api_cost_usd": 0.0,
    }


def paired_intervals(
    pairs: list[tuple[dict, dict]], *, seed: int, samples: int, confidence_level: float,
) -> dict:
    """Sample the same task pairs within each scenario, retaining scenario counts."""
    names = (*[f"hr_at_{k}" for k in KS], "ndcg_at_5")
    strata = defaultdict(list)
    for old, new in pairs:
        if old["task_key"] != new["task_key"] or old["scenario"] != new["scenario"]:
            raise ValueError("paired rows need identical task keys and scenarios")
        before, after = old["rank"], new["rank"]
        delta = (*[(after <= k) - (before <= k) for k in KS], ndcg_at_5(after) - ndcg_at_5(before))
        strata[old["scenario"]].append(delta)
    rng = random.Random(seed)
    draws = [[] for _ in names]
    for _ in range(samples):
        sample = [delta for stratum in strata.values() for delta in rng.choices(stratum, k=len(stratum))]
        for history, values in zip(draws, zip(*sample), strict=True):
            history.append(fmean(values))
    alpha = (1 - confidence_level) / 2
    observed = zip(*(entry for stratum in strata.values() for entry in stratum))
    report = {}
    for name, history, values in zip(names, draws, observed, strict=True):
        history.sort()
        report[name] = {
            "delta": fmean(values),
            "interval": [history[int((samples - 1) * p)] for p in (alpha, 1 - alpha)],
        }
    return report


def evaluate(bundle: Path, run: Path, artifact: dict, plan: dict) -> dict:
    # The judgment file is accessed only after label-free predictions are committed.
    judgments_path = bundle / "evaluation" / "judgments.jsonl"
    bundle_manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    judgment_hash = _sha256(judgments_path)
    if judgment_hash != bundle_manifest["files_sha256"]["evaluation/judgments.jsonl"]:
        raise ValueError("judgments differ from the frozen bundle")
    judgments = {}
    for line in judgments_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["task_key"] in judgments:
            raise ValueError("duplicate judgment")
        judgments[row["task_key"]] = row["relevant_item_id"]

    rows = []
    for entry in artifact["predictions"]:
        target = judgments[entry["task_key"]]
        rows.append({
            **entry,
            "target": target,
            "rank": entry["ranking"].index(target) + 1,
            "original_order_rank": entry["candidate_ids"].index(target) + 1,
        })
    by_arm = {
        arm: {entry["task_key"]: entry for entry in rows if entry["arm"] == arm}
        for arm in plan["ranking_arms"]
    }
    scenarios = tuple(dict.fromkeys(entry["scenario"] for entry in rows))
    arms = {}
    for arm, by_task in by_arm.items():
        results = list(by_task.values())
        arms[arm] = {
            "pooled": summarize(results),
            "scenarios": {
                scenario: summarize([row for row in results if row["scenario"] == scenario])
                for scenario in scenarios
            },
        }

    comparisons = []
    for before, after, change in plan["ranking_contrasts"]:
        if by_arm[before].keys() != by_arm[after].keys():
            raise ValueError("contrast missing a paired task")
        pairs = [(entry, by_arm[after][key]) for key, entry in by_arm[before].items()]
        scope = {
            "pooled": pairs,
            **{scenario: [pair for pair in pairs if pair[0]["scenario"] == scenario] for scenario in scenarios},
        }
        params = plan["paired_bootstrap"]
        comparisons.append({
            "before": before, "after": after, "change": change,
            "changed_prompt_count": sum(old["prompt_sha256"] != new["prompt_sha256"] for old, new in pairs),
            "source_transitions": dict(Counter(
                f"{old['final_ranking_source']}_to_{new['final_ranking_source']}" for old, new in pairs
            )),
            "both_model_count": sum(old["final_ranking_source"] == new["final_ranking_source"] == "model" for old, new in pairs),
            "paired_intervals": {
                name: paired_intervals(result, seed=params["seed"], samples=params["samples"], confidence_level=params["confidence_level"])
                for name, result in scope.items()
            },
        })
    unique = {entry["prompt_sha256"]: entry["call"] for entry in rows}
    reused = set(artifact.get("reused_prompt_hashes", ()))
    new = [call for digest, call in unique.items() if digest not in reused]
    return {
        "scope": (
            "sixty-task paired experiment on Amazon target-event-time replay"
            if artifact.get("scope") == "full" else "six-task paired smoke on Amazon target-event-time replay"
        ),
        "predictions_sha256": _sha256(run / "predictions.json"),
        "judgments_sha256": judgment_hash,
        "run_manifest_sha256": artifact["run_manifest_sha256"],
        "rows": rows,
        "arms": arms,
        "contrasts": comparisons,
        "original_candidate_order": scores([
            {"rank": row["original_order_rank"]} for row in by_arm[plan["ranking_arms"][0]].values()
        ]),
        "unique_generation": {
            "model_calls": len(unique),
            "reused_model_calls": len(reused),
            "new_model_calls": len(new),
            "new_model_latency_ms": sum(call["duration_ms"] for call in new),
            "input_tokens": sum(call["input_tokens"] for call in unique.values()),
            "output_tokens": sum(call["output_tokens"] for call in unique.values()),
            "total_model_latency_ms": sum(call["duration_ms"] for call in unique.values()),
            "api_cost_usd": 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "preflight", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    bundle, run = args.bundle.resolve(strict=True), args.run_dir.resolve(strict=True)
    with _writer_lock(run / "writer.lock"):
        artifact, plan = materialize_predictions(bundle, args.preflight.resolve(strict=True), run)
        report = evaluate(bundle, run, artifact, plan)
        save_json(run / "score_report.json", report)
    print(json.dumps({
        "unique_generation": report["unique_generation"],
        "pooled": {arm: arm_data["pooled"] for arm, arm_data in report["arms"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
