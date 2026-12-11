"""Prepare controlled memory replay and read the completed ranking experiment."""

from __future__ import annotations

import json
import os
import re
from hashlib import sha256
from math import log2
from pathlib import Path

from gatememrec.ranking.contract import validate_ranking
from gatememrec.memory.temporal import ReviewSnapshot, select_review_snapshot
from gatememrec.memory.versions import MemoryVersionStore


ROOT = Path(__file__).resolve().parents[2]
PUBLIC_RESULTS = ROOT / "experiments/amazon60/results/ranking_summary.json"
WINDOW_DAYS = 30
ARMS = ("R1", "A1", "A1-as-of", "A2", "A3")
SCENARIOS = {"classic": "经典推荐", "short_term": "短期兴趣", "user_cold_start": "用户冷启动"}


def memory_checkpoint(
    snapshot: ReviewSnapshot, categories: dict[str, tuple[str, ...]], visible_count: int,
) -> MemoryVersionStore:
    # Show chronological prefixes, keeping the two seed reviews in the older layer.
    reviews = snapshot.reviews
    if not 0 <= visible_count <= len(reviews) - 2:
        raise ValueError("visible_count is outside the controlled timeline")
    next_index = visible_count + 2
    cutoff = reviews[next_index]["timestamp_ms"] if next_index < len(reviews) else snapshot.as_of_ms
    return MemoryVersionStore(
        select_review_snapshot(reviews, as_of_ms=cutoff), categories, window_days=WINDOW_DAYS,
    )


def archive_paths() -> tuple[Path, Path]:
    run_dir = Path(os.environ.get("GATEMEMREC_RUN_DIR", ROOT / "runs/amazon60-original"))
    bundle = Path(os.environ.get("GATEMEMREC_BUNDLE_DIR", ROOT / "data/local/amazon60/bundle"))
    return run_dir, bundle / "inference/item.json"


def load_public_rankings(path: Path = PUBLIC_RESULTS) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["schema_version"] != 1:
        raise ValueError("不支持此实验汇总版本")
    tasks = {}
    for row in report["rows"]:
        tasks.setdefault(row["task_key"], {})[row["arm"]] = row
    return {"tasks": tasks, "report": report, "model": report["model"]}


def load_rankings(run_dir: Path, items_path: Path) -> tuple[dict, dict]:
    report = json.loads((run_dir / "score_report.json").read_text(encoding="utf-8"))
    manifest_bytes = (run_dir / "run_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["scope"] != "full" or sha256(manifest_bytes).hexdigest() != report["run_manifest_sha256"]:
        raise ValueError("实验报告与完整运行清单不匹配")

    tasks = {}
    for row in report["rows"]:
        if row["scenario"] not in SCENARIOS:
            raise ValueError(f"未知场景 {row['scenario']}")
        by_arm = tasks.setdefault(row["task_key"], {})
        candidates = row["candidate_ids"]
        ranking = validate_ranking(row["ranking"], candidates)
        if row["arm"] in by_arm or not (
            len(candidates) == 20 and ranking.index(row["target"]) + 1 == row["rank"]
        ):
            raise ValueError(f"排名记录无效 {row['task_key']} {row['arm']}")
        if by_arm:
            first = next(iter(by_arm.values()))
            if any(row[key] != first[key] for key in ("candidate_ids", "target", "scenario")):
                raise ValueError(f"各组的评测输入不一致 {row['task_key']}")
        by_arm[row["arm"]] = row

    expected_tasks = {f"{scenario}/task_{i}" for scenario in SCENARIOS for i in range(20)}
    if tasks.keys() != expected_tasks or any(by_arm.keys() != set(ARMS) for by_arm in tasks.values()):
        raise ValueError("报告缺少预期任务或实验组")

    items = {}
    with items_path.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            items[item["item_id"]] = item
    return {"tasks": tasks, "report": report, "model": manifest["model"]}, items


def archived_completion(run_dir: Path, row: dict) -> str:
    digest = row["prompt_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("无效的请求指纹")
    path = run_dir / "responses" / f"{digest}.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    if response["call"] != row["call"]:
        raise ValueError("模型响应与评测记录不匹配")
    return response["raw_output"]


def task_metrics(rank: int) -> dict[str, str]:
    return {
        "Hit@1": str(int(rank <= 1)),
        "Hit@3": str(int(rank <= 3)),
        "Hit@5": str(int(rank <= 5)),
        "NDCG@5": f"{(1 / log2(rank + 1) if rank <= 5 else 0.0):.3f}",
    }
