"""Local Streamlit demo for GateMemRec."""

from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from gatememrec.memory.temporal import DAY_MS
from gatememrec.examples.controlled_memory import example_snapshot
from gatememrec.memory.versions import EvidenceWithdrawal
from gatememrec.demo_data import (
    ARMS, SCENARIOS, WINDOW_DAYS, archive_paths, archived_completion,
    load_public_rankings, load_rankings, memory_checkpoint, task_metrics,
)


DIRECTIONS = {"positive": "正向", "negative": "负向", None: "尚未建立"}
CATEGORIES = {"Cameras": "相机", "Keyboards": "键盘"}
REASONS = {
    "support_threshold_reached": "达到写入阈值",
    "conflict_needs_more_support": "反转证据不足",
    "new_preference_needs_more_support": "新偏好证据不足",
    "confirms_current_direction": "与当前长期方向一致",
    "missing_or_replayed_review_id": "评论 ID 缺失或已处理",
    "missing_direction_or_category": "缺少可用的方向或分类",
}
ARM_NAMES = {
    "R1": "直接排序", "A1": "字段清洗", "A1-as-of": "时间快照",
    "A2": "分层记忆", "A3": "分层记忆 + 写入门控",
}


def show_memory() -> None:
    st.subheader("偏好变化与证据撤回")
    st.caption("受控评论回放 · 拖动进度逐条加入新评论，观察长期偏好何时更新。")
    snapshot, categories = example_snapshot()
    total = len(snapshot.reviews) - 2
    count = st.slider("已观察到的新评论", 0, total, value=0, key="visible_count")
    store = memory_checkpoint(snapshot, categories, count)
    original_branch = store.active_ids
    controls = st.columns([2, 3])
    withdrawn = None
    if controls[0].toggle("撤回反转证据 reverse_2", disabled=count < total, key="withdrawal") and count == total:
        timing = controls[1].radio("撤回何时可见", ("预测前一天", "恰好在预测时点"), horizontal=True, key="withdrawal_timing")
        observed = snapshot.as_of_ms - (DAY_MS if timing == "预测前一天" else 0)
        record = store.withdraw(EvidenceWithdrawal("reverse_2", observed))
        if record.outcome == "applied":
            withdrawn = record.withdrawal.review_id
            old = " → ".join(f"v{i}" for i in original_branch)
            new = " → ".join(f"v{i}" for i in store.active_ids)
            st.success(f"活动分支从 {old} 变为 {new}。从 v{record.checkpoint_id} 重放剩余证据。")
        else:
            st.info("撤回恰好发生在预测时点。当前预测仅使用严格早于该时点的事件。")
    elif count < total:
        controls[1].caption(f"回放完 {total} 条新评论后，可以撤回一条相机证据。")

    profile = {preference.category_path[-1]: preference.polarity for preference in store.head.profile}
    camera, keyboard, version = st.columns(3)
    camera.metric("相机长期偏好", DIRECTIONS[profile.get("Cameras")], border=True)
    keyboard.metric("键盘长期偏好", DIRECTIONS[profile.get("Keyboards")], border=True)
    version.metric("活动版本", f"v{store.head.version_id}", border=True)

    st.markdown("#### 评论与门控决策")
    cutoff = store.active_snapshot.as_of_ms
    cutoff_utc = datetime.fromtimestamp(cutoff / 1000, tz=timezone.utc)
    st.caption(f"预测时点 {cutoff_utc:%Y-%m-%d %H:%M} UTC · 近期窗口 {WINDOW_DAYS} 天 · 同一商品最多一票")
    st.caption("建立新偏好需要 2 分，反转需要 3 分。")
    selected = snapshot.reviews[:count + 2]
    decisions = {decision.source_review_id: decision for decision in store.replay.decisions}
    evidence = []
    for row in selected:
        decision = decisions.get(row["review_id"])
        timestamp = datetime.fromtimestamp(row["timestamp_ms"] / 1000, tz=timezone.utc)
        status = "已撤回" if row["review_id"] == withdrawn else (
            "短期证据" if row["timestamp_ms"] >= cutoff - WINDOW_DAYS * DAY_MS else "长期种子"
        )
        evidence.append({
            "评论 ID": row["review_id"], "商品 ID": row["item_id"], "日期 UTC": timestamp.date().isoformat(),
            "星级": row["rating"], "当前用途": status, "决策": decision.action if decision else "—",
            "支持 / 阈值": f"{decision.support_weight:g} / {decision.required_weight:g}"
            if decision and decision.required_weight else "—",
            "原因": REASONS[decision.reason] if decision else "—",
        })
    st.dataframe(evidence, hide_index=True, width="stretch")

    st.markdown("#### 版本与引用证据")
    versions = []
    for entry in store.versions:
        evidence_refs = [
            f"{CATEGORIES[preference.category_path[-1]]} {DIRECTIONS[preference.polarity]}"
            f" · {', '.join(review.review_id for review in preference.evidence)}"
            for preference in entry.profile
        ]
        versions.append({
            "版本": f"v{entry.version_id}",
            "父版本": "—" if entry.parent_version_id is None else f"v{entry.parent_version_id}",
            "触发评论": entry.trigger_review_id or "初始快照",
            "状态": "活动" if entry.version_id in store.active_ids else "历史存档",
            "偏好与引用证据": " | ".join(evidence_refs) or "—",
        })
    st.dataframe(versions, hide_index=True, width="stretch")


def show_arm(row: dict, items: dict, run_dir: Path | None) -> None:
    arm = row["arm"]
    st.markdown(f"#### {arm} · {ARM_NAMES[arm]}")
    if row["final_ranking_source"] == "model":
        st.badge("采用模型排序", color="green")
    else:
        st.badge("回退到候选顺序", color="orange")
    rank, ndcg = st.columns(2)
    scores = task_metrics(row["rank"])
    rank.metric("正确商品名次", f"第 {row['rank']} 名", border=True)
    ndcg.metric("NDCG@5", scores["NDCG@5"], border=True)
    st.caption(f"Hit@1  {scores['Hit@1']}　·　Hit@3  {scores['Hit@3']}　·　Hit@5  {scores['Hit@5']}")

    if run_dir is None:
        if row["failure_type"]:
            st.text(f"失败类型 {row['failure_type']}")
        return

    rankings = []
    for position, item_id in enumerate(row["ranking"], start=1):
        item = items.get(item_id, {})
        rankings.append({
            "名次": position, "目标": "是" if item_id == row["target"] else "",
            "商品 ID": item_id, "商品标题": item.get("title") or "—",
            "分类": " › ".join(item.get("categories") or ()) or "—",
        })
    st.dataframe(rankings, hide_index=True, width="stretch", height=285,
                 column_config={"商品标题": st.column_config.TextColumn(width="large")})
    with st.expander("原始模型响应与校验结果"):
        if row["failure_type"]:
            st.text(f"失败类型 {row['failure_type']}")
            st.code(row["error_message"], language=None, wrap_lines=True)
        else:
            st.caption("原始响应通过候选排列校验。")
        try:
            st.code(archived_completion(run_dir, row), language=None, wrap_lines=True)
        except (OSError, KeyError, ValueError) as error:
            st.warning(f"原始响应不可用。{error}")


@st.cache_data(show_spinner=False)
def load_saved_results(run_dir: Path, items_path: Path) -> tuple[dict, dict]:
    return load_rankings(run_dir, items_path)


@st.cache_data(show_spinner=False)
def load_display_results() -> dict:
    return load_public_rankings()


def show_rankings() -> None:
    st.subheader("同一任务的排序对照")
    st.caption("已归档的 Amazon 时间回放实验 · 3 个场景各 20 题 · 每题 20 个候选")
    try:
        data = load_display_results()
    except (OSError, KeyError, ValueError) as error:
        st.error(f"无法读取实验汇总。{error}")
        return

    items = {}
    detail_dir = None
    run_dir, items_path = archive_paths()
    if (run_dir / "score_report.json").is_file() and items_path.is_file():
        if st.toggle("查看本地候选与原始响应", key="local_archive"):
            try:
                data, items = load_saved_results(run_dir, items_path)
                detail_dir = run_dir
            except (OSError, KeyError, ValueError) as error:
                st.warning(f"无法读取本地归档。{error}")

    scene, task, left, right = st.columns(4)
    scenario = scene.selectbox("场景", tuple(SCENARIOS), index=2, format_func=SCENARIOS.__getitem__, key="scenario")
    task_index = task.selectbox(
        "任务", range(20), index=7 if scenario == "user_cold_start" else 0,
        format_func=lambda i: f"task_{i}", key=f"task_index_{scenario}",
    )
    before = left.selectbox("对照组", ARMS, index=3, key="before_arm")
    after = right.selectbox("比较组", ARMS, index=4, key="after_arm")
    rows = data["tasks"][f"{scenario}/task_{task_index}"]
    if detail_dir is not None:
        st.caption(f"目标商品 `{rows[before]['target']}` · 原候选顺序第 {rows[before]['original_order_rank']} 名")
    for column, arm in zip(st.columns(2), (before, after), strict=True):
        with column:
            show_arm(rows[arm], items, detail_dir)

    st.markdown("#### 实验汇总")
    report = data["report"]
    scope = st.radio("汇总范围", ("pooled", scenario), horizontal=True, key=f"scope_{scenario}",
                     format_func=lambda value: "全部 60 题" if value == "pooled" else SCENARIOS[value])
    summary = []
    for arm in ARMS:
        metrics = report["arms"][arm]
        metrics = metrics["pooled"] if scope == "pooled" else metrics["scenarios"][scope]
        count = metrics["task_count"]
        passes = metrics["by_source"]["model"]["task_count"]
        summary.append({
            "实验组": arm, "原始输出通过": f"{passes}/{count}",
            **{f"HR@{k}": f"{metrics['hit_counts'][f'hit_at_{k}']}/{count}" for k in (1, 3, 5)},
            "NDCG@5": f"{metrics['ndcg_at_5']:.3f}",
        })
    st.dataframe(summary, hide_index=True, width="stretch")
    st.caption(f"{data['model']} · HR 与 NDCG 按最终提交的排序计分，包含回退任务。")
