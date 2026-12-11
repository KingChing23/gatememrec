from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from gatememrec.demo_data import archive_paths


APP = Path(__file__).resolve().parents[2] / "demo/app.py"


def test_memory_checkpoint_and_withdrawal_boundary():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    assert [metric.value for metric in app.metric[:3]] == ["正向", "尚未建立", "v0"]
    assert app.toggle(key="withdrawal").disabled

    app.slider(key="visible_count").set_value(3).run()
    events = app.dataframe[0].value.set_index("评论 ID")
    assert events.loc["repeat_same_item", "支持 / 阈值"] == "1 / 3"
    assert events.loc["reverse_2", "决策"] == "QUARANTINE"
    assert "reverse_3" not in events.index

    app.slider(key="visible_count").set_value(6).run()
    assert [metric.value for metric in app.metric[:3]] == ["负向", "正向", "v2"]
    app.toggle(key="withdrawal").set_value(True).run()
    assert [metric.value for metric in app.metric[:3]] == ["正向", "正向", "v3"]
    events = app.dataframe[0].value.set_index("评论 ID")
    assert events.loc["reverse_2", "当前用途"] == "已撤回"
    assert events.loc["reverse_3", "支持 / 阈值"] == "2 / 3"
    versions = app.dataframe[1].value.set_index("版本")
    assert versions.loc["v1", "状态"] == versions.loc["v2", "状态"] == "历史存档"
    assert versions.loc["v3", "父版本"] == "v0"

    app.radio(key="withdrawal_timing").set_value("恰好在预测时点").run()
    assert not app.exception
    assert [metric.value for metric in app.metric[:3]] == ["负向", "正向", "v2"]


def test_public_ranking_and_aggregate_work_without_archives(monkeypatch, tmp_path):
    monkeypatch.setenv("GATEMEMREC_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("GATEMEMREC_BUNDLE_DIR", str(tmp_path / "bundle"))
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception and not app.error and not app.warning
    assert [metric.value for metric in app.metric[3:]] == ["第 2 名", "0.631", "第 5 名", "0.387"]
    assert not app.code
    assert all(widget.key != "local_archive" for widget in app.toggle)

    pooled = app.dataframe[-1].value.set_index("实验组")
    assert list(pooled.loc["A2", ["原始输出通过", "HR@3", "HR@5"]]) == ["20/60", "10/60", "11/60"]
    assert list(pooled.loc["A3", ["原始输出通过", "HR@3", "HR@5"]]) == ["21/60", "9/60", "11/60"]

    app.selectbox(key="scenario").set_value("classic").run()
    app.selectbox(key="task_index_classic").set_value(15).run()
    app.selectbox(key="before_arm").set_value("A1-as-of").run()
    app.selectbox(key="after_arm").set_value("A2").run()
    assert [app.metric[3].value, app.metric[5].value] == ["第 2 名", "第 1 名"]
    app.radio(key="scope_classic").set_value("classic").run()
    assert not app.exception and not app.error
    assert app.dataframe[-1].value["HR@5"].str.endswith("/20").all()


def test_local_archive_can_expand_original_response():
    run_dir, items_path = archive_paths()
    if not (run_dir / "score_report.json").is_file() or not items_path.is_file():
        pytest.skip("local benchmark archive is not available")
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.code
    app.toggle(key="local_archive").set_value(True).run()
    assert not app.exception and not app.error and not app.warning
    assert "B07NDFFKJZ" in app.code[0].value
