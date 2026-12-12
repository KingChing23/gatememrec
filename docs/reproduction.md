# 实验复现

Demo 与受控记忆回放使用根目录的 `uv` 环境。完整评分使用已装上游 `websocietysimulator` 的 Python 3.11 环境。代码基准是 AgentRecBench `final` 的 `3f575247a5778d34c3ae6b0297139c7d4a3597fd`。[上游项目](https://github.com/tsinghua-fib-lab/AgentSocietyChallenge)

## 核对受控回放

```powershell
New-Item -ItemType Directory -Path .tmp -Force | Out-Null
uv run --locked python -m gatememrec.benchmark.reliability --output .tmp/reliability_replay.json
```

对照 [受控回放结果](../experiments/amazon60/results/reliability_replay.json) 核对 JSON 内容。原归档使用 Windows 换行，跨系统比较 JSON 内容时等价，逐字节复验时需要保留原换行。

## 用归档重算 60 题

本地项目包含原冻结 bundle、251 份响应、运行清单和评分。它们分别位于 `data/local/amazon60/` 与 `runs/amazon60-original/`。新克隆可按下面的目录放置已有数据，也可以在命令中替换路径。Demo 另支持用 `GATEMEMREC_RUN_DIR`、`GATEMEMREC_BUNDLE_DIR` 指定本地详情的路径。

```text
data/local/amazon60/
├── preflight.json
└── bundle/
    ├── manifest.json
    ├── inference/
    └── evaluation/judgments.jsonl

runs/amazon60-original/
├── run_manifest.json
├── responses/
├── predictions.json
├── score_report.json
└── validation_diagnostics.json
```

在仓库根目录执行。下面的路径都相对于仓库根目录，并假设上游 AgentRecBench 签出在与本仓库同级的 `../AgentRecBench`，且已在其中建好虚拟环境；位置不同时改成实际路径即可。新输出目录只需先复制清单和响应，评分后生成预测、报告和诊断。

```powershell
$agentrecPython = '../AgentRecBench/.venv/Scripts/python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$archive = 'runs/amazon60-original'
$bundle = 'data/local/amazon60/bundle'
$preflight = 'data/local/amazon60/preflight.json'
$replay = 'runs/amazon60-replay-' + [guid]::NewGuid().ToString('N').Substring(0,8)
New-Item -ItemType Directory -Path $replay | Out-Null
Copy-Item -LiteralPath "$archive/run_manifest.json", "$archive/responses" -Destination $replay -Recurse
& $agentrecPython -m gatememrec.benchmark.score --bundle $bundle --preflight $preflight --run-dir $replay
& $agentrecPython -m gatememrec.benchmark.diagnose --bundle $bundle --run-dir $replay --output "$replay/validation_diagnostics.json"
Get-FileHash -LiteralPath "$archive/score_report.json", "$replay/score_report.json"
```

评分会核对冻结的 Prompt 指纹，重走解析、排列校验与回退，保存 300 条预测后再读取标签。Windows 上验证的原始 SHA-256 如下。

| 产物 | SHA-256 |
| --- | --- |
| `predictions.json` | `ad60815f547c682cfd6ecb9e67962511034b95367356421378722f8494a22a6a` |
| `score_report.json` | `b02c2a88d37d5e02d90525f1476b6063f52df05f95d7f77c14a0e1ec55873ec9` |
| `reliability_replay.json` | `9dc4437aecc78b21db58ac5f39eb904c6d6e93b01c51d95214cf7992a98b7a58` |

有上游评测环境时，也能运行 `& $agentrecPython -m pytest -q tests/integration` 检查 Agent 接入与离线评分。

## 数据准备与模型再生成

从 [AgentRecBench 数据卡](https://huggingface.co/datasets/SGJQovo/AgentRecBench) 取得 `288f7f0` 对应的任务和运行时数据。`freeze` 的 `--repo-root` 指向已签出上游源码且已布置 `data/official/task/`、`data/official/runtime/` 的目录。Classic 与 User Cold-start 的本地原实验使用同一个 `review.json` 文件，Short-term 使用独立文件；目录和源文件 SHA-256 见原 bundle 中的 `manifest.json`。

下面的命令使用相同的量化模型、Windows CPU 版 llama.cpp build 12751 和已冻结 bundle，权重和 `llama-server` 默认放在仓库内被 Git 忽略的 `.tmp/models/` 下，也可改为本机实际路径。初次预检写入新路径，之后重复运行 `generate` 即可续跑，每次最多补 32 个响应。实际响应耗时会随运行变化。[锁定实验计划](../experiments/amazon60/plan.json)

```powershell
$weights = '.tmp/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
$server = '.tmp/models/llama-b12751/llama-server.exe'
$preflight = 'data/local/amazon60/preflight-new.json'
$run = 'runs/amazon60-regenerate'
& $agentrecPython -m gatememrec.benchmark.preflight --inference-dir "$bundle/inference" --weights $weights --server-exe $server --output $preflight
& $agentrecPython -m gatememrec.benchmark.generate --inference-dir "$bundle/inference" --preflight $preflight --weights $weights --server-exe $server --output-dir $run --all-tasks --max-new-requests 32
```

## 作品集材料

项目首页的视频封面和受控回放截图分别是 `docs/assets/demo-cover.png`、`docs/assets/demo-rollback.png`。带中文旁白的 3 分钟演示视频为 `docs/assets/GateMemRec-demo.mp4`，字幕为同目录的 `GateMemRec-demo.srt`。公开排序摘要可从完整评分报告重新导出。

```powershell
uv run --locked python -m gatememrec.benchmark.export_summary --run-dir runs/amazon60-original --output experiments/amazon60/results/ranking_summary.json
```
