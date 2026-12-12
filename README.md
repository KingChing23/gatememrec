# GateMemRec

**一个偏好证据可追溯、可撤回的 LLM 推荐 Agent。** 基于 [AgentRecBench](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e2d6f7249add096e26679eade1b4cc6f-Abstract-Datasets_and_Benchmarks_Track.html)（NeurIPS 2025 Datasets & Benchmarks）的 Amazon 推荐任务构建。

给定一位用户、TA 在预测时点之前的评论和 20 个候选商品，Agent 输出候选排序。GateMemRec 关注三个问题：

- 短期反馈要积累到什么程度，才足以改写长期偏好？
- 一条评论被撤回后，如何纠正由它触发的更新，同时保留其他类别的独立变化？
- 语言模型的排序输出不合法时，如何保证提交结果合法，并让每条结果的来源可追查？

[![GateMemRec 演示视频：写入门控、证据撤回与评测诊断](docs/assets/demo-cover.png)](docs/assets/GateMemRec-demo.mp4)

▶ [演示视频](docs/assets/GateMemRec-demo.mp4)（3 分 10 秒，中文旁白 + 字幕）· [字幕文件](docs/assets/GateMemRec-demo.srt)：任务与问题 → 写入门控 → 撤回与重放 → 无泄漏评测 → 结果与失败诊断

## 核心能力

- **按预测时点回放。** 只读取时间戳严格早于预测时点的评论，把近期证据和由较早评论建立的长期偏好分开。
- **长期记忆写入门控。** 同一商品只计一票；已验证购买记 1 分，其余记 0.5 分。新建偏好需要 2 分，反转偏好需要 3 分。冲突证据可以先停留在短期记忆。
- **撤回与版本重建。** 从有效证据中移除被撤回的评论，重算偏好和门控决策；保留与重算结果一致的版本前缀，旧版本留作审计历史。每个偏好版本都记录触发评论和支持证据。
- **排序契约与来源追踪。** 检查模型输出是否为候选 ID 的完整排列。校验失败时提交原候选顺序，并记录失败类型和排序来源（模型或回退）。

## 主要结果

### 受控记忆回放

![撤回 camera_y 的差评后，从 v0 重放得到 v3：相机恢复正向，键盘偏好及其支持评论 office_1、office_2 保留](docs/assets/demo-rollback.png)

| 检查 | 直接写入 | 门控写入 |
| --- | --- | --- |
| 两个无漂移场景（单条冲突、同一商品重复反馈）的错误反转 | 2 次 | **0 次** |
| 预设漂移场景（三个不同商品给出一致反向证据）的首次正确反转 | 第 1 条 | 第 3 条 |
| 撤回一条证据后，是否与剔除该证据后从头重算一致 | — | 一致，独立的键盘更新保留 1/1 |
| 撤回发生在预测时点或晚 1 毫秒 | — | 2/2 保持当次快照不变 |

门控让长期记忆更稳定，代价是兴趣真的发生变化时要多等几条反馈。[受控回放结果](experiments/amazon60/results/reliability_replay.json)

### 60 题 Amazon 排序

经典推荐、短期兴趣、用户冷启动三个场景，各取官方任务的前 20 题。五个实验组共用同一批冻结历史、候选顺序、模型（`Qwen3-4B-Instruct-2507-Q4_K_M`，CPU，温度 0）和生成设置。

| 组别 | 与上一组的差别 | 原始响应通过 | HR@1 | HR@3 | HR@5 | NDCG@5 | 平均 HR@{1,3,5} |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原候选顺序 | 直接提交输入顺序 | — | 4/60 | 8/60 | 9/60 | 0.115 | 11.7% |
| R1 | 直接排序基线 | 23/60 | 4/60 | 12/60 | **15/60** | **0.166** | **17.2%** |
| A1 | Amazon 字段清洗 | 12/60 | 5/60 | 11/60 | 12/60 | 0.146 | 15.6% |
| A1-as-of | 截止时间、窗口起点、历史商品分类 | 16/60 | 3/60 | 9/60 | 10/60 | 0.120 | 12.2% |
| A2 | 短期证据与长期偏好摘要 | 20/60 | **6/60** | 10/60 | 11/60 | 0.149 | 15.0% |
| A3 | 长期偏好写入门控 | 21/60 | **6/60** | 9/60 | 11/60 | 0.144 | 14.4% |

- 从 A2 到 A3，原始响应多通过 1 题，HR@5 持平，NDCG@5 略降；配对 bootstrap 95% 区间为 `[-0.0122, 0]`。
- R1 的整体 HR@5 和 NDCG@5 最高。300 条记录中有 208 条使用回退，所以最终指标同时反映模型排序和原候选顺序。
- 失败主要来自候选集外的 ID：384 个越界位置中有 381 个是用户历史里的商品。

[完整实验报告](docs/experiments.md) · [逐题与分场景摘要](experiments/amazon60/results/ranking_summary.json)

### 与原论文的口径差异

AgentRecBench 论文用 HR@1/3/5 的平均值报告结果；20 个候选时，随机排序的期望值是 **15%**。本项目的数字**不能直接与论文表格比较**，原因如下：

- **数据可见性更严格。** 上游环境只屏蔽目标用户与目标商品这一对交互；本项目以目标交互的时间为截止点，另外移除了 196 条时间越界的评论。
- **商品字段更少。** 商品信息只保留标题、分类和描述，不使用快照里的平均评分、评分人数等热度字段，因为这些字段可能包含预测时点之后的信息。
- **规模不同。** 本项目使用单个 4B 量化模型、每场景 20 题、单次运行；论文使用 72B 级模型或 API 模型，每个设置运行 5 次。

## 快速开始

需要 Python 3.11 和 [uv](https://docs.astral.sh/uv/)。以下命令都在仓库根目录执行。

```powershell
uv sync --locked --group demo
```

### 启动 Demo

```powershell
uv run --locked --group demo python -m streamlit run demo/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

浏览器打开 <http://127.0.0.1:8501>。默认页面使用构造评论和仓库自带的排序摘要，**不需要模型权重、API 密钥或原始 Amazon 数据**。

### 运行测试

```powershell
uv run --locked --group demo python -m pytest -q
```

默认测试集包含 `tests/unit` 和 `tests/demo`，覆盖时间边界、去重、门控、撤回、候选排列和 Demo 的公开摘要模式。`tests/integration` 需要安装了上游 `websocietysimulator` 的环境，需显式运行。

### 重跑受控回放实验

```powershell
New-Item -ItemType Directory -Path .tmp -Force | Out-Null
uv run --locked python -m gatememrec.benchmark.reliability --output .tmp/reliability_replay.json
```

`--output` 需要指向一个尚不存在的文件。将结果与 [`reliability_replay.json`](experiments/amazon60/results/reliability_replay.json) 对照即可。

## Demo 演示步骤

**记忆回放**

1. 初始版本 `v0`：两条旧评论建立了对相机的正向长期偏好。
2. 把「已观察到的新评论」滑到 **2**：两条差评都来自 `camera_x`，同一商品只计一票，反转支持分为 `1 / 3`。
3. 滑到 **6**：四条相机差评覆盖三件不同商品，相机偏好转为负向；两条键盘好评建立了独立的正向偏好，活动版本为 `v2`。
4. 打开「撤回反转证据 `reverse_2`」，保持「预测前一天」：反转支持分降到 `2 / 3`，活动版本 `v3` 恢复相机的正向偏好，并保留键盘偏好及其支持评论 `office_1`、`office_2`。
5. 把撤回时间改为「恰好在预测时点」：预测只读取严格早于该时点的事件，活动版本仍显示 `v2`。

**推荐结果**

选择场景、题目和任意两组，比较正确商品的名次、NDCG@5 和排序来源。例如用户冷启动 `task_7`：A2 校验失败后回退，正确商品排第 2；A3 通过校验，模型把它排在第 5。

[三分钟演示脚本](docs/demo-script.md)

## 系统架构

```mermaid
flowchart LR
    tasks["冻结任务、候选商品、可见评论"] --> adapter["AgentRecBench 适配层"]
    adapter --> memory["时间分层与写入门控"]
    withdrawal["可见的评论撤回"] --> memory
    adapter --> context["排序上下文"]
    memory --> context
    context --> model["本地语言模型"]
    model --> contract{"输出是完整候选排列？"}
    contract -->|是| result["提交排序"]
    contract -->|否| fallback["按原候选顺序回退"]
    fallback --> result
    result --> score["离线评分与归档"]
    labels["单独存放的评测标签"] --> score
```

数据准备阶段以目标用户与目标商品的最早交互时间作为预测时点，移除该交互以及该时点起的其他评论。推理只读取 `inference/`；排序落盘之后，评分才读取 `evaluation/` 中的标签。

### 实验组

各组复用同一套排序接口，逐步改变送入模型的上下文：

| 组别 | 上下文 |
| --- | --- |
| R1 | 对齐后的用户与候选数据，直接排序 |
| A1 | 在 R1 基础上清洗 Amazon 字段 |
| A1-as-of | 增加截止时间、窗口起点和历史商品分类 |
| A2 | 增加短期证据与长期偏好的分层摘要 |
| A3 | 长期偏好摘要改由门控产生 |
| A4 | 增加撤回处理；没有撤回时与 A3 的 Prompt 完全一致，因此只在受控回放中检验 |

### 记忆规则

- **快照**：默认以截止时点前 30 天作为近期窗口。较早的有方向证据至少覆盖两个不同商品、且同一类别内方向一致，才建立初始偏好。4 星及以上为正向，2 星及以下为负向，其余为中性。
- **累计**：每条完整类别路径独立判断。与当前偏好同向的近期评论会清空该类别待累计的反转证据。
- **撤回**：撤回生效后按剩余评论重算分层与门控，与原活动分支比较，保留相同的版本前缀，在分歧处追加新版本。

[时间分层](src/gatememrec/memory/temporal.py) · [写入门控](src/gatememrec/memory/gate.py) · [撤回与版本](src/gatememrec/memory/versions.py) · [Prompt 构造](src/gatememrec/ranking/context.py) · [排列契约](src/gatememrec/ranking/contract.py)

## 项目结构

```text
gatememrec/
├── demo/                       # Streamlit 入口与视图
├── docs/                       # 实验报告、复现说明、演示脚本与截图
├── experiments/amazon60/       # 锁定的实验计划与公开结果摘要
├── src/gatememrec/
│   ├── adapters/               # AgentRecBench、Amazon 与 llama.cpp 接入
│   ├── benchmark/              # 数据冻结、预检、生成、评分与汇总
│   ├── examples/               # 受控回放用的构造评论
│   ├── memory/                 # 时间分层、写入门控、版本管理
│   ├── ranking/                # 排序上下文、排列契约、离线修复诊断
│   └── demo_data.py            # Demo 的数据读取与回放入口
├── tests/                      # 单元、Demo 与上游集成测试
├── .github/workflows/ci.yml    # GitHub Actions：Python 3.11 + uv
├── pyproject.toml
└── uv.lock
```

## 配置

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `GATEMEMREC_RUN_DIR` | `runs/amazon60-original` | 可选。完整评分和模型响应的归档目录 |
| `GATEMEMREC_BUNDLE_DIR` | `data/local/amazon60/bundle` | 可选。冻结数据包，Demo 从中读取候选商品信息 |
| 近期窗口 | 30 天 | 短期/长期分层边界 |
| 写入门槛 | 新建 2 分、反转 3 分 | 长期偏好何时写入 |
| 归档推理 | CPU 6 线程、温度 0、上下文 32,768、最多生成 384 token | 见 [`plan.json`](experiments/amazon60/plan.json) |

设置两个目录变量并准备好本地归档后，Demo 的推荐结果页可以展开查看候选商品和原始模型响应。

## 完整复现

仓库不包含原始 Amazon 数据、冻结数据包、模型响应归档和模型权重（见 `.gitignore`）。完整复现需要：

1. 下载 [AgentRecBench 数据](https://huggingface.co/datasets/SGJQovo/AgentRecBench)，并按上游说明准备 [`websocietysimulator`](https://github.com/tsinghua-fib-lab/AgentSocietyChallenge)（代码基准 `final` 分支 `3f57524`）；
2. 用 `gatememrec.benchmark.freeze` 生成冻结数据包；
3. 用 `llama-server` 和 GGUF 权重生成响应，再评分、导出摘要。

原归档共生成 251 份不同响应，新增请求在 CPU 上耗时约 24 小时，外部 API 费用为 0。详细命令见 [复现说明](docs/reproduction.md)。

## 局限

- 结果仅限 60 个 Amazon 任务、单个 4B 量化模型和一套生成设置，每个场景只有 20 题。
- 历史商品的标题和描述来自发布快照，它们在预测时点是否已经存在尚未核验。
- 排序实验没有真实的兴趣变化或撤回标注，撤回对真实排序的影响尚未量化。
- 回退率高（208/300），后续可以检验约束生成能否降低回退率。

## 来源与许可

- 上游 AgentRecBench / AgentSocietyChallenge 代码使用 MIT 许可证。
- 评测数据来自 AgentRecBench 发布的 Amazon 任务及 [Amazon Reviews'23](https://amazon-reviews-2023.github.io/)。

数据、代码版本和演示素材的完整来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

```bibtex
@inproceedings{shang2025agentrecbench,
  title     = {AgentRecBench: Benchmarking LLM Agent-based Personalized Recommender Systems},
  author    = {Shang, Yu and Liu, Peijie and Yan, Yuwei and Wu, Zijing and Sheng, Leheng and Yu, Yuanqing and Jiang, Chumeng and Zhang, An and Xu, Fengli and Wang, Yu and Zhang, Min and Li, Yong},
  booktitle = {Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)},
  year      = {2025}
}
```
