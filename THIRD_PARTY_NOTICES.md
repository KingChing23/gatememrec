# 来源说明

- AgentRecBench 由 FIB LAB 等研究团队发布。GateMemRec 的适配层使用上游 `websocietysimulator` 接口。评测所用代码基准为 `final` 分支 `3f575247a5778d34c3ae6b0297139c7d4a3597fd`，上游代码许可证为 MIT。[论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e2d6f7249add096e26679eade1b4cc6f-Abstract-Datasets_and_Benchmarks_Track.html) · [上游源码](https://github.com/tsinghua-fib-lab/AgentSocietyChallenge) · [上游许可证](https://github.com/tsinghua-fib-lab/AgentSocietyChallenge/blob/3f575247a5778d34c3ae6b0297139c7d4a3597fd/LICENSE)
- 时间回放使用 AgentRecBench 发布的 Amazon 推荐任务及配套商品和评论材料。数据准备使用的发布版本为 `288f7f0`。[数据卡](https://huggingface.co/datasets/SGJQovo/AgentRecBench) · [Amazon Reviews’23](https://amazon-reviews-2023.github.io/)
- 排序归档的推理设置由实验计划和运行清单记录。[实验计划](experiments/amazon60/plan.json)
- 演示视频的合成旁白使用 Microsoft 神经语音 `zh-CN-YunxiNeural`，通过开源工具 [edge-tts](https://github.com/rany2/edge-tts) 生成。画面字体为 [Noto Sans SC](https://fonts.google.com/noto/specimen/Noto+Sans+SC) 和 [Inter](https://rsms.me/inter/)，均使用 SIL Open Font License。
