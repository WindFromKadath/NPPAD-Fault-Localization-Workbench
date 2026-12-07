# NPPAD 故障定位工作台

[English](README.md)

本项目支撑课题 3.1① 的故障根因定位研究。首轮针对公开 NPPAD 仿真中**已知发生蒸汽发生器传热管破裂后的 A/B 侧别定位**，检验常规仪表信号的辨识能力，以及候选拓扑在同条件下的增量。结论范围限定于通过审核的仿真轨迹和观测窗口。

## 当前阶段

Stage 1（SGTR 双侧定位基线）、Stage 2（18 物理区域级五步消融 `E1–E5.1`，`test_178 Hit@1 = 0.9775`）、Stage 3（70 维零泄漏变量级全量对齐 `S3.0–S3.5`，`V-E5-LagCap = 0.9775`）、Stage 4（全量 86 维零泄漏在线空间 + 最小工艺先验自举建图 `S4.0–S4.4` 与 FLB 零泄漏番外篇修复）与 **Stage 5（12 类 993 条静态全量复测、在线首次报警回放、独立变功率泛化验收、川大对齐量表及参考论文逐组件映射）均已完成并归档**。静态全量回放 `A7_600s + R4` 严格 Hit@1 为 **88.62%（880/993）**、川大共有 11 类 **88.90%（793/892）**、测试集共有 9 类 **89.89%（160/178）**、首次报警端到端 **72.41%（719/993）**；独立变功率端到端首报 `0/8` 与 `R4` 后期误触发反例已如实留档。

- [Stage 1 任务设计与验收](docs/stage1/README.md) · [Stage 2 五步消融文档](docs/stage2/README.md) · [Stage 3 路线总览](docs/stage3/README.md) · [Stage 1–3 全景总验收](docs/stage3/stage3_final_summary.md)
- [**Stage 4 路线与总验收报告（S4.0–S4.4）**](docs/stage4/stage4_final_summary.md) · [FLB 零泄漏修复番外篇](docs/stage4/extra_flb_10class_repair.md) · [Stage 4 川大核查](docs/stage4/sichuan-alignment.md)
- [**Stage 5 独立工况与全量收尾**](docs/stage5/README.md) · [12 类完整复测与收尾](docs/stage5/closeout.md) · [993 条全量复测](docs/stage5/full-replay.md) · [川大对齐量表](docs/stage5/sichuan-scorecard.md) · [参考论文对齐](docs/stage5/literature-alignment.md) · [独立变功率结果](docs/stage5/results.md)
- [**Stage 6 事件日志对齐与故障传播链核验（已完成）**](docs/stage6/README.md) · [**三方配对与 DeepSeek 2×2 消融总报告**](docs/stage6/dual-model-comparison.md) · [DeepSeek 详报](docs/stage6/deepseek-results.md) · [2×2 消融回执](docs/stage6/deepseek_ablation_receipt.json) · [执行协议](docs/stage6/next-steps.md)
- [数据说明](data/README.md) · [三篇参考论文](docs/stage1/references.md) · [修改日志](CHANGELOG.md)

## 基础环境

使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 同步锁定环境。

```bash
uv sync --locked
uv run --locked python --version
```

项目固定 Python `3.12.14`，基础环境的锁文件记录零第三方依赖。

## Git 与开源资料

仓库以 `main` 作为开发基线。提交内容涵盖项目原创文档、可公开的实验口径和环境配置。原始轨迹、私有材料、运行输出、个人路径和凭据保存在本地忽略路径。若后续分享派生产物，先核对引用、第三方授权、可重识别信息和样本用途。[数据说明](data/README.md) · [项目 MIT 许可证](LICENSE) · [修改日志](CHANGELOG.md)
