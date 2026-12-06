# NPPAD 故障定位工作台

[English](README.md)

本项目支撑课题 3.1① 的故障根因定位研究。首轮针对公开 NPPAD 仿真中**已知发生蒸汽发生器传热管破裂后的 A/B 侧别定位**，检验常规仪表信号的辨识能力，以及候选拓扑在同条件下的增量。结论范围限定于通过审核的仿真轨迹和观测窗口。

## 当前阶段

Stage 1（SGTR 双侧定位基线）、Stage 2（18 物理区域级五步消融 `E1–E5.1`，`test_178 Hit@1 = 0.9775`）、Stage 3（70 维零泄漏变量级全量对齐 `S3.0–S3.5`，`V-E5-LagCap = 0.9775`）与 **Stage 4（全量 86 维零泄漏在线空间 + 最小工艺先验自举建图与川大外部对齐 `S4.0–S4.4`，60 s 学成图 `0.6067 / Hit@3 0.9663`，600 s 学成图 `0.8820`，86 维晚期节点 `0/178` 劫持）均已完成并通过校验**。

- [Stage 1 任务设计与验收](docs/stage1/README.md) · [Stage 2 五步消融文档](docs/stage2/README.md) · [Stage 3 路线总览](docs/stage3/README.md) · [Stage 1–3 全景总验收](docs/stage3/stage3_final_summary.md)
- [**Stage 5 独立工况评测**](docs/stage5/README.md) · [验收结果与 FLB 误触发案例](docs/stage5/results.md)
- [**Stage 4 路线与总验收报告（S4.0–S4.4）**](docs/stage4/stage4_final_summary.md) · [与川大汇报逐项对齐核查](docs/stage4/sichuan-alignment.md)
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
