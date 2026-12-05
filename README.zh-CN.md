# NPPAD 故障定位工作台

[English](README.md)

本项目支撑课题 3.1① 的故障根因定位研究。首轮针对公开 NPPAD 仿真中**已知发生蒸汽发生器传热管破裂后的 A/B 侧别定位**，检验常规仪表信号的辨识能力，以及候选拓扑在同条件下的增量。结论范围限定于通过审核的仿真轨迹和观测窗口。

## 当前阶段

Stage 1 数据冻结、防泄漏审计与同口径对比实验已完成；同时已建立 18 物理区域节点 + 96 运行变量的双形态基础物理图谱与交互式可视化工具（`src/stage1/` 与 `src/graph/`）。[Stage 1 任务设计与验收](docs/stage1/README.md) · [数据说明](data/README.md) · [三篇参考论文](docs/stage1/references.md) · [修改日志](CHANGELOG.md)

Stage 2 初步设计已整理，按五步消融评估多场景的早期故障源区域定位。[Stage 2 初步设计](docs/stage2/README.md)

## 基础环境

使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 同步锁定环境。

```bash
uv sync --locked
uv run --locked python --version
```

项目固定 Python `3.12.14`，基础环境的锁文件记录零第三方依赖。

## Git 与开源资料

仓库以 `main` 作为开发基线。提交内容涵盖项目原创文档、可公开的实验口径和环境配置。原始轨迹、私有材料、运行输出、个人路径和凭据保存在本地忽略路径。若后续分享派生产物，先核对引用、第三方授权、可重识别信息和样本用途。[数据说明](data/README.md) · [项目 MIT 许可证](LICENSE) · [修改日志](CHANGELOG.md)
