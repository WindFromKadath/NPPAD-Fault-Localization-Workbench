# 修改日志

## 2026-12-04 — Stage 1 实验交付与 96 粒度基础物理图谱构建

- 完成 Stage 1 数据冻结、防泄漏审计、同口径无图/自环/物理边对比实验与配对自助重采样验证（`src/stage1/`）。
- 基于 Qi et al. (2022) Figs. 1, 2, 4 与 97 维变量字典构建 18 节点全厂物理拓扑图（拆分 `CVCS`/`ECCS_RHR` 与 `CONT`/`RAD_ENV`，归位 `RC87/RC131` 至 `RCS_BULK`、`RM2/RM3` 至 `TURB_COND`），并完成全量 1,217 条轨迹的复杂度扫描（`src/graph/build_full_plant_graph.py`）。
- 实现 96 粒度双形态图谱与交互式基础物理架构可视化工具（`src/graph/schema_96.py`、`build_hetero_graph_96.py`、`build_variable_causal_graph_96.py`、`build_graph_96_viz.py`）。

## 2026-12-04 — Stage 1 基础规划

- 建立独立项目的双语入口、数据说明和开源许可。
- 写定 NPPAD A/B 侧别任务、时间对齐检查、输入白名单、分组对照与验收要求。
- 固定 uv 基础环境和三篇参考论文。[Stage 1](docs/stage1/README.md)
