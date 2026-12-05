# Stage 3 — 本地实现与参考图实现（变量级 / 数据驱动图 / 长窗 / 鲁棒性）深度对齐

> **立项日期**：2026-12-05  
> **协议版本**：`stage3.0-v1.0`  
> **衔接文档**：[Stage 2 参考材料对照与样本对账审计](../stage2/reference_slide_comparison_and_count_audit.md) | [S3.0：96 → 70 变量点构造与图冻结记录](./s3_0_var96_to_var70_construction.md)

---

## 一、Stage 3 核心目标

在严格守住 Stage 2 **零泄漏（70 维常规仪表白名单）** 与 **同源分组留出测试（`train_533 / dev_180 / test_178`）** 学术底线的前提下，逐项补齐本地 Stage 2（18 物理区域级、已知物理图、60 s 短窗）与项目起点参考图（变量级、数据驱动因果推理、长窗停堆对照、11 类视角）之间的 5 个核心差异点：

1. **定位粒度对齐**：从 18 物理区域级升级至 **70 维零泄漏单变量级根因定位**，并专门复现“首批越限变量数 > 1”时的四柱裁决对照；
2. **因果图来源对齐**：在严格仅用 `train_533`（零 `dev/test` 泄漏）条件下构建**数据驱动因果图**及物理图加噪扰动曲线，与已知物理变量图同台对比；
3. **观测窗与防泄漏审计对齐**：在长事故窗复现“长窗无时间 → 仅停堆截窗 → 首批越限+图+先验”三段关系，并开展显式标记 `AUDIT-ONLY` 的破口直测列反事实审计；
4. **极端边界与遮蔽压力测试**：解决 `TT_001`（无前段稳态归零）与 `LOF_001`（先于首采样停堆联锁 `TBLD` 误判），并验证“锁孔效应”源区传感器遮蔽韧性；
5. **全景对齐总验收**：形成 Stage 1–3 完整多粒度、多图源、多窗口、零泄漏对照体系。

---

## 二、Stage 3 六步有序推进路线（`S3.0 → S3.5`）

| 阶段节点 | 主题 | 状态 | 核心脚本与文档产物 |
| :---: | --- | :---: | --- |
| **`S3.0`** | **96 → 70 变量点构造、70 维物理图与双口径变量真值冻结** | **已完成** | [s3_config.py](../../src/stage3/s3_config.py)、[freeze_s3.py](../../src/stage3/freeze_s3.py)、[s3_0_var96_to_var70_construction.md](./s3_0_var96_to_var70_construction.md)、`data/processed/stage3/*` |
| **`S3.1`** | **70 维变量级五步消融 & 首批多于 1 个变量裁决图** | **已完成** | [run_s3_1_var70_ablation.py](../../src/stage3/run_s3_1_var70_ablation.py)、[s3_1_var70_notes.md](./s3_1_var70_notes.md)、`outputs/stage3/s3_1_*` |
| **`S3.2`** | **数据驱动因果图 vs 已知物理变量图 & 扰动曲线** | **已完成** | [run_s3_2_data_driven_graph.py](../../src/stage3/run_s3_2_data_driven_graph.py)、[s3_2_graph_source_notes.md](./s3_2_graph_source_notes.md)、`outputs/stage3/s3_2_*` |
| **`S3.3`** | **长事故窗停堆截窗复现 & 特征泄漏反事实审计（`AUDIT-ONLY`）** | **已完成** | [run_s3_3_longwindow_and_leak_audit.py](../../src/stage3/run_s3_3_longwindow_and_leak_audit.py)、[s3_3_window_leak_audit.md](./s3_3_window_leak_audit.md)、`outputs/stage3/s3_3_*` |
| **`S3.4`** | **`LOF / TT` 极端边界对齐、“锁孔效应”遮蔽、测量噪声与锚点漂移压力测试** | **已完成** | [run_s3_4_edge_cases_and_masking.py](../../src/stage3/run_s3_4_edge_cases_and_masking.py)、[s3_4_robustness_notes.md](./s3_4_robustness_notes.md)、`outputs/stage3/s3_4_*` |
| **`S3.5`** | **Stage 1–3 全景对齐总验收与交互式总览看板** | **已完成** | [build_s3_5_final_overview.py](../../src/stage3/build_s3_5_final_overview.py)、[stage3_final_summary.md](./stage3_final_summary.md)、`outputs/stage3/s3_5_panoramic_*` |

---

## 三、统一评测双口径（严守零泄漏）

- **主口径 — 机理源变量集合（`Root-Var-Set`）**：每类冻结 1–3 个经 PCTRAN 物理机理与 `train_533 / dev_180` 核实的直接可观测源变量，Top-1 落入该集合即计 `Hit@1`；
- **最严辅助口径 — 单一首选变量（`Strict-Single-Var`）**：每类仅指定 1 个首选物理源变量，衡量极端单点分辨难度；
- **统计与检验标准**：沿用 Stage 2 的冻结 `test_178`（122 组）主验收 + `all_891` 全量参考、10,000 次按同源组 Bootstrap 95% CI、Exact McNemar 检验及 CSV 磁盘回读校验。
