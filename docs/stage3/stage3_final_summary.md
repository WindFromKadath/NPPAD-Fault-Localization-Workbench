# Stage 1–3 全景对齐总验收报告（Stage 3.5 终极汇总）

> **验收日期**：2026-12-05  
> **协议版本**：`stage3.0-v1.0`（跨阶段自动交叉校验全部通过）  
> **上游数据锁定**：`thu-inet/NuclearPowerPlantAccidentData@a8d54ed0ed2c037bd39938d51f46c8f0df94b002`  
> **聚合构建脚本**：[build_s3_5_final_overview.py](../../src/stage3/build_s3_5_final_overview.py)  
> **机器可读全景清单与交互式看板**：`outputs/stage3/s3_5_panoramic_summary.json`、`outputs/stage3/s3_5_panoramic_dashboard.html`

---

## 一、全局研究主线与核心验收结论

本项目在公开压水堆仿真数据集 **NPPAD**（Qi et al., *Scientific Data* 2022）上，严格守住**零特征泄漏（剔除全部 5 个直测破口流 + 5 个派生破口量）**与**同源严重度分组留出测试（`train_533 / dev_180 / test_178`，122 独立测试组，跨集零重叠）**两条学术底线，沿 **Stage 1 → Stage 2 → Stage 3** 完成了从“双侧 SGTR 基线”到“18 物理区域级五步消融”，再到“70 维零泄漏变量级对齐、数据驱动图对照、长窗停堆、反事实泄漏取证与真实工况压力测试”的完整研究闭环：

| 研究阶段 | 定位粒度与任务边界 | 关键里程碑与冻结测试集主成绩 | 核心机理结论 |
| :---: | --- | --- | --- |
| **Stage 1** | **SG-A / SG-B 双侧定位**（210 条 / 42 测试 / 22 组） | `non_graph_core = 1.0000`（Q1 成立 `+0.5000`）；常规满功率 `物理边 − 仅自环 = 0.0000`；**SG 本地全遮蔽应力测试 `1.0000 vs 0.5000`** | 常规信号足以区分 SG 侧别；满功率无噪单侧任务触顶，但在仪表遮蔽下跨区物理路径真实有效 |
| **Stage 2 (`E1–E5.1`)** | **18 物理区域级多事故定位**（9 类 891 条 / `test_178`） | `E1.1 = 0.2697` → `E2 = 0.4213` → `E3.1 = 0.5337` → `E5 = 0.9326` → **`E5.1 = 0.9775`**（`[0.948, 1.000]`，`MRR = 0.9806`，`indep_136 = 1.0000`，`Rerank@1 = 1.0000`） | 仅靠定性覆盖率 `Li2025-Proportion*-Only` 仅达 `0.1011`；必须融合首批越限 + CCPG 辐射解耦图 + 通道级过程剥离与有符号 MFM 先验；`Sensor_Only_59ch = 0.7640` |
| **Stage 3 (`S3.0–S3.4`)** | **70 维零泄漏单变量级 & 全面对齐项目参考图**（`test_178` + `all_891` + `FLB/LOF/TT`） | **`V-E5-LagCap = 0.9775`**（`Root-Var-Set` 与最严 `Strict-Single-Var` 同为 `0.9775`，`all_891 = 0.9731`，较 `V-E1` 净增 `+0.7079`, `p = 2.35e-38`），**60 s / 600 s / 全轨迹恒定 `0.9775`** | 粒度细化 3.9× 后反而自然消除同区跨通道混淆；定量证实纯数据驱动因果发现（`0.00–0.11`）目前无法替代物理释放图；彻底解开参考图 `FLB` 与高基线成因；诚实标定盲源/高噪/延迟真实下限 |

---

## 二、样本量全链路整数对账与 96 → 70 防泄漏审计

1. **样本量精确对账**（详见 [reference_slide_comparison_and_count_audit.md](../stage2/reference_slide_comparison_and_count_audit.md)）：
   - `1,217`（NPPAD 原始 18 目录 CSV） → `912`（参考图 2 未清洗 11 类） → `874`（参考图 1 筛选后 11 类，少 18 条截断 `RI` 与 20 条额外过滤）；
   - **`891`（本项目 Stage 2/3 清洁主池，9 类）** = `912 − 100 FLB − 1 LOF − 1 TT + 101 SLBIC − 18 截断 RI − 2 错标 LOCAC`；
   - 按同源严重度分层切分为 **`train_533 / dev_180 / test_178`**（122 组），`LOF_001` 与 `TT_001` 诚实保留为 `N=1` 边界单案、`FLB (N=100)` 单列为反事实取证审计对象。
2. **变量空间防泄漏冻结**（详见 [s3_0_var96_to_var70_construction.md](./s3_0_var96_to_var70_construction.md)）：
   - 原始 97 列（含 `TIME`）→ 96 个运行变量 → 剔除 **5 个直测破口流**（`WTRA, WTRB, WLR, WBK, WFLB`）+ **5 个破口派生量**（`MBK, EBK, HLW, SGLK, RBLK`）+ **16 个早期恒值列**（10 严重事故 + 6 晚期常值）→ 冻结 **70 维零泄漏常规仪表节点**；
   - 物理图 `var70_phys_graph_v1.json` 含 **119 条有向边**（109 继承物理边 + 10 零泄漏边界桥，0 孤立节点，1 弱连通分量，2 非平凡 SCC `[28, 3]`），其中无环零泄漏释放子图 **`zl_release_27`** 含 27 条边。

---

## 三、本地实现与参考图五大差异点逐项对齐总表

| 对齐维度 | 参考图视角 | Stage 3 实测验证结果（均基于冻结 `test_178`） | 对应子阶段与文档 |
| --- | --- | --- | :---: |
| **1. 定位粒度与同批四柱裁决** | 变量级 + “首批多于 1 个变量时用什么裁决”四柱图 | 178/178 首批变量数均 `>1`（中位数 33/70）；四柱阶梯清晰复现：<br>Full 70-var：`偏差 0.4213 → 偏差×先验 0.6517 → 偏差+因果图 0.9719 → 因果图+先验 0.9775`；<br>零辐射 `Sensor_Only_59var`：`0.5260 → 0.6474 → 0.7572 → 0.7630` | `S3.1`<br>[s3_1_var70_notes.md](./s3_1_var70_notes.md) |
| **2. 因果图来源与鲁棒边界** | 数据驱动推理图（含“由对变错”案例） | 仅用 `train_533` 学习的纯数据驱动图严重退化：`DD-Granger = 0.0056`（`F1=0.015`）、`DD-OnsetPrec = 0.0000`、`DD-Lag1 = 0.1124`（`F1=0.114`）；弱先验混合图 `0.3933–0.4270`；**已知物理 `ZL27 = 0.9775`**。<br>30-seed 扰动表明：删边退化平缓，反向迅速恶化，**仅注入 +10 条伪边即从 `0.978` 暴跌至 `0.612`（`-36.6 pp` 断崖）**，证实当前 `dt=10 s` 下物理先验不可被纯数据边替代 | `S3.2`<br>[s3_2_graph_source_notes.md](./s3_2_graph_source_notes.md) |
| **3. 长事故窗停堆截窗效应** | 长窗下“无时间 → 仅停堆截窗 → 首批+图+先验”三段关系 | 全轨迹（`110–t_max`）：`V-E1 = 0.0000 → V-E1-PreScram = 0.1742 (+0.1742, p=9.31e-10) → V-E2 = 0.4213`；捕获无滞后上限 `V-E5` 长窗回流退化（`0.9775 → 0.8933 → 0.8202`），引入通用因果时滞上限 `0 ≤ pk[v] − pk[u] ≤ 5` 后恢复**严格窗口长度不变性（`60 s / 600 s / 全轨迹` 恒为 `0.9775`）** | `S3.3` 实验 A<br>[s3_3_window_leak_audit.md](./s3_3_window_leak_audit.md) |
| **4. 特征泄漏反事实取证** | 参考图 1 中 `FLB = 0.98` 及 `~0.485` 原基线之谜 | **`AUDIT-ONLY` 铁证**：`FLB (N=100)` 在零泄漏 70 维下给水 `WFWA/WFWB` 迟至 `t=160 s` 才越限（`TRB` 100% 抢跑，给水 `Hit@1 = 0.00`）；放回 5 个直测破口流后，`FLB` 瞬间升至 **`1.00`**，且 `test_178` 无时间 `V-E1` 从 `0.2697` 虚高至 **`0.4607`**（`LOCA/LOCAC` 直接 `0 → 1.00`） | `S3.3` 实验 B<br>[s3_3_window_leak_audit.md](./s3_3_window_leak_audit.md) |
| **5. 极端边界与真实工况压力测试** | `TT_001` 失守、`LOF_001`、真实仪表失效/带噪/延迟 | • **`TT_001` (`N=1`)**：`train_533` 稳态兜底将其从末位 **Rank `70` 拉升至 Rank `9`**（主集 0 退化）；<br>• **`LOF_001` (`N=1`)**：`+MFM-Trip` 从 **Rank `7` 升至 Rank `4` (Hit@5)**（主集 0 回归）；<br>• **“锁孔效应”主源全盲**：总体源区 `Hit@1` 较无图翻倍（`0.1854 → 0.3820`），`SGATR/SGBTR` 盲 `NSGA/NSGB` 后凭 `LSGA/LSGB→RM3` 恢复 **`0.9000 / 0.7727`**；<br>• **高斯测量噪声 `0%→2%`**：`V-E5` 由 `0.978` 退化至 `0.371`，但高噪下仍领先 `V-E2` **`+32~36 pp`**；<br>• **检测延迟 `+0s→+30s`**：`Hit@1` 平滑降至 `0.6910`，但 **`Hit@3` 反升至 `0.9888`** | `S3.4`<br>[s3_4_robustness_notes.md](./s3_4_robustness_notes.md) |

---

## 四、方法论底线与局限总结

1. **严格区分“评测端压力测试”与“训练集手动类增强”**：Stage 3.4 的主源遮蔽、高斯测量噪声与锚点延迟全部仅施加于已冻结 `V-E5-LagCap` 模型的测试输入，**零训练集再拟合、严禁对 `N=1` 的 `LOF/TT` 人工复制扩增**；真正的核电类别/样本扩增必须回到 PCTRAN / RELAP5 机理仿真器重跑物理瞬态。
2. **明确承认的四大真实工程边界**（为下一阶段课题落地指明方向）：
   - **粗采样时间混叠上限**：`dt = 10 s` 采样步长慢于 `LOF` 保护停堆（`101.5 s`）与 `TT` 排汽阀开启（`<10 s`），高时间分辨率（`≤1 s`）采集是突破 `LOF/TT` 极早期分辨与数据驱动因果发现的物理前提；
   - **单点传感器冗余瓶颈**：`LLB (WLD)`、`LOCA/LOCAC (VOL)`、`LR (TBLD)`、`SLBIC (WSTA)` 在 70 维零泄漏表内缺乏同区冗余首发测点，盲蔽后退化至下游症状；
   - **零稳态本底辐射通道的抗噪拐点**：`0.1% → 0.5%` 工业测量噪声下，微漏工况的早期微弱信号易被淹没，工程部署需配套时序去噪/多步确认检测器；
   - **单一仿真器外推限制**：当前全部验证仍限定于满功率（100% IC #1）单源 NPPAD PCTRAN 仿真，尚未覆盖变功率瞬态、并发双源故障与真实核电机组实测数据。

---

## 五、Stage 1–3 核心产物索引

- **Stage 1**：[docs/stage1/README.md](../stage1/README.md)、[src/stage1/run_stage1.py](../../src/stage1/run_stage1.py)、`outputs/stage1/stage1_acceptance_report.md`
- **基础物理图谱**：[src/graph/build_full_plant_graph.py](../../src/graph/build_full_plant_graph.py)、[src/graph/build_variable_causal_graph.py](../../src/graph/build_variable_causal_graph.py)
- **Stage 2 (`E1–E5.1`)**：[docs/stage2/README.md](../stage2/README.md)、[docs/stage2/reference_slide_comparison_and_count_audit.md](../stage2/reference_slide_comparison_and_count_audit.md)、[src/stage2/run_e5_1.py](../../src/stage2/run_e5_1.py)
- **Stage 3 (`S3.0–S3.5`)**：[docs/stage3/README.md](./README.md)、[s3_0_var96_to_var70_construction.md](./s3_0_var96_to_var70_construction.md)、[s3_1_var70_notes.md](./s3_1_var70_notes.md)、[s3_2_graph_source_notes.md](./s3_2_graph_source_notes.md)、[s3_3_window_leak_audit.md](./s3_3_window_leak_audit.md)、[s3_4_robustness_notes.md](./s3_4_robustness_notes.md)、[build_s3_5_final_overview.py](../../src/stage3/build_s3_5_final_overview.py)
