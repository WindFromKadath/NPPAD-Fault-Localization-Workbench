# Stage 3.0 — 96 → 70 变量点构造、70 维物理因果图投影与双口径真值冻结记录

> **记录日期**：2026-12-05  
> **协议版本**：`stage3.0-v1.0` / 70 维图版本 `pctran-3loop-var70-zero-leak-v1.0`  
> **关联代码与冻结产物**：
> - 配置与冻结流水线：[src/stage3/s3_config.py](../../src/stage3/s3_config.py)、[src/stage3/freeze_s3.py](../../src/stage3/freeze_s3.py)
> - 冻结清单与图产物：`data/processed/stage3/var96_to_var70_audit.csv`、`data/processed/stage3/var70_phys_graph_v1.json`、`data/processed/stage3/var70_root_truth_v1.json`、`data/processed/stage3/train_steady_baseline_var70.json`
> - 自动冻结报告：`outputs/stage3/s3_0_freeze_report.md`

---

## 一、原始 100 列 → 96 个标准运行变量 → 70 个零泄漏活跃变量点构造漏斗

公开 NPPAD 原始仿真 CSV（`thu-inet/NuclearPowerPlantAccidentData`, commit `a8d54ed0ed2c037bd39938d51f46c8f0df94b002`）中累计出现 **100 个列名**：

1. **先剥离 4 个非标准过程变量列（`100 → 96`）**：
   - `TIME`（1 列）：仿真时间戳元数据；
   - `WPCS, WPMU, WPFW`（3 列）：仅在 `SLBIC/1.csv..25.csv` 中额外出现的非均匀列，其余 1,192 条轨迹均不存在。
   - 余下 **`96` 个标准运行仿真变量**，与仓库内既有 96 变量图 [variable_causal_graph_96_v1.json](../../data/processed/variable_causal_graph_96_v1.json)（`pctran-3loop-var96-causal-v1.1`）严格 1 对 1 对齐。
2. **再通过两层严格防泄漏与活跃性审查（`96 → 70`，剔除 `26` 个变量）**：
   - **第一层：防故障信息泄漏硬过滤（`-10` 个变量）**——不仅涵盖 Stage 1 标记的 7 个直接破口列，还在 Stage 2/3 收紧剔除了 3 个破口派生积分/比焓列（`HLW, SGLK, RBLK`），确保 0 个仿真内部作弊量进入输入；
   - **第二层：`train_533` 主窗（`110–160 s`）零方差恒定过滤（`-16` 个变量）**——严格仅在训练集 `train_533`（533 条轨迹）上统计，剔除在早期 60 s 窗内最大偏离严格为 `0.0` 的严重事故后段量与未激活量（未触碰 `dev_180` 与 `test_178`）。
   - 最终锁定 **`70` 个零泄漏常规活跃变量点**，覆盖压水堆全部 18 个物理区域（零孤立区域、零泄漏变量）。

---

## 二、被剔除的 26 个变量点逐项明细账

### 1. A 类：直接破口 / 泄漏仿真内部流量（`5` 个，严格禁用）

| 变量 | 原属区域 | 物理含义与剔除理由 |
| --- | :---: | --- |
| `WTRA` | `SG_A` | SG-A 传热管破口直测泄漏流量（仿真内部量，真实核电常规仪表不可直测） |
| `WTRB` | `SG_B` | SG-B 传热管破口直测泄漏流量（仿真内部量） |
| `WLR` | `RCS_BULK` | 一回路主冷却剂 LOCA 破口直测流量（仿真内部量） |
| `WBK` | `CONT` | 进入安全壳的破口总直测流量（仿真内部量） |
| `WFLB` | `FW_B` | 主给水管线破口直测流量（仿真内部量；剔除后 `FLB` 早期 60s 给水侧零信号） |

### 2. B 类：由破口流量积分 / 定义派生的泄漏量（`5` 个，严格禁用）

| 变量 | 原属区域 | 物理含义与剔除理由 |
| --- | :---: | --- |
| `MBK` | `CONT` | 破口累计质量积分（由 `WBK` 积分派生） |
| `EBK` | `CONT` | 破口累计能量积分（由 `WBK/HLW` 积分派生） |
| `HLW` | `RCS_BULK` | 一回路破口流体比焓（仅在破口模型内部定义） |
| `SGLK` | `TURB_COND` | 蒸汽发生器累计总泄漏质量（由 `WTRA/WTRB` 积分派生） |
| `RBLK` | `CONT` | 安全壳累计总外泄质量（由安全壳泄漏模型积分派生） |

### 3. C1 类：严重事故后段恒定量（`10` 个，`train_533` 主窗 `max_dev == 0.0`）

| 变量集合 | 原属区域 | 早期 60s 恒定值与剔除理由 |
| --- | :---: | --- |
| `FRCL, FRZR, TSLP`（3 个） | `CORE` | 包壳破损份额（`0.0`）、锆水氧化份额（`0.0`）、堆芯支承板温度（`50.0`），早期定位窗内无激活 |
| `TDBR, MDBR, MCRT, TCRT, MGAS, MH2, CNH2`（7 个） | `CONT` | 碎片/熔融物温度（`50.0`）与质量（`0.0`）、产气与安全壳氢气（`0.0`），仅严重事故堆芯熔化后段激活 |

### 4. C2 类：后段投入 / 早期未激活恒定量（`6` 个，`train_533` 主窗 `max_dev == 0.0`）

| 变量 | 原属区域 | 早期 60s 恒定值与剔除理由 |
| --- | :---: | --- |
| `WUP` | `PRZR` | 稳压器泄压/波动阀流量（早期 60s 恒为 `0.0`） |
| `LVCR` | `CORE` | 堆芯液位（早期 60s 恒为 `7.9249 m`，无偏离） |
| `QRHR` | `ECCS_RHR` | 余热排出换热量（仅停堆冷却后段投入，早期恒为 `0.0`） |
| `WCFT` | `ECCS_RHR` | 安注箱/蓄压器注入流量（仅低压大破口后段投入，早期恒为 `0.0`） |
| `WLPI` | `ECCS_RHR` | 低压安注流量（仅失压后段投入，早期恒为 `0.0`） |
| `QFCL` | `CONT` | 安全壳风机冷却器换热量（早期恒为 `0.0`） |

---

## 三、保留的 70 个变量点完整构造清单（按 18 物理区域 `v1.2-ccpg` + MFM 角色）

在保留的 70 个变量上，同步施加三项结构化工程标注：
1. **CCPG Table A1 辐射解耦（`v1.2-ccpg`）**：将原混居在 `CONT` 的 `RM1` 与原混居在 `TURB_COND` 的 `RM2, RM3` 统一划归 `RAD_ENV`（与 `RM4` 共同构成独立辐射监测节点）；
2. **PCTRAN 几何环路尺度归一化（`loop_scale_divisor`）**：集总 B 环路流量/功率量（`WRCB, WFWB, WSTB, QMGB, WRLB`）除以 `2.0`，三环路堆芯总热功率（`QMWT`）除以 `3.0`，消除 A/B 不对称几何偏置；
3. **MFM 通用工程功能角色分类（7 类）**：`ordinary_process_state`（46）、`radiation_env_monitor`（9）、`compensatory_actuator`（6）、`adjuster_process_state`（4）、`primary_coolant_activity`（2）、`relief_valve_guard`（2）、`load_and_trip_interlock`（1）。

| 物理区域（`v1.2-ccpg`） | 通道数 | 保留变量点（标注非 1x 除数与特殊 MFM 角色） |
| --- | ---: | --- |
| `CORE`（堆芯） | `15` | `TAVG`, `QMWT` (`/3`), `DNBR`, `RHBR`, `RHMT`, `RHFL`, `RHRD`, `RH`, `PWNT`, `PWR`, `TFSB`, `TFPK`, `TF`, `TPCT`, `RRCO` |
| `PRZR`（稳压器） | `6` | `P` *(Adjuster)*, `LVPZ` *(Adjuster)*, `HUP` *(Adjuster)*, `TSAT` *(Adjuster)*, `WSPY` *(Actor)*, `HTR` *(Actor)* |
| `HL_A / HL_B`（热段 A/B） | `2 + 2` | `THA, SCMA`；`THB, SCMB` |
| `CL_A / CL_B`（冷段 A/B） | `3 + 3` | `TCA, WRCA, RRCA`；`TCB, WRCB` (`/2`), `RRCB` |
| `RCS_BULK`（一回路集总） | `4` | `VOL`, `VOID`, `RC87` *(Primary Activity)*, `RC131` *(Primary Activity)* |
| `SG_A / SG_B`（蒸发器 A/B） | `4 + 4` | `PSGA, LSGA, QMGA, NSGA`；`PSGB, LSGB, QMGB` (`/2`), `NSGB` |
| `FW_A / FW_B`（给水 A/B） | `1 + 1` | `WFWA`；`WFWB` (`/2`) |
| `ST_A / ST_B`（主蒸汽 A/B） | `2 + 2` | `WSTA`, `WRLA` *(Relief Guard)*；`WSTB` (`/2`), `WRLB` (`/2`, *Relief Guard*) |
| `TURB_COND`（汽机/凝汽器） | `1` | `TBLD` *(Load & Trip Interlock)* |
| `CVCS`（化容系统） | `3` | `WLD` *(工艺流)*, `PPM`, `WCHG` *(Actor)* |
| `ECCS_RHR`（安注/余热） | `3` | `TKLV`, `WHPI` *(Actor)*, `WECS` *(Actor)* |
| `CONT`（安全壳热工） | `5` | `PRB`, `PRBA`, `TRB`, `LWRB`, `WCSP` *(Actor)* |
| `RAD_ENV`（辐射与外排监测） | `9` | `RM1` *(原 CONT)*, `RM2` *(原 TURB)*, `RM3` *(原 TURB)*, `RM4`, `STRB`, `STSG`, `STTB`, `DTHY`, `DWB` |
| **合计（18 物理区域）** | **`70`** | **0 个禁列、0 个恒定量、18 个区域全覆盖** |

---

## 四、96 变量因果图 → 70 变量零泄漏物理因果图投影审计

从既有的 `variable_causal_graph_96_v1.json`（`173` 条物理机制边 = `97` 区内 + `76` 跨区；**同步剥离 652 条 Stage 1 SGTR 专用经验边**以防场景偏置）向 70 个保留变量投影：

1. **原始直接投影（`173 → 109` 条有向物理边）**：
   - 保留 **`109`** 条物理机制边（`57` 区内 + `52` 跨区），以及 `24` 条对称 A/B 辅助边（剔除了 `WTRA ↔ WTRB` 这 1 对泄漏边）；
   - 共剔除 `64` 条物理边：其中 **`37`** 条因触及 10 个泄漏变量（`20` 区内 + `17` 跨区）、**`27`** 条因触及 16 个恒定变量（`20` 区内 + `7` 跨区）；
   - **暴露的断链问题**：原始 109 边投影后出现 **`3` 个弱连通分量（大小 `[64, 5, 1]`）**：
     - 1 个孤立节点：`HUP`（原连边 `WUP→HUP` 与 `HUP→EBK` 分别触及恒定量 `WUP` 与禁列 `EBK`）；
     - 1 个 5 节点安全壳孤岛：`{PRB, TRB, PRBA, LWRB, WCSP}`（因原 LOCA 破口链 `WLR→WBK→PRB/TRB` 被泄漏剔除切断）；
     - 同时 SGTR 跨边界辐射链 `WTRA/WTRB → RM2/RM3` 也被泄漏剔除切断。
2. **显式零泄漏可观测边界桥接层（`stage3_zero_leak_bridge`, `+10` 条边）**：
   - 为保持完全可审计性，不篡改原有边层，而是单独新增 `stage3_zero_leak_bridge` 层补齐 10 条物理可观测边界边：
     - 消除孤立点（1 条）：`P → HUP`（稳压器饱和压力决定汽空间饱和比焓）；
     - 恢复 SGTR 零泄漏辐射边界（6 条，对应 CCPG Table A4）：`NSGA → RM2/RM3`、`LSGA → RM3`、`NSGB → RM2/RM3`、`LSGB → RM3`；
     - 恢复 LOCA 零泄漏安全壳/辐射边界（3 条）：`VOL → PRB`、`VOL → TRB`、`VOL → RM1`。
3. **最终 70 维物理图拓扑不变量（`var70_phys_graph_v1.json`）**：
   - **节点数**：`70`；**有向物理边**：`119`（`57` 区内 + `52` 跨区 + `10` 零泄漏边界桥接）；**孤立点**：**`0`**；**弱连通分量**：**`1`**（`[64, 5, 1] → [70]` 完整贯通）；
   - **Tarjan 强连通分量（SCC）**：共 `41` 个，其中非平凡闭环仍精准维持原有 **`2` 个**（**未引入任何新的虚假环路**）：
     - `28` 节点一/二回路强耦合热工-核功率主闭环（`TAVG, P, LVPZ, PWNT, QMGA/B, WSTA/B, TBLD, WFWA/B, ...`）；
     - `3` 节点安全壳喷淋反馈闭环（`PRB ↔ WCSP ↔ TRB`）；
     - 其余 **`39` 个变量为严格无环单点**（含核心源变量 `RHRD, WLD, VOL, NSGA, NSGB, WRCA` 及全部 `RAD_ENV` 监测变量）。
   - **Top-5 度数枢纽节点**：`P`（11）、`TAVG`（10）、`VOL`（8）、`QMGA`（7）、`QMGB`（7）。

---

## 五、冻结双口径变量级真值表与跨轨迹稳态兜底基线

1. **双口径变量真值（`var70_root_truth_v1.json`，零测试集窥视，全部在 `train_533 + dev_180` 核实 100% 落在 70 维白名单内）**：
   - `RW / RI` (`CORE`)：主集合 `{RHRD, RH}`，最严单变量 **`RHRD`**；
   - `LLB` (`CVCS`)：主集合 `{WLD}`，最严单变量 **`WLD`**；
   - `LR` (`TURB_COND`)：主集合 `{TBLD}`，最严单变量 **`TBLD`**；
   - `SLBIC` (`ST_A`)：主集合 `{WSTA}`，最严单变量 **`WSTA`**；
   - `LOCA / LOCAC` (`RCS_BULK`)：主集合 `{VOL, VOID}`，最严单变量 **`VOL`**；
   - `SGATR` (`SG_A`)：主集合 `{NSGA, LSGA, PSGA}`，最严单变量 **`NSGA`**；
   - `SGBTR` (`SG_B`)：主集合 `{NSGB, LSGB, PSGB}`，最严单变量 **`NSGB`**；
   - 单独登记 3 类参考：`LOF → {WRCA, RRCA} (WRCA)`、`TT → {TBLD} (TBLD)`、`FLB → {WFWA, WFWB} (WFWB)`（供 `S3.3` 反事实审计与 `S3.4` 边界验证）。
2. **`train_533`-only 跨轨迹稳态基线（`train_steady_baseline_var70.json`）**：
   - 严格仅聚合 `train_533` 故障前 `10–100 s` 稳态点，冻结 70 个变量的跨轨迹稳态均值与兜底标准差，专供 `S3.4` 解决 `TT_001`（无故障前段）在线标准化退化问题。
