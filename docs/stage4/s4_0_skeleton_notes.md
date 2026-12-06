# Stage 4.0 实验记录 — 全量 100 项测点台账、最小工艺先验骨架与零泄漏结构冻结

> **冻结日期**：2026-12-06  
> **协议版本**：`stage4.0-v1.0`  
> **上游数据锁定**：`thu-inet/NuclearPowerPlantAccidentData@a8d54ed0ed2c037bd39938d51f46c8f0df94b002`  
> **执行脚本**：[s4_config.py](../../src/stage4/s4_config.py)、[freeze_s4_skeleton.py](../../src/stage4/freeze_s4_skeleton.py)  
> **冻结产物**：`data/processed/stage4/{measurement_registry.csv, region_interfaces.csv, candidate_edge_audit.csv, train533_baseline_var86.json, s4_manifest.json}`、`outputs/stage4/s4_0_freeze_report.md`

---

## 一、全量 100 项测点台账与 86 维零泄漏在线池

严格区分**物理可观测边界还原**（仅剔 `TIME`、10 个现实不可直测的破口/派生仿真量与 3 个非均匀导出列）与**算法自然筛选**（全盘保留 86 个零泄漏物理变量接入在线池，不按前 60 s 方差人为提前裁切）：

| 可观测分组 | 列数 | 是否接入 86 维在线池 | 具体构成与说明 |
| --- | ---: | :---: | --- |
| `active_70` | **70** | 是 | 早期 60 s 主窗活跃常规热工/核测/辐射仪表（与 Stage 3 70 维口径完全对齐） |
| `late_safety_6` | **6** | 是 | 合法常规安全系统仪表：`LVCR, QFCL, QRHR, WCFT, WLPI, WUP` |
| `severe_accident_10` | **10** | 是 | 严重事故晚期量：`CNH2, FRCL, FRZR, MCRT, MDBR, MGAS, MH2, TCRT, TDBR, TSLP` |
| `forbidden_leak_10` | **10** | **否** | 细分 3 档取证（详见下节）：6 直接破口流/积分 + 1 事前配置泄漏（`HLW`）+ 3 仿真内部累计积分器 |
| `metadata_time_1` | **1** | **否** | `TIME` 纯时间轴索引 |
| `nonuniform_3` | **3** | **否** | `WPCS, WPMU, WPFW`（经盘面直查仅见于 `SLBIC/1..25.csv`，其余 98% 轨迹不存在） |
| **合计** | **100** | **86 维在线池** | **100/100 逐列可溯源登记完成** |

### 10 个排除列的三档取证依据（NPPAD Table 2 + 工程可测性 + 全库 18 类实测）

> 说明：Qi et al. (*Scientific Data* 2022, 9:766) 原文及上游 `README.md` Table 2 如实导出全部 97 列，并未标注“作弊列”；以下排除判定基于 **官方 Table 2 物理定义 + 真实压水堆仪表可测性 + 全库 18 类 CSV 实测取证**：

1. **`forbidden_direct_break_6`（6 列：`WTRA, WTRB, WLR, WFLB, WBK, MBK`）**：现实核电厂无法在随机管道/传热管破口截面安装流量计或破口总质量积分表；全库 18 类实测显示 `WTRA` 仅 `SGATR` 100/100 非零、`WTRB` 仅 `SGBTR` 110/110 非零、`WFLB` 仅 `FLB` 100/100 非零、`WLR` 仅 `LOCA/LOCAC` 非零、`WBK/MBK` 仅 4 个壳内破口类非零，实质直接泄露故障标签；
2. **`forbidden_prefault_leak_1`（1 列：`HLW`）**：Table 2 ID 21（`Spec Enthalpy RCS leak`），无破口时现实无此传感器；实测发现 `LOCA/1.csv` 故障在 `t=100 s` 后才注入，但 `HLW` 在 **`t=10.0 s`（事故注入前 90 秒）**就已从 `1290.27 kJ/kg` 跳变至热段比焓 `1501.30 kJ/kg`（而 `LOCAC` 与 `SGATR` 保持 `1290.19 kJ/kg`），构成严峻的**事前配置标签泄漏**；
3. **`forbidden_sim_integrator_3`（3 列：`EBK, RBLK, SGLK`）**：仿真器内部累计能量/质量积分器（现实无对应总称重/总能量积分仪表）；实测 `EBK` 全库 18 类全时段恒 `0.0`，`RBLK` 连 `Normal/1.csv` 正常工况都从 `0.67 kg` 随运行时间线性爬升至 `4014.58 kg`，`SGLK` 在 `SGATR/SGBTR` 为 `0` 而在 `Normal/LR` 持续累加。

---

## 二、16 个晚期/严重事故测点在 `train_533` 上的自然活跃验证（零 `dev/test` 窥视）

仅基于 `train_533`（533 条轨迹）计算 `60 s (110–160 s)` 与 `600 s (110–600 s)` 偏离统计，直观验证不靠人工裁切时它们如何表现：
- **60 s 短窗**：全部 16 列在 `train_533` 上均为 **`0/533`（0 组）**，天然保持静默；
- **600 s 长窗**：
  - 合法常规测点 **`LVCR`** 自然觉醒：**`89/533` 条轨迹（46 个同源组）**、最大偏离 `6.6727 m`；`WCFT` 激活 `3/533`（3 组）、`WLPI` 激活 `1/533`（1 组）；
  - 严重事故量中 `CNH2 / FRZR / MH2 / TDBR / TSLP` 仅在最严重大破口偶发激活 **`4/533`（4 组）**，其余 5 列（`FRCL, MCRT, MDBR, MGAS, TCRT`）仍为 **`0/533`**——为 `S4.2` 跨组最低活跃组数门槛的自然过滤提供了干净基线。

---

## 三、最小工艺先验骨架：50 条区域接口与 7,310 对候选边分层审计

1. **区域接口表（`region_interfaces.csv`，共 50 条）**：
   - `confirmed_normal_interface`（**43 条**）：严格溯源至 Qi et al. (2022) Fig. 1 / Fig. 2 / Fig. 4 及压水堆常规控制/辐射监测设计，显式区分**正常正向流**与**物理反馈方向**（如 `PRZR ↔ RCS_BULK/CORE`、`TURB_COND → ST_A/ST_B` 背压反馈、`SG_A/B → FW_A/B` 三冲量水位反馈、`CONT/ST/TURB_COND/CVCS → RAD_ENV` 设计辐射监测）；
   - `accident_hypothesis`（**6 条**）：`RCS_BULK → CONT`、`RCS_BULK → RAD_ENV`、`SG_A → RAD_ENV`、`SG_B → RAD_ENV`、`ST_A → CONT`、`FW_B → CONT`——明确标为**事故机理假设**，不混入主骨架，在附加对照中由数据检验；
   - `severe_accident_interface`（**1 条**）：`CORE → CONT`（仅适用于严重事故熔融/产氢阶段）。
2. **86 维全量候选边审计（`candidate_edge_audit.csv`，`86 × 85 = 7,310` 对；同步兼容 70 维 `4,830` 对）**：
   - `allow_main_skeleton`：**`1,846` 对（25.3%）**（70 维：`1,247` 对，25.8%）— 最小正常工艺骨架允许空间；
   - `allow_accident_hypothesis_control`：**`402` 对（5.5%）**（70 维：`174` 对，3.6%）— 事故机理假设附加对照空间；
   - `exclude_explicit_forbidden`：**`1,473` 对（20.2%）**（70 维：`791` 对，16.4%）— 仅有明确物理禁边证据（被动辐射反向、A/B 独立支路无直连管路、安全壳腔室严重事故沉降量反向）；
   - `unknown_unverified`：**`3,589` 对（49.1%）**（70 维：`2,618` 对，54.2%）— 资料未覆盖关系，不静默禁用，供附加对照检查。

---

## 四、零泄漏结构核对结论

`s4_manifest.json` 全部自动化断言一次性通过：`test_178` 建图输入为 `0`、`dev_180` 建图输入为 `0`、事故标签/注入位置/严重度为 `0`、10 个破口/派生作弊量入池为 `0`、Stage 3 `ZL27` 硬编码入主骨架为 `0`、`active_70 ⊂ pool_86` 严格成立。
