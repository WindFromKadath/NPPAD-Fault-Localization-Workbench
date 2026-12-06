# Stage 4.2 实验记录与 Stage 4 全流程剪切算法实现细则

> **完成日期**：2026-12-06  
> **协议版本**：`stage4.0-v1.0`  
> **执行脚本**：[s4_ranker.py](../../src/stage4/s4_ranker.py)、[run_s4_2_stability_orientation.py](../../src/stage4/run_s4_2_stability_orientation.py)  
> **冻结与输出产物**：`data/processed/stage4/s4_2_frozen_graphs.json`、`outputs/stage4/s4_2_stability_report.md`、`outputs/stage4/s4_2_dev_sweep.json`、`outputs/stage4/s4_2_edges_*.csv`、`outputs/stage4/s4_2_value_equiv_candidates.csv`  
> **零测试泄漏纪律**：全部自举重采样、定向与值等价计算仅用 **`train_533`**；全部门槛与剪切选择仅用 **`dev_180`**；**`test_178` 全程未加载**。

---

## 一、`S4.2` 核心实测结果（`train_533` 自举 + `dev_180` 粗扫冻结）

`dev_180` 同先验无图基线（86 维 6 点主窗，含 MFM 角色先验，与 Stage 2/3 严格对齐 `[10.0, 100.0] s` 参考窗）：`Strict Hit@1 = 0.4333`、`MRR = 0.5320`。

| 候选空间 | 剪切模式 | `dev_180` 冻结 (`τ_stab`, `g_min`) | 有向边数（时序 + 工程 → 终态） | 未定向边数 | 终态非平凡 SCC | `dev_180 Strict Hit@1` | `dev_180 Hit@3 / MRR` |
| --- | --- | :---: | :---: | ---: | :---: | ---: | :---: |
| `full_unconstrained_86` | `P0_raw_stable` | `(0.80, 5)` | `1483 + 0 →` **1483** | `2104` | `[9]` | **`0.0000`** | `0.0611 / 0.0777` |
| `full_unconstrained_86` | `P1_scc_acyclic` | `(0.80, 5)` | `1483 + 0 →` **1464** | `2104` | `DAG (0 环)` | **`0.0000`** | `0.0611 / 0.0781` |
| `full_unconstrained_86` | `P2_sink_acyclic` | `(0.70, 5)` | `1515 + 0 →` **291** | `2113` | `DAG (0 环)` | **`0.3222`** | `0.5444 / 0.4725` |
| `not_explicit_forbidden` | `P0 / P1` | `(0.80, 5)` | `1287 + 0 →` **1287** | `1821` | `DAG (0 环)` | **`0.0000`** | `0.0778 / 0.0820` |
| `not_explicit_forbidden` | `P2_sink_acyclic` | `(0.70, 5)` | `1317 + 0 →` **281** | `1822` | `DAG (0 环)` | **`0.3222`** | `0.5444 / 0.4723` |
| `main_skeleton_only` | `P0 / P1` | `(0.70, 5)` | `342 + 18 →` **360** | `634` | `DAG (0 环)` | **`0.3111`** | `0.4500 / 0.3885` |
| `main_skeleton_only` | `P2_sink_acyclic` | `(0.80, 30)` | `323 + 13 →` **43** | `623` | `DAG (0 环)` | **`0.4333`** | `0.5444 / 0.5325` |
| `main_skeleton_plus_hyp` | `P0 / P1` | `(0.80, 5)` | `399 + 54 →` **453** | `692` | `DAG (0 环)` | **`0.3778`** | `0.5389 / 0.4559` |
| **`main_skeleton_plus_hyp`** | **`P2_sink_acyclic`** | **`(0.90, 30)`** | **`355 + 52 → 122`** | **`688`** | **`DAG (0 环)`** | **`0.5889`** | **`0.9667 / 0.7572`** |

**四项核心发现**：
1. **纯数据 + 同源组自举（0 工艺骨架）依然坍塌**：即使经过 `B=200` 自举，无骨架 `P0/P1` 仍有 `1,464–1,483` 条高稳定伪传播边，`dev_180` 跌至 **`0.0000`**；即便叠加 `P2` 末端边界剪枝，无骨架空间（`291` 边）也只有 **`0.3222`**（明显低于无图基线 `0.4333`）——定量证明没有工艺接口约束时，数据稳筛本身无法救活纯数据建图。
2. **必须同时具备「工艺接口约束 + 事故释放边界假设 + 末端监测边界剪切（`P2`）」才能突破无图基线**：在 `main_skeleton_plus_hyp` + `P2_sink_acyclic`（`τ_stab=0.90, g_min=30`，完全不用事故标签和 `ZL27` 边表）下，边数从 `7,310` 逐层剪切至 **`122` 条无环有向边**，`dev_180 Strict Hit@1` 跃升至 **`0.5889`**（`+15.56 pp` vs 无图、`+58.89 pp` vs 纯数据，`Hit@3` 飙升至 **`0.9667`**、`MRR = 0.7572`）。
3. **长短窗边集差异清晰可审计**：在 `600 s` 长窗下，统一冻结门槛后 `P1` 仅新增一条晚期合法边 `TKLV → LVCR`（`P2` 末端边界图严格新增 `0` 条晚期干扰边），证明全量 86 维接入在长短窗下都完全可控。
4. **独立值等价匹配对照（对标川大第 10 页）**：在严格核对同单位、同物理量、同已知环路倍率（`1x/2x/3x`）且排除零方差死通道后，共检出 **`20` 对**真动态值等价连线：`12` 对为 A/B 对称镜像（如 `WRLA↔WRLB`、`THA↔THB`、`TCA↔TCB`、`WRCA↔WRCB`）、`4` 对为同区冗余测点（如 `TF↔TFPK`）、`4` 对为跨区守恒比例（如 `RRCA/RRCB↔RRCO`）——证实值等价匹配在 NPPAD 宏观集总物理量上主要发现**同物理量对称/冗余关系**，无法替代跨物理量（压力/液位 → 辐射）故障传播边。

---

## 二、Stage 4 全流程「剪切算法」逐阶段实现细则（`S4.0 → S4.4`）

整个 Stage 4 的结构学习本质上是一个 **五级漏斗式剪切与验证流水线（`7,310 → 2,248 → 655 → 400 → 124`）**，每一层的剪切规则、输入边界与代码实现完全解耦可追溯：

### 第 1 层（`S4.0`）：物理可观测边界还原与工艺骨架静态剪切
- **实现文件**：[s4_config.py](../../src/stage4/s4_config.py)、[freeze_s4_skeleton.py](../../src/stage4/freeze_s4_skeleton.py)
- **节点层剪切（`100 → 86`）**：
  - 全部 97 标准列 + 3 个 `SLBIC/1..25` 非均匀列共 100 项入账；
  - **仅按物理可观测性硬裁切**：剔除 `TIME`（1）、`nonuniform_3`（3）及经 Table 2 + 全库 18 类实测取证的 `forbidden_leak_10`（6 直接破口流 + 1 事前泄漏 `HLW` + 3 仿真积分器）；
  - **零人工活跃度裁切**：全盘保留 `86` 个零泄漏物理变量（`70` 早期活跃 + `6` 晚期安全 + `10` 严重事故晚期）。
- **边空间静态剪切（`86 × 85 = 7,310` 对 → 4 层审计表）**：
  1. `exclude_explicit_forbidden`（`1,473` 对，20.2%）：仅排除有明确物理/工程反证的方向——① 场外剂量 `DTHY/DWB` 反向；② 被动辐射监测 `RM1–RM4/STRB/STSG/STTB` 驱动热工水力；③ A/B 独立支路跨侧直连（无物理管路）；④ 安全壳严重事故腔室沉降量反向驱动正常环路；
  2. `allow_main_skeleton`（`1,846` 对，25.3%）：同区域兼容测点 + 43 条可溯源正常工艺/控制/监测接口（含正向流与物理反馈）；
  3. `allow_accident_hypothesis_control`（`402` 对，5.5%）：6 条事故机理假设接口（如 `SG_A/B → RAD_ENV`、`RCS_BULK → CONT/RAD_ENV`、`ST_A/FW_B → CONT`）+ 1 条严重事故接口（`CORE → CONT`），显式隔离便于对照；
  4. `unknown_unverified`（`3,589` 对，49.1%）：资料未覆盖关系，不静默删除，留入 `not_explicit_forbidden` 空间检验其影响。

### 第 2 层（`S4.1`）：`train_533` 全量统一统计初筛与反序/静默剪切
- **实现文件**：[build_s4_1_candidates.py](../../src/stage4/build_s4_1_candidates.py)
- **特征提取**：仅在 `train_533` 上，对每条轨迹 $i$ 和变量 $x \in \text{var86}$，以事故前稳态 `0..100 s` 估计 $(\mu_{i,x}, \sigma_{i,x})$，用冻结下限 $s_{i,x} = \max(\sigma_{i,x}, \text{floor}_x)$ 计算标准化偏离 $z_{i,x}(t_k)$，取首次越过 `3.0σ` 的步号 $k_{i,x}$（未越限记 `-1`）。
- **统一六段式自然淘汰剪切**（同时扫描 `60 s (6pt)` 与 `600 s (50pt)`）：
  1. `co_groups == 0` → `eliminated_silent_no_coactive`（60 s 下 16 个晚期/严重事故测点 100% 自动静默，使 86 维与 70 维严格等价）；
  2. `co_groups < 5` → `eliminated_insufficient_groups`（600 s 下自动滤除仅 1–4 组偶发激活的 `WCFT/WLPI/CNH2/FRZR/MH2/TDBR/TSLP`）；
  3. `cooc_F1 < 0.10` → `eliminated_weak_cooccurrence`；
  4. `rev_all > fwd_all` → `eliminated_reversed_temporal`（反序淘汰）；
  5. `same_frame_ratio >= 0.80` 或非同帧 `< 3` → `candidate_simultaneous_undirected`（诚实留作同帧未定向）；
  6. 其余且 `fwd_strict (0 < k_v - k_u <= 5) >= 3` → `candidate_directed_temporal`。

### 第 3 层（`S4.2`）：同源组自举稳定筛边、审慎定向与三级拓扑剪切
- **实现文件**：[run_s4_2_stability_orientation.py](../../src/stage4/run_s4_2_stability_orientation.py)
- **3.1 同源严重度组整组自举（Cluster Bootstrap，`B = 200`）**：
  - 按 `train_533` 的 367 个独立 `group_id` 整组有放回重采样 $B=200$ 次（避免同源严重度相邻轨迹独立抽样导致的虚高稳定性）；
  - 对每条候选边同时计算两项稳定性指标：
    $$\pi_{\text{assoc}}(u, v; g_{\min}) = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}\!\left[\text{grp\_slots}_b \ge g_{\min} \land \text{F1}_b \ge 0.10\right]$$
    $$\pi_{\text{dir}}(u \to v; g_{\min}) = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}\!\left[\text{assoc}_b \land \text{same\_ratio}_b < 0.80 \land \text{fwd\_strict}_b \ge 3 \land \frac{\text{fwd}_b}{\text{fwd}_b + \text{rev}_b} \ge 0.60\right]$$
- **3.2 双轨审慎定向（Prudent Orientation）**：
  - **轨道 1（纯时序定向 `directed_by_temporal_bootstrap`）**：$\pi_{\text{dir}}(u \to v) \ge \tau_{\text{stab}}$（适用于全部 4 个空间）；
  - **轨道 2（工程单向确认定向 `directed_by_engineering_unidir`）**：仅在骨架空间中启用，当且仅当 $\pi_{\text{assoc}}(u, v) \ge \tau_{\text{stab}}$、骨架登记了独立单向工程约束且反向边不在骨架内、同时数据呈 `10 s` 同帧（`same_ratio >= 0.80`）或零反序（`rev_all == 0`）时，赋予该单向方向（如 `WLD→RM4`、`RM1→STRB`、`VOL→RM1`）；
  - **未定向诚实保留**：满足 $\pi_{\text{assoc}} \ge \tau_{\text{stab}}$ 但不满足上述两轨（如双向反馈、同区热工同帧耦合）者，导出至 `undirected_edges`，绝不强塞入有向排序图。
- **3.3 三级拓扑剪切对照（在 `dev_180` 上按 `(Strict Hit@1, MRR, -|E|)` 冻结）**：
  - **`P0_raw_stable`（无拓扑剪切）**：保留全部稳定定向边（含热工闭环）；
  - **`P1_scc_acyclic`（Tarjan SCC 闭环剪切）**：对有向图做 Tarjan 强连通分量分解，剪除全部环内边（仅保留 `SCC(u) != SCC(v)` 的跨分量无环边）；
  - **`P2_sink_acyclic`（末端边界/监测汇点 + 无环剪切）**：利用 `S4.0` 测点字典预先登记的子系统角色（零事故标签），仅保留指向下游被动监测/安全壳边界汇点（`v ∈ RAD_ENV ∪ CONT`）的稳定有向边再做 Tarjan 无环剪切，一次性剥离一/二回路内部强耦合热工反馈回流（在 `main_skeleton_plus_hyp` 下将 `407` 条稳定有向边精准剪切至 **`122` 条 DAG 边**，把 `dev_180` 从 `0.3778` 拉升至 **`0.5889`**、`Hit@3 = 0.9667`）。
- **3.4 值等价匹配独立对照**：仅在同单位、同物理量、已核对环路倍率（`1x/2x/3x`）且非恒定死通道的信号对上，按 `rel_diff_lag0 ≤ 5%` 且 `r ≥ 0.90` 筛出 20 对候选连线单列留档。

### 第 4 层（`S4.3`，待运行）：固定排序器配对消融与随机图照妖镜
- **核心设计**：固定 86 维在线空间（同步校验 70 维一致性）、6 点主窗（+ 600 s 长窗）与冻结 `V-E5-LagCap` 排序器，只切换 `S4.2` 冻结图输入，一次回归对比：
  1. 无图（同先验） / 2. 纯数据稳筛图（`full_unconstrained_86`） / 3. 最小骨架稳筛图（`main_skeleton_only`） / 4. 最小骨架+事故假设稳筛图（`main_skeleton_plus_hyp`） / 5. **同候选空间、同边数随机图照妖镜（≥3 固定种子，剥离稀疏度与选边各自贡献）** / 6. Stage 3 `ZL27` 上限；
  - 按 `test_178` 的 122 个独立同源组做 `B=10,000` 次配对 Bootstrap 95% CI 与 Exact McNemar 检验，严格对照 `docs/stage4/README.md` §4 的两条硬标尺（先验增益下界 `> 0`；距 `ZL27` 容忍线下界 `> -5 pp`，如实报告正负结果）。

### 第 5 层（`S4.4`，待运行）：误差机理剖析与川大外部对齐审计
- **核心设计**：针对 `S4.3` 的每一条对错翻转样本，输出具体激活测点、触发边列表与排名变化；专项拆解**共享监测点（`RM2/RM3`）稀释、反馈回路、`10 s` 同帧、`VOL→PRB/TRB` 跨事故反序混淆、长窗晚期下游节点（`LVCR/MH2/FRZR`）**五大误差源；保留 9 类主表 + 3 专项（`FLB 100 / LOF 1 / TT 1`）+ 双方共有 8 类分层结果，为后续与川大同样本复算做好接口准备。
