# 修改日志

## 2026-12-07 — Stage 6 DeepSeek 2×2 因子消融（思考模式开关 × `dt = 10 s` 采样间隔感知）

- 在 `src/stage6/run_s6_deepseek.py` 扩展 `--deepseek-no-think`（实测 `thinking={"type":"disabled"}` 严格令 `reasoning_tokens = 0`）、`--prompt-version v2_dt_aware`（仅客观告知 `dt = 10 s` 离散采样与亚秒事件日志的物理采样关系，零事故类硬编码，已入单元测试）与 `--mode g2-stratified`，在全部 `400` 条 `G2` 分层样本上补齐三组新实验臂（[消融回执](docs/stage6/deepseek_ablation_receipt.json)）：
  - **同口径非思考公平对照（`v1_nothink` vs `Qwen3.5 9B think=false`）**：在完全相同 `v1` 提示词且均关闭思考下，`DeepSeek v1_nothink` 取得 `Schema 400/400`、`O1–O4 100%`、有事件层 `325/339 (95.87%, +37/-6)`、`RW 98/98 (0 回归)`，证伪“Qwen3.5 9B 落后仅因关闭思考”，将其主要短板精确定位为 9B 量化模型的规则执行解耦（`RI 0/37`）与池外字面替换（`25` 例），仅 `3/60` 零事件占位符引用属典型幻觉。
  - **2×2 过度思考悖论与修复**：告知 `dt = 10 s` 但保留思考（`v2_dt_low`）仅将 `RW` 回归由 `-29` 略降至 `-23`（`308/339 = 90.86%`，思考 token 反而升至 `1.39M`）；而**关闭思考 + `dt = 10 s` 采样感知（`v2_dt_nothink`）**同时清零全部 `29` 例 `RW` 与 `5` 例 `RI` 回归，达成 **`O1–O4 100%`、`Schema 400/400`、`RI 55/55`、`RW 98/98`、有事件层 `330/339 (97.35%, +37/-1)`、Test `66/69 (95.65%, +6/-1)`**（仅余 `LR_084` 1 例误改，较确定性基线 `331/339` 仅差 1 例，且中位延迟由 `42.6 s` 降至 `12.0 s`、输出 token 省 `71%`）。

## 2026-12-07 — Stage 6 双模型交叉对照完赛（RTX 4090 Qwen3.5 9B 1,389 次分层回放）

- 在 BitaHub RTX 4090（24 GB）部署 `Ollama v0.40.21`（12 并发、Flash Attention、`q8_0` KV Cache、`num_ctx=12288`，100% 驻留 GPU 仅占 `10.1 GB`），以与 DeepSeek 完全一致的契约与提示词完成 **`qwen3.5:9b`（`think=false`、`temperature=0`）1,389 次分层配对回放**（`1,391` 条记录，HTTP/超时/截断失败 `0`）。
- 完成 [**三方配对验收总报告**](docs/stage6/dual-model-comparison.md) 与 [Qwen3.5 9B 回执](docs/stage6/ollama_qwen35_9b_stratified_receipt.json)：`qwen3.5:9b` Schema 合法率 `1,365/1,391 (98.13%)`，`G2` 合法子集 `O1/O2 = 312/313 (99.7%)`、`O3 = 283/283 (100%)`、`O4 = 57/60 (95.0%)`，同时清晰暴露非思考 9B 模型在 `RI` 规则执行解耦（`0/37`）与 `25` 例池外 `VOL` 越界改写上的能力边界，与 DeepSeek `RW` 亚帧混叠回归（`-29`）和确定性基线（`+37/-0`）共同确立“确定性物理门控兜底排序 + 强模型分支核验”的最终方案。

## 2026-12-07 — Stage 6 事件日志对齐、确定性核验基线与 DeepSeek 分层配对回放

- 构建 Stage 6 零第三方依赖流水线（`src/stage6/`）：匿名化 991 条主回放清单（`339` 有早期事件、`651` 零早期事件、`1` 缺锚点 `SLBIC_001`）、9 类非 `Malfunction` 事件解析器（过滤 `Malfunction # 9`、零泄漏扫描 `PASS`）、在线证据包生成器（锁定 `static_online_replay.json` + 10 点因果残差）、确定性传播链核验器与程序化 Oracle `O1–O4` 评分器。
- 完成 991 条全量确定性基线验收：`O1–O4` 全部 100%，全量首报严格 Hit@1 由 `719/991 (72.55%)` 提升至 `756/991 (76.29%, +37/-0)`，有早期事件层达 `331/339 (97.64%)`，`RI` 全部 37 例在线错例修复且零误改。
- 完成本机 Magpie OpenCode Go DeepSeek（`opencode-go/deepseek-v4.1-flash`，`temperature=0`、`reasoning_effort="low"`）1,389 次分层配对回放（`1,391` 条记录，Schema 合法率 `1,390/1,391 = 99.93%`）：主指标 `O1 (339/339)`、`O2 (339/339)`、`O3 (309/309)`、`O4 (60/60)` 全部 100%；`G1` 全量 `752/991 (+33/-0)`，`G2` 修复全部 37 例 `RI`（`+9` 优于 `G1`）同时暴露 `RW` 的 29 例亚帧快停堆（`101.5–102.5 s < 110 s`）采样混叠回归机制。[Stage 6 DeepSeek 验收报告](docs/stage6/deepseek-results.md) · [复跑回执](docs/stage6/deepseek_stratified_receipt.json)
- 完成本机 Ollama `qwen3.5:9b`（`think=false`）12 例同契约冒烟对照与 `num_ctx=8192` 速度基准，待选定规模后补跑全量交叉对照。

## 2026-12-06 — Stage 5 工程收尾、川大对照图与文献对齐归档

- 归档全量对比柱状图 [stage5-sichuan-full-replay.png](docs/stage5/figures/stage5-sichuan-full-replay.png) 与 [Stage 5 川大对齐量表](docs/stage5/sichuan-scorecard.md)，统一核心方法全称（基于最小工艺骨架与事故接口假设的长窗稳筛定向图、被动安全壳边界质量与能量守恒排他规则）。
- 完成 [参考论文对齐与 DecompRCA 拆解](docs/stage5/literature-alignment.md)，将 993 条静态全量结果拆分为真值入首批覆盖（869/993）、长窗图候选内重排（780/869）与安全壳入口排他规则补候选（+100），并并列报告首次报警与独立变功率结果。
- 同步双语顶层入口 README 与 Stage 5 版本锚点，通过全部 Stage 5 单元测试后将 Stage 5 分支合并至 `main` 并打收尾版本标签。

## 2026-12-06 — Stage 5 静态全量复测

- 冻结四个实验臂，回放 12 类共 993 条。A7＋R4 的严格 Hit@1 为 880/993，首次报警及时且命中为 719/993。川大共有 11 类子集的严格 Hit@1 为 793/892。历史测试轨迹逐例结果仍可复现。[全量报告](docs/stage5/full-replay.md)

## 2026-12-06 — Stage 5 逐类重测与收尾

- 完成 12 类、200 条静态轨迹的四臂回放，记录严格测点、候选集合和源区命中。历史注入锚点 A7＋R4 为 177/198，首次报警及时且命中为 146/198。后续报警窗发现 40 条非 FLB 轨迹触发 R4。独立变功率结果与归档一致。[完整验收记录](docs/stage5/closeout.md)。

## 2026-12-06 — Stage 5 独立变功率验证

- 冻结 Stage 4 图和排序器，在 12 条独立变功率轨迹上运行 4 臂配对评测。首次报警端到端严格 Hit@1 为 0/8，给定注入时刻为 1/8，R4 在降功率 LOCA 的后期报警窗误触发。[Stage 5 验收记录](docs/stage5/results.md)。

## 2026-12-06 — Stage 4 番外篇：`FLB` 零泄漏可观测性修复与 10 类统一训练验证

- 完成 `FLB (N=100)` 86 维零泄漏逐秒物理取证，证实 PCTRAN `Malfunction #13` 中 `WFWA/WFWB` 位于破口下游受水位控制器掩盖，真实按严重度成比例信号为非放射性安全壳温压急升（`TRB/PRB/PRBA/LWRB ↑`）且其余 3 条安全壳入口边界全部静默。
- 提出并验证严格零破口作弊列的 MFM 被动安全壳边界质量-能量守恒排他规则 `R4_CONT_MASS_BALANCE`，执行 10 类分层统一切分与 `train_593` 重训（`train_593 / dev_200 / test_198`）：`FLB` 由 `0.00` 修复至 `1.00`（`test_20 = 20/20`、`all_100 = 100/100`，`+0/+10/+20 s` 延迟全 `1.00`），原 9 类 `0` 回归、`Normal` `0` 误触发；10 类学成图 `F2b` 达 `0.8939`（升级版川大共有 9 类 `89.89%`）、`ZL27 + R4` 达 `0.9798`（`src/stage4/run_extra_flb_10class.py`、`docs/stage4/extra_flb_10class_repair.md`）。

## 2026-12-06 — Stage 4 最小工艺先验建图与川大外部对齐闭环（`S4.0–S4.4`）

- 完成 **S4.0** 100 项全量测点可观测审计（97 标准 + 3 非均匀 `WPCS/WPMU/WPFW`；剔除 `TIME` 与 10 个破口/事前泄漏 `HLW`/仿真积分列，全盘保留 86 维零泄漏在线池，不按早期方差人工删列）、50 条可溯源区域接口与 7,310 对候选边四层审计表冻结（`src/stage4/s4_config.py`、`freeze_s4_skeleton.py`）。
- 完成 **S4.1** 仅用 `train_533` 的 86 维全量空间 `60 s` 短窗与 `600 s` 长窗候选边证据构建，验证短窗下 86 维与 70 维严格 100% 等价、长窗下 `LVCR` 自然觉醒且偶发严重事故量被统一组数门槛自然滤除（`src/stage4/build_s4_1_candidates.py`）。
- 完成 **S4.2** 同源组整组自举（`B=200`）、双轨审慎定向、三级拓扑剪切（`P0/P1/P2`）在 `dev_180` 冻结及同量纲/倍率值等价匹配独立对照（20 对动态连线），并归档全流程剪切算法实现细则（`src/stage4/s4_ranker.py`、`run_s4_2_stability_orientation.py`、`docs/stage4/s4_2_stability_and_pruning_spec.md`）。
- 完成 **S4.3–S4.4** 固定 `V-E5-LagCap` 在 `test_178`（86 维 + 70 维一致 + 600 s 长窗）的配对消融、双随机图照妖镜（5 seeds）、按同源组 10,000 次 Bootstrap 正式判定、逐例翻转审计、主源盲蔽对照、3 个单列边界专项（`FLB/LOF/TT`）与双方共有 8 类（`test_158`）外部对齐总验收（`src/stage4/run_s4_3_paired_ablation.py`、`run_s4_4_error_and_alignment_audit.py`、`docs/stage4/stage4_final_summary.md`、`docs/stage4/sichuan-alignment.md`）。

## 2026-12-05 — Stage 2 五步区域消融与 Stage 3 70 维变量级全景对齐（`E1–E5.1`、`S3.0–S3.5`）

- 完成 **Stage 2 (`E1/E1.1 → E5/E5.1`)** 18 物理区域级五步有序消融与对标文献验证（CIRCA / DecompRCA / CCPG / MFM / Li et al. 2025），`E5.1` 在 `test_178` 达 `Hit@1 = 0.9775`、`indep_136 = 1.0000`、`Rerank@1 = 1.0000`、`Sensor_Only_59ch = 0.7640`（`src/stage2/`、`docs/stage2/`）。
- 完成 **Stage 3 (`S3.0–S3.5`)** `96 → 70` 零泄漏变量级构造与五步消融（`V-E5 = 0.9775`，双口径一致）、`train_533` 纯数据驱动图对比与 30-seed 扰动曲线（+ 交互式对照可视化）、长窗停堆截窗与 `V-E5-LagCap` 窗口不变性修复、`AUDIT-ONLY` 破口特征泄漏反事实取证、极端边界（`TT_001/LOF_001`）与锁孔盲蔽/工业测量噪声/在线检测延迟压力测试，以及 Stage 1–3 全景对齐总验收与交互式看板（`src/stage3/`、`docs/stage3/stage3_final_summary.md`）。

## 2026-12-04 — Stage 1 实验交付与 96 粒度基础物理图谱构建

- 完成 Stage 1 数据冻结、防泄漏审计、同口径无图/自环/物理边对比实验与配对自助重采样验证（`src/stage1/`）。
- 基于 Qi et al. (2022) Figs. 1, 2, 4 与 97 维变量字典构建 18 节点全厂物理拓扑图（拆分 `CVCS`/`ECCS_RHR` 与 `CONT`/`RAD_ENV`，归位 `RC87/RC131` 至 `RCS_BULK`、`RM2/RM3` 至 `TURB_COND`），并完成全量 1,217 条轨迹的复杂度扫描（`src/graph/build_full_plant_graph.py`）。
- 实现 96 粒度双形态图谱与交互式基础物理架构可视化工具（`src/graph/schema_96.py`、`build_hetero_graph_96.py`、`build_variable_causal_graph_96.py`、`build_graph_96_viz.py`）。

## 2026-12-04 — Stage 1 基础规划

- 建立独立项目的双语入口、数据说明和开源许可。
- 写定 NPPAD A/B 侧别任务、时间对齐检查、输入白名单、分组对照与验收要求。
- 固定 uv 基础环境和三篇参考论文。[Stage 1](docs/stage1/README.md)
