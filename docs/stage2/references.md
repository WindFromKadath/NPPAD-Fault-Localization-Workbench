# Stage 2 参考论文与方法对标索引

1. **Li, M., Li, Z., Yin, K., Nie, X., Zhang, W., Sui, K., & Pei, D. (2022).** *Causal Inference-Based Root Cause Analysis for Online Service Systems with Intervention Recognition (CIRCA)*. Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '22), pp. 3230–3240。
   - **本项目对标部分**：Appendix C.1 `NSigma` 空图基线、§4.3 `3-sigma` 异常风暴准则与 `AC@k / Avg@5` 指标体系，用于构建 [E1.1](../../src/stage2/run_e1_1.py) 规范基线及 [E1/E1.1 基线与尺度修正记录](./e1_baseline_and_scale_design_notes.md)。

2. **Muhammad, H. M., Pham, L., Barrière, L., Shetty, S., Pulga, L., & Salim, F. D. (2026).** *Where Root Cause Analysis Fails: A Retrieval-Reranking Decomposition (DecompRCA)*. 40th Conference on Neural Information Processing Systems (NeurIPS 2026), Track on Evaluations and Datasets (`arXiv:2609.36686v2`).
   - **本项目对标部分**：
     - §4.1 Eq. (1)–(2) 检测滞后与下游传播放大理论；
     - §6.3 `top@k = Retrieval@K × Rerank@k` 检索–重排分解框架、Table 1 固定预算多信号检索（`mag / ons / stc`）与 Table 7 `Borda` 同池对照，已落地于 [E2.1](../../src/stage2/run_e2_1.py)；
     - §5.2、§7.3–7.4、Appendix A & H 关于 **Stage 2 单次调用 LLM 列表重排（`no-DK` vs `with-DK`）、工业 CPS 学习因果图失效（Appendix J）与去标识化防背题验证** 的完整记录，详见 [E2/E2.1 设计记录第六节](./e2_onset_design_notes.md#六decomprca-中大模型重排的应用场景与对本项目的启示)。

3. **Sun, Q., Han, Y., Mao, J., Shen, H., & Liu, J. (2026).** *Mechanism-Aligned Nuclear Power Plant Accident Diagnosis via Physically Guided Concepts and Evidence Paths (CCPG)*. Applied Sciences, 16(12), 5930 (`https://doi.org/10.3390/app16125930`).
   - **本项目对标部分**：
     - Table A1（`N08` 蒸汽/汽轮机 vs `N12` 辐射监测 `RM1–RM4` 独立解耦）与 Table A4（`SGATR: N06 → N12` 辐射证据边），落地为 `v1.2-ccpg` 解耦已知图对照；
     - Table 5（物理图 vs 随机图拓扑敏感性）与 Table 8（Exact McNemar 配对检验），落地为 [E3.1](../../src/stage2/run_e3_1.py) 的 100-seed 同构节点置换随机图与反转方向图对照；
     - Table 6 / Table A3（`No-dose` / `Sensor-only` 特征受限压力协议）与 Fig. 6（操纵员可审查案例证据链卡片），详见 [E3/E3.1 设计记录第五节](./e3_graph_design_notes.md#五e31与-ccpgsun-et-al-applied-sciences-2026的-abc-深度对齐与严谨性验证)。

4. **Ouyang, J., Yang, M., Yoshikawa, H., & Zhou, Y. (2005).** *Modeling of PWR Plant by Multilevel Flow Model and its Application in Fault Diagnosis (MFM)*. Journal of Nuclear Science and Technology, 42(8), 695–705 (`https://doi.org/10.1080/18811248.2004.9726439`).
   - **本项目对标部分**：
     - §IV-6 & Table 6（反应堆停堆后顶层目标从“发电 $G_0$”切换为“冷却堆芯”，导致后停堆诊断失真），为 [E4](../../src/stage2/run_e4.py) 停堆截窗机制对照提供理论依据；
     - §V-1 Eq. (3) & Fig. 13（多时间片候选一致性交集 $R_t = E_{t-1} \cap E_t$），落地为 [E4.1](../../src/stage2/run_e4_1.py) 时间衰减多步一致性裁决，详见 [E4/E4.1 设计记录第四节](./e4_scram_design_notes.md#四e41对齐-ouyang-et-al-2005-jnst-mfm-停堆边界与多步时间一致性交集)；
     - §II-4（稳压器 `Adjuster` 调节功能原语，Fig. 4）与 §II-3（泄漏触发入口补水次生报警，Fig. 3），直接支撑后续 **E5（通用工程角色先验）**。

5. **Li, W., Yang, K., Yang, M., Wang, J., & Chen, S. (2025).** *Intelligent Alarm Analysis for Fault Diagnosis and Management in Nuclear Power Plants*. Energies, 18(7), 1730 (`https://doi.org/10.3390/en18071730`).
   - **本项目对标部分**：
     - §2.4（主控室核安全审评 V&V 优先于黑盒深度学习）印证 Stage 2 全确定性、可逐条审计规则的工程路线；
     - §4.4.3(3)（Tank 2 过程状态 `F3` 触发电加热器 `F7` 补偿响应，剥离次生补偿动作以暴露底层过程状态）与 Table 1 / §4.4.3 `conflict_nodes`（有符号 `H/L` 物理守恒一致性校验），直接落地为 [E5.1](../../src/stage2/run_e5_1.py) 的**通道级过程状态剥离（`R1-ProcIso`）**与**有符号 `R2` 守恒守卫**，修复 E5 全部 8 例 `LOCA/LOCAC → CORE` 误判；
     - Table 3 & Appendix A（最长因果路径异常覆盖率 `Proportion*`）：在 [E5.1](../../src/stage2/run_e5_1.py) 中升级为防闭环（SCC 安全）+ 时序一致版本，既通过纯定性对照实验（`Li2025-Proportion*-Only`, `Hit@1 = 0.1011`）定量证伪了纯覆盖率排序在压水堆 12 节点闭环下的失效（回应论文 §6 提出的“需融合严重度/紧急度/根因量化排序”未来方向），又将其沉淀为面向操纵员的逐轨迹可解释证据字段，详见 [E5/E5.1 总结记录](./e5_prior_and_stage2_summary.md#四e51-轻量验证对标-li-et-al-energies-2025-181730)。
