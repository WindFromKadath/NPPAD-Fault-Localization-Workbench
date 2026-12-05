# Stage 2 参考论文与方法对标索引

1. **Li, M., Li, Z., Yin, K., Nie, X., Zhang, W., Sui, K., & Pei, D. (2022).** *Causal Inference-Based Root Cause Analysis for Online Service Systems with Intervention Recognition (CIRCA)*. Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '22), pp. 3230–3240。
   - **本项目对标部分**：Appendix C.1 `NSigma` 空图基线、§4.3 `3-sigma` 异常风暴准则与 `AC@k / Avg@5` 指标体系，用于构建 [E1.1](../../src/stage2/run_e1_1.py) 规范基线及 [E1/E1.1 基线与尺度修正记录](./e1_baseline_and_scale_design_notes.md)。

2. **Muhammad, H. M., Pham, L., Barrière, L., Shetty, S., Pulga, L., & Salim, F. D. (2026).** *Where Root Cause Analysis Fails: A Retrieval-Reranking Decomposition (DecompRCA)*. 40th Conference on Neural Information Processing Systems (NeurIPS 2026), Track on Evaluations and Datasets (`arXiv:2609.36686v2`).
   - **本项目对标部分**：
     - §4.1 Eq. (1)–(2) 检测滞后与下游传播放大理论；
     - §6.3 `top@k = Retrieval@K × Rerank@k` 检索–重排分解框架、Table 1 固定预算多信号检索（`mag / ons / stc`）与 Table 7 `Borda` 同池对照，已落地于 [E2.1](../../src/stage2/run_e2_1.py)；
     - §5.2、§7.3–7.4、Appendix A & H 关于 **Stage 2 单次调用 LLM 列表重排（`no-DK` vs `with-DK`）、工业 CPS 学习因果图失效（Appendix J）与去标识化防背题验证** 的完整记录，详见 [E2/E2.1 设计记录第六节](./e2_onset_design_notes.md#六decomprca-中大模型重排的应用场景与对本项目的启示)。
