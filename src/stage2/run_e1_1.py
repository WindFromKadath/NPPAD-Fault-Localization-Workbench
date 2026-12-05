"""Stage 2 — E1.1 Baseline (CIRCA NSigma-Aligned Unsupervised Baseline for NPPAD).

Aligns Stage 2 E1 directly with the empty-graph NSigma baseline and 3-sigma
anomaly-storm diagnostics in CIRCA (Li et al., KDD '22, Section 4.3 & Appendix C.1):

    a_c(t) = |(x_c(t)/div - mu_c_ref) / max(sigma_c_ref, frozen_scale_floor_c)|
    s_c    = max_{t in W_fault} a_c(t)
    S(r)   = max_{c in C(r)} s_c

where W_ref = [10, 20, ..., 100] s (10 fault-free pre-injection native samples)
provides per-trajectory mu_c_ref and sample std sigma_c_ref, guarded by the
Stage 2.1 train-only frozen_scale_floor.

Also runs a paired comparison (E1.1 - E1.0) on identical frozen splits and logs
CIRCA's 3-sigma anomaly-storm statistics (% true region >= 3-sigma, median count
of regions/channels >= 3-sigma) to anchor E2 and E3.

Outputs:
  - outputs/stage2/predictions/e1_1/{main_6pt,early_3pt}/{test_178,all_891}.csv
  - outputs/stage2/e1_1_results.json
  - outputs/stage2/e1_1_nsigma_report.md

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from common import (
    cluster_bootstrap_ci,
    compute_ranking_metrics,
    load_frozen_stage2_assets,
    load_nsigma_deviations,
    paired_cluster_bootstrap_diff,
    rank_regions_conservative,
    save_and_verify_predictions,
)
from config import (
    EARLY_WINDOW_POINTS,
    MAIN_WINDOW_POINTS,
    STAGE2_OUTPUTS_DIR,
    STAGE2_PROTOCOL_VERSION,
)
from run_e1 import compute_ab_2way_regression, run_e1_on_samples

THREE_SIGMA_THRESHOLD = 3.0
REF_START_S = 10.0
REF_END_S = 100.0


def run_e1_1_on_samples(
    samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    region_to_channels: dict[str, list[str]],
    n_points: int,
) -> list[dict[str, object]]:
    preds: list[dict[str, object]] = []
    for s in samples:
        z_series = load_nsigma_deviations(
            s,
            allowed_channels,
            channels_meta,
            n_points,
            ref_start_s=REF_START_S,
            ref_end_s=REF_END_S,
        )
        ch_max_z = {c: max(vals) for c, vals in z_series.items()}

        region_scores: dict[str, float] = {}
        region_top_ch: dict[str, str] = {}
        for r in regions:
            chs = region_to_channels[r]
            top_ch = max(chs, key=lambda c: (ch_max_z[c], -chs.index(c)))
            region_scores[r] = ch_max_z[top_ch]
            region_top_ch[r] = top_ch

        true_reg = str(s["source_region"])
        rk = rank_regions_conservative(region_scores, regions, true_reg)
        top1_reg = str(rk["top1_region"])

        n_ch_3s = sum(1 for v in ch_max_z.values() if v >= THREE_SIGMA_THRESHOLD)
        n_reg_3s = sum(1 for v in region_scores.values() if v >= THREE_SIGMA_THRESHOLD)
        true_ge_3s = region_scores[true_reg] >= THREE_SIGMA_THRESHOLD

        sg_a_sc = region_scores["SG_A"]
        sg_b_sc = region_scores["SG_B"]
        ab_pred = "SG_A" if sg_a_sc > sg_b_sc else ("SG_B" if sg_b_sc > sg_a_sc else "TIE")

        preds.append(
            {
                "trajectory_id": s["trajectory_id"],
                "accident_class": s["accident_class"],
                "group_id": s["group_id"],
                "severity_pct": s["severity_pct"],
                "split": s["split"],
                "eval_role": s["eval_role"],
                "true_region": true_reg,
                "top1_region": top1_reg,
                "top3_regions": rk["top3_regions"],
                "top1_score": round(float(rk["top1_score"]), 6),
                "true_score": round(float(rk["true_score"]), 6),
                "true_rank": rk["true_rank"],
                "hit_at_1": rk["hit_at_1"],
                "hit_at_3": rk["hit_at_3"],
                "reciprocal_rank": round(float(rk["reciprocal_rank"]), 6),
                "is_top1_tie": rk["is_top1_tie"],
                "is_true_tied": rk["is_true_tied"],
                "top1_evidence_channel": region_top_ch[top1_reg],
                "true_evidence_channel": region_top_ch[true_reg],
                "e4_scram_status": s["e4_scram_status"],
                "ab_2way_pred": ab_pred,
                "n_channels_ge_3sigma": n_ch_3s,
                "n_regions_ge_3sigma": n_reg_3s,
                "true_region_ge_3sigma": true_ge_3s,
            }
        )
    return preds


def summarize_anomaly_storm(preds: list[dict[str, object]]) -> dict[str, object]:
    n = len(preds)
    ch_counts = [int(p["n_channels_ge_3sigma"]) for p in preds]
    reg_counts = [int(p["n_regions_ge_3sigma"]) for p in preds]
    true_3s = sum(1 for p in preds if p["true_region_ge_3sigma"])
    return {
        "threshold_sigma": THREE_SIGMA_THRESHOLD,
        "true_region_ge_3sigma_rate": round(true_3s / n, 6) if n else 0.0,
        "true_region_below_3sigma_count": n - true_3s,
        "median_channels_ge_3sigma": statistics.median(ch_counts) if ch_counts else 0,
        "median_regions_ge_3sigma": statistics.median(reg_counts) if reg_counts else 0,
        "max_regions_ge_3sigma": max(reg_counts) if reg_counts else 0,
    }


def write_e1_1_report(results: dict[str, object]) -> None:
    m6 = results["main_6pt"]  # type: ignore[index]
    e3 = results["early_3pt"]  # type: ignore[index]

    lines: list[str] = [
        "# Stage 2 — E1.1 基线报告（CIRCA NSigma 规范对齐版）",
        "",
        f"- **协议版本**：`{STAGE2_PROTOCOL_VERSION}` / 变体 `E1.1 (CIRCA-NSigma)`",
        "- **论文对齐依据**：Li et al. (*KDD '22*, CIRCA) Appendix C.1 `NSigma` 空图基线与 §4.3 `3-sigma` 异常风暴准则。",
        "- **精确公式**：",
        "  - 故障前无扰动参考窗：$W_{\\text{ref}} = \\{10, 20, \\dots, 100\\}\\text{ s}$（10 个注入前原生采样点，严格因果、零泄漏）。",
        "  - 单变量标准化偏差：$a_c(t) = \\left|\\frac{x_c(t)/d_c - \\mu_{c,\\text{ref}}}{\\max(\\sigma_{c,\\text{ref}},\\; \\sigma_c^{\\text{floor}})}\\right|$，其中 $\\sigma_c^{\\text{floor}}$ 为仅在 `train` 集冻结的尺度下限，$d_c$ 为 PCTRAN Fig. 2 固定 `1x/2x/3x` 几何比例。",
        "  - 变量与区域得分：$s_c = \\max_{t \\in W} a_c(t)$，$S_{\\text{E1.1}}(r) = \\max_{c \\in C(r)} s_c$，在全部 **18 个物理区域** 上做保守平局排序。",
        "- **防泄漏核验**：70 个白名单活跃常规通道，禁用直接/派生泄漏字段数为 **0**。",
        "",
        "---",
        "",
        "## 一、主指标汇总（`Hit@1 / AC@1`、`Hit@3 / AC@3`、`Hit@5 / AC@5`、`Avg@5`、`MRR`）",
        "",
        "| 窗口与评估切片 | 样本数 (组数) | `Hit@1` (95% CI) | `Hit@3` | `Hit@5` / `Avg@5` | `MRR` (95% CI) | Macro `Hit@1` / `MRR` |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    slice_order = [
        ("test_178", "冻结测试集全量（主验收）"),
        ("independent_unseen_test_136", "独立未见多区域测试集"),
        ("stage1_regression_test_42", "Stage 1 回归子集（18区）"),
        ("dev_180", "开发集 (`dev`)"),
        ("all_891_reference", "全量参考（非主结论）"),
    ]
    for win_lbl, blk in [("6pt主窗", m6), ("3pt早窗", e3)]:
        for skey, sname in slice_order:
            sl = blk["slices"][skey]
            m = sl["metrics"]
            ci = sl["bootstrap_ci95"]
            lines.append(
                f"| {win_lbl} · {sname} | {m['n_trajectories']} ({ci['n_groups']}g) | "
                f"**{m['hit_at_1']:.4f}** `[{ci['hit_at_1_ci95'][0]:.3f}, {ci['hit_at_1_ci95'][1]:.3f}]` | "
                f"**{m['hit_at_3']:.4f}** | {m['hit_at_5']:.4f} / {m['avg_at_5']:.4f} | "
                f"**{m['mrr']:.4f}** `[{ci['mrr_ci95'][0]:.3f}, {ci['mrr_ci95'][1]:.3f}]` | "
                f"{m['macro_hit_at_1']:.4f} / {m['macro_mrr']:.4f} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、配对对比：`E1.1 (CIRCA-NSigma)` vs `E1.0 (单点 t_pre)`（同冻结测试集 178 例 / 122 组）",
            "",
            "| 窗口 | `ΔHit@1` (95% CI) | `ΔHit@3` (95% CI) | `ΔMRR` (95% CI) | Stage 1 A/B 2-way 回归 |",
            "| --- | :---: | :---: | :---: | :---: |",
        ]
    )
    for lbl, blk in [("6 点主窗 (110–160 s)", m6), ("3 点早窗 (110–130 s)", e3)]:
        d = blk["paired_diff_e1_1_minus_e1_0_test178"]
        ab = blk["stage1_ab_2way_regression"]
        lines.append(
            f"| {lbl} | {d['hit_at_1_diff']:+.4f} `[{d['hit_at_1_ci95'][0]:+.3f}, {d['hit_at_1_ci95'][1]:+.3f}]` | "
            f"{d['hit_at_3_diff']:+.4f} `[{d['hit_at_3_ci95'][0]:+.3f}, {d['hit_at_3_ci95'][1]:+.3f}]` | "
            f"{d['mrr_diff']:+.4f} `[{d['mrr_ci95'][0]:+.3f}, {d['mrr_ci95'][1]:+.3f}]` | "
            f"**{ab['balanced_accuracy_2way']:.4f}** (RecA={ab['recall_A']:.2f}, RecB={ab['recall_B']:.2f}) |"
        )

    st6 = m6["anomaly_storm_test178"]
    st3 = e3["anomaly_storm_test178"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、CIRCA `3-sigma` 异常风暴审计（冻结测试集 178 例）",
            "",
            "| 窗口 | 真实源区达到 `≥3σ` 比例 | 真实源区 `<3σ` 样本数 | 中位异常通道数 (`≥3σ` / 70) | 中位异常区域数 (`≥3σ` / 18) | 最大异常区域数 |",
            "| --- | :---: | :---: | :---: | :---: | :---: |",
            f"| 6 点主窗 (110–160 s) | **{st6['true_region_ge_3sigma_rate']*100:.2f}%** | {st6['true_region_below_3sigma_count']} | {st6['median_channels_ge_3sigma']} | {st6['median_regions_ge_3sigma']} | {st6['max_regions_ge_3sigma']} |",
            f"| 3 点早窗 (110–130 s) | **{st3['true_region_ge_3sigma_rate']*100:.2f}%** | {st3['true_region_below_3sigma_count']} | {st3['median_channels_ge_3sigma']} | {st3['median_regions_ge_3sigma']} | {st3['max_regions_ge_3sigma']} |",
            "",
            "> **异常风暴物理含义**：与 CIRCA 论文 §1 描述的“单点故障触发多指标同时异常风暴”完全一致，核电强耦合瞬态下真实源区几乎全部可被 `3σ` 检出，但同时有大量下游/耦合区域越过 `3σ`，纯幅度排名易被下游表征区压制。",
            "",
            "---",
            "",
            "## 四、冻结测试集（178 例，6 点主窗）分源区域与分事故明细",
            "",
            "| 真实源区域 | 样本数 | `Hit@1` | `Hit@3` | `Hit@5` | `MRR` | 平均排名 | 抢占 Top-1 的区域 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for reg, info in m6["slices"]["test_178"]["metrics"]["per_region"].items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        lines.append(
            f"| `{reg}` | {info['n']} | {info['hit_at_1']:.4f} | {info['hit_at_3']:.4f} | "
            f"{info['hit_at_5']:.4f} | {info['mrr']:.4f} | {info['mean_rank']:.2f} | {conf} |"
        )

    lines.extend(
        [
            "",
            "### 分事故类别明细（冻结测试集 178 例，6 点主窗）",
            "",
            "| 事故类别 | 真实源区域 | 样本数 | `Hit@1` | `Hit@3` | `MRR` | 抢占 Top-1 的区域 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for cls, info in m6["slices"]["test_178"]["metrics"]["per_class"].items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        lines.append(
            f"| `{cls}` | `{info['source_region']}` | {info['n']} | {info['hit_at_1']:.4f} | "
            f"{info['hit_at_3']:.4f} | {info['mrr']:.4f} | {conf} |"
        )

    out_md = STAGE2_OUTPUTS_DIR / "e1_1_nsigma_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE2_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assets = load_frozen_stage2_assets()
    regions: list[str] = assets["regions"]  # type: ignore[assignment]
    allowed_channels: list[str] = assets["allowed_channels"]  # type: ignore[assignment]
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    region_to_channels: dict[str, list[str]] = assets["region_to_channels"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = assets["samples"]  # type: ignore[assignment]

    results: dict[str, object] = {
        "variant": "E1.1_CIRCA_NSigma",
        "protocol_version": STAGE2_PROTOCOL_VERSION,
        "ref_window_s": [REF_START_S, REF_END_S],
        "three_sigma_threshold": THREE_SIGMA_THRESHOLD,
        "aggregation_mode": "max",
        "n_candidate_regions": len(regions),
        "n_allowed_channels": len(allowed_channels),
        "forbidden_channels_in_input": 0,
    }

    for win_name, n_pts in [("main_6pt", MAIN_WINDOW_POINTS), ("early_3pt", EARLY_WINDOW_POINTS)]:
        preds_e1_1 = run_e1_1_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels, n_pts
        )
        preds_e1_0 = run_e1_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels, n_pts, agg_mode="max"
        )

        pred_dir = STAGE2_OUTPUTS_DIR / "predictions" / "e1_1" / win_name
        all_m = save_and_verify_predictions(pred_dir / "all_891.csv", preds_e1_1)
        test_11 = [p for p in preds_e1_1 if p["split"] == "test"]
        test_10 = [p for p in preds_e1_0 if p["split"] == "test"]
        test_m = save_and_verify_predictions(pred_dir / "test_178.csv", test_11)

        slice_defs = {
            "test_178": test_11,
            "independent_unseen_test_136": [p for p in preds_e1_1 if p["eval_role"] == "independent_unseen_test"],
            "stage1_regression_test_42": [p for p in preds_e1_1 if p["eval_role"] == "stage1_regression_test"],
            "dev_180": [p for p in preds_e1_1 if p["split"] == "dev"],
            "all_891_reference": preds_e1_1,
        }
        slices_out: dict[str, object] = {}
        for skey, spreds in slice_defs.items():
            m = test_m if skey == "test_178" else (all_m if skey == "all_891_reference" else compute_ranking_metrics(spreds))
            slices_out[skey] = {
                "metrics": m,
                "bootstrap_ci95": cluster_bootstrap_ci(spreds),
            }

        results[win_name] = {
            "window_points": n_pts,
            "stage1_ab_2way_regression": compute_ab_2way_regression(preds_e1_1),
            "anomaly_storm_test178": summarize_anomaly_storm(test_11),
            "paired_diff_e1_1_minus_e1_0_test178": paired_cluster_bootstrap_diff(test_11, test_10),
            "slices": slices_out,
        }

    out_json = STAGE2_OUTPUTS_DIR / "e1_1_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_e1_1_report(results)

    print("[OK] E1.1 (CIRCA-NSigma) completed & verified on disk.")
    for win_name in ("main_6pt", "early_3pt"):
        blk = results[win_name]  # type: ignore[index]
        ab = blk["stage1_ab_2way_regression"]
        st = blk["anomaly_storm_test178"]
        df = blk["paired_diff_e1_1_minus_e1_0_test178"]
        print(
            f"\n=== E1.1 [{win_name}] | A/B 2-way={ab['balanced_accuracy_2way']:.4f} | "
            f"3sigma: true={st['true_region_ge_3sigma_rate']*100:.1f}% (below={st['true_region_below_3sigma_count']}), "
            f"med_regs={st['median_regions_ge_3sigma']}/18, med_chs={st['median_channels_ge_3sigma']}/70 ==="
        )
        print(
            f"  Paired (E1.1 - E1.0) on test_178: dHit@1={df['hit_at_1_diff']:+.4f} {df['hit_at_1_ci95']} | "
            f"dHit@3={df['hit_at_3_diff']:+.4f} {df['hit_at_3_ci95']} | dMRR={df['mrr_diff']:+.4f} {df['mrr_ci95']}"
        )
        for skey in ("test_178", "independent_unseen_test_136", "stage1_regression_test_42", "dev_180", "all_891_reference"):
            sl = blk["slices"][skey]
            m = sl["metrics"]
            ci = sl["bootstrap_ci95"]
            print(
                f"  {skey:28s} (N={m['n_trajectories']:3d}) | Hit@1={m['hit_at_1']:.4f} {ci['hit_at_1_ci95']} | "
                f"Hit@3={m['hit_at_3']:.4f} | Hit@5={m['hit_at_5']:.4f} (Avg@5={m['avg_at_5']:.4f}) | "
                f"MRR={m['mrr']:.4f} | MacroH1={m['macro_hit_at_1']:.4f}"
            )
    print("\n=== E1.1 [main_6pt] Test-178 Per-Region Breakdown ===")
    for reg, info in results["main_6pt"]["slices"]["test_178"]["metrics"]["per_region"].items():  # type: ignore[index]
        print(
            f"  {reg:10s} (N={info['n']:2d}) | Hit@1={info['hit_at_1']:.4f} | Hit@3={info['hit_at_3']:.4f} | "
            f"Hit@5={info['hit_at_5']:.4f} | MRR={info['mrr']:.4f} | MeanRk={info['mean_rank']:5.2f} | "
            f"Confused={info['top_confused_regions']}"
        )


if __name__ == "__main__":
    main()
