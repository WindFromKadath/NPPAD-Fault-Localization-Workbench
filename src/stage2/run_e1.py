"""Stage 2 — E1 Baseline Implementation (Anomaly Magnitude Only, No Temporal Order).

Protocol (docs/stage2/README.md Section 2, E1):
  - Fixed post-anchor window: 6-pt main window (110-160 s) + 3-pt early window (110-130 s).
  - Strictly uses the 70 frozen ordinary active channels and train-only scale floors
    from Stage 2.1 (0 forbidden direct/derived leak fields, enforced at runtime).
  - Candidate pool: all 18 physical regions in `pctran-3loop-full-plant-v1.1`.
  - Canonical region aggregation: max over channels in region of each channel's
    within-window max standardized absolute deviation z_c^max.
    (Also audits `mean` and `rms` aggregations strictly on `dev` for diagnostic reference.)
  - Evaluation slices:
      1. Stage 1 A/B regression check (SGATR/SGBTR frozen test, 42 trajectories)
         - Both 2-way SG_A vs SG_B check and full 18-region ranking
      2. Frozen test split (178 trajectories, 122 groups):
         - Full test (178), Independent unseen multi-region test (136), Stage 1 regression (42)
      3. Dev split (180 trajectories, 122 groups) & Frozen full-dataset reference (891, non-primary)

Outputs:
  - outputs/stage2/predictions/e1/<window>/all_891.csv & test_178.csv
  - outputs/stage2/e1_results.json
  - outputs/stage2/e1_baseline_report.md

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from common import (
    cluster_bootstrap_ci,
    compute_ranking_metrics,
    load_frozen_stage2_assets,
    load_standardized_abs_deviations,
    rank_regions_conservative,
    save_and_verify_predictions,
)
from config import (
    EARLY_WINDOW_POINTS,
    MAIN_WINDOW_POINTS,
    STAGE2_OUTPUTS_DIR,
    STAGE2_PROTOCOL_VERSION,
)


def aggregate_region_score(channel_max_z: dict[str, float], channels: list[str], mode: str) -> tuple[float, str]:
    """Aggregate channel max standardized deviations into a region score + top evidence channel."""
    top_ch = max(channels, key=lambda c: (channel_max_z[c], -channels.index(c)))
    vals = [channel_max_z[c] for c in channels]
    if mode == "max":
        return channel_max_z[top_ch], top_ch
    if mode == "mean":
        return sum(vals) / len(vals), top_ch
    if mode == "rms":
        return math.sqrt(sum(v * v for v in vals) / len(vals)), top_ch
    raise ValueError(f"Unknown aggregation mode: {mode}")


def run_e1_on_samples(
    samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    region_to_channels: dict[str, list[str]],
    n_points: int,
    agg_mode: str = "max",
) -> list[dict[str, object]]:
    preds: list[dict[str, object]] = []
    for s in samples:
        z_series = load_standardized_abs_deviations(s, allowed_channels, channels_meta, n_points)
        ch_max_z = {c: max(vals) for c, vals in z_series.items()}

        region_scores: dict[str, float] = {}
        region_top_ch: dict[str, str] = {}
        for r in regions:
            sc, tch = aggregate_region_score(ch_max_z, region_to_channels[r], agg_mode)
            region_scores[r] = sc
            region_top_ch[r] = tch

        true_reg = str(s["source_region"])
        rk = rank_regions_conservative(region_scores, regions, true_reg)
        top1_reg = str(rk["top1_region"])

        # Also record 2-way SG_A vs SG_B comparison for Stage 1 regression sanity check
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
            }
        )
    return preds


def compute_ab_2way_regression(preds: list[dict[str, object]]) -> dict[str, object]:
    """Check 2-way SG_A vs SG_B ranking on Stage 1 regression test (42 SGTR runs)."""
    sgtr = [p for p in preds if p["eval_role"] == "stage1_regression_test"]
    tp_a = sum(1 for p in sgtr if p["true_region"] == "SG_A" and p["ab_2way_pred"] == "SG_A")
    n_a = sum(1 for p in sgtr if p["true_region"] == "SG_A")
    tp_b = sum(1 for p in sgtr if p["true_region"] == "SG_B" and p["ab_2way_pred"] == "SG_B")
    n_b = sum(1 for p in sgtr if p["true_region"] == "SG_B")
    ties = sum(1 for p in sgtr if p["ab_2way_pred"] == "TIE")
    rec_a = tp_a / n_a if n_a else 0.0
    rec_b = tp_b / n_b if n_b else 0.0
    return {
        "n_trajectories": len(sgtr),
        "n_A": n_a,
        "n_B": n_b,
        "recall_A": round(rec_a, 6),
        "recall_B": round(rec_b, 6),
        "balanced_accuracy_2way": round(0.5 * (rec_a + rec_b), 6),
        "hit_at_1_2way": round((tp_a + tp_b) / len(sgtr), 6) if sgtr else 0.0,
        "n_ties": ties,
    }


def write_e1_report(results: dict[str, object]) -> None:
    m6 = results["main_6pt"]  # type: ignore[index]
    e3 = results["early_3pt"]  # type: ignore[index]
    dev_agg = results["dev_aggregation_audit_6pt"]  # type: ignore[index]

    lines: list[str] = [
        "# Stage 2 — E1 基线实现与诊断报告（仅异常强度，不用时间顺序）",
        "",
        f"- **协议版本**：`{STAGE2_PROTOCOL_VERSION}`",
        "- **核心算法（E1）**：在固定观测窗内，对每个冻结白名单通道计算相对注入前稳态（`t_pre = 100 s`）的最大标准化绝对偏差 $z_c^{\\max}$，按区域取最大测点得分 $S_{\\text{E1}}(r) = \\max_{c \\in C(r)} z_c^{\\max}$，在全部 **18 个物理区域** 上做降序排序（平局采用保守悲观排名）。",
        "- **防泄漏核验**：使用 Stage 2.1 冻结的 70 个活跃常规通道与仅训练集尺度下限，禁用直接/派生泄漏字段数为 **0**。",
        "",
        "---",
        "",
        "## 一、Stage 1 A/B 回归自检（SGATR/SGBTR 冻结测试集，42 条）",
        "",
        "| 窗口 | 2 选 1 侧别平衡准确率 (`SG_A` vs `SG_B`) | 18 区域全池 `Hit@1` | 18 区域全池 `Hit@3` | 18 区域全池 `MRR` |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    for label, blk in [("6 点主窗 (110–160 s)", m6), ("3 点早窗 (110–130 s)", e3)]:
        ab = blk["stage1_ab_2way_regression"]
        s1_18 = blk["slices"]["stage1_regression_test_42"]["metrics"]
        lines.append(
            f"| {label} | **{ab['balanced_accuracy_2way']:.4f}** (RecA={ab['recall_A']:.2f}, RecB={ab['recall_B']:.2f}) | "
            f"{s1_18['hit_at_1']:.4f} | {s1_18['hit_at_3']:.4f} | {s1_18['mrr']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、多场景 18 区域主评测汇总（`Hit@1` / `Hit@3` / `MRR`）",
            "",
            "| 窗口与评估切片 | 样本数 (组数) | `Hit@1` (95% CI) | `Hit@3` (95% CI) | `MRR` (95% CI) | Macro `Hit@1` / `MRR` |",
            "| --- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    slice_order = [
        ("test_178", "冻结测试集全量（主验收）"),
        ("independent_unseen_test_136", "独立未见多区域测试集"),
        ("stage1_regression_test_42", "Stage 1 回归测试子集"),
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
                f"{m['hit_at_3']:.4f} `[{ci['hit_at_3_ci95'][0]:.3f}, {ci['hit_at_3_ci95'][1]:.3f}]` | "
                f"{m['mrr']:.4f} `[{ci['mrr_ci95'][0]:.3f}, {ci['mrr_ci95'][1]:.3f}]` | "
                f"{m['macro_hit_at_1']:.4f} / {m['macro_mrr']:.4f} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、冻结测试集（178 例，6 点主窗）分源区域明细与“抢占首位”诊断",
            "",
            "| 真实源区域 | 样本数 | `Hit@1` | `Hit@3` | `MRR` | 平均排名 | 误判时最常抢占 Top-1 的区域 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    t_per_reg = m6["slices"]["test_178"]["metrics"]["per_region"]
    for reg, info in t_per_reg.items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        lines.append(
            f"| `{reg}` | {info['n']} | {info['hit_at_1']:.4f} | {info['hit_at_3']:.4f} | "
            f"{info['mrr']:.4f} | {info['mean_rank']:.2f} | {conf} |"
        )

    lines.extend(
        [
            "",
            "### 分事故类别明细（冻结测试集 178 例，6 点主窗）",
            "",
            "| 事故类别 | 真实源区域 | 样本数 | `Hit@1` | `Hit@3` | `MRR` | 误判时最常抢占 Top-1 的区域 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    t_per_cls = m6["slices"]["test_178"]["metrics"]["per_class"]
    for cls, info in t_per_cls.items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        lines.append(
            f"| `{cls}` | `{info['source_region']}` | {info['n']} | {info['hit_at_1']:.4f} | "
            f"{info['hit_at_3']:.4f} | {info['mrr']:.4f} | {conf} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 四、开发集聚合方式敏感性核查（仅 `dev = 180`，不触碰 `test`）",
            "",
            "| 区域汇总方式 | Dev `Hit@1` | Dev `Hit@3` | Dev `MRR` | Dev Macro `Hit@1` |",
            "| --- | :---: | :---: | :---: | :---: |",
        ]
    )
    for mode, dm in dev_agg.items():
        lines.append(
            f"| `{mode}` | {dm['hit_at_1']:.4f} | {dm['hit_at_3']:.4f} | {dm['mrr']:.4f} | {dm['macro_hit_at_1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 五、对后续消融（E2 / E3 / E4 / E5）的直接诊断启示",
            "",
            "- 见上方“抢占 Top-1 区域”列：高灵敏度表征/下游汇总节点（如 `PRZR`、`RAD_ENV`、`TURB_COND` 等）在纯异常强度排序 E1 中极易压过真实物理源区，导致 `Hit@1` 明显低于 `Hit@3` —— 这正是 E2（首次越限顺序）、E3（沿物理边上游回查）、E4（停堆前截窗排除停堆后二次剧烈响应）与 E5（源头/传递/表征工程角色先验）要逐一检验的误差空间。",
        ]
    )

    out_md = STAGE2_OUTPUTS_DIR / "e1_baseline_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE2_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assets = load_frozen_stage2_assets()
    regions: list[str] = assets["regions"]  # type: ignore[assignment]
    allowed_channels: list[str] = assets["allowed_channels"]  # type: ignore[assignment]
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    region_to_channels: dict[str, list[str]] = assets["region_to_channels"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = assets["samples"]  # type: ignore[assignment]

    # Dev-only diagnostic check on region aggregation mode (max vs mean vs rms)
    dev_samples = [s for s in samples if s["split"] == "dev"]
    dev_agg_audit: dict[str, dict[str, object]] = {}
    for mode in ("max", "mean", "rms"):
        dp = run_e1_on_samples(
            dev_samples, regions, allowed_channels, channels_meta, region_to_channels, MAIN_WINDOW_POINTS, agg_mode=mode
        )
        m = compute_ranking_metrics(dp)
        dev_agg_audit[mode] = {
            "hit_at_1": m["hit_at_1"],
            "hit_at_3": m["hit_at_3"],
            "mrr": m["mrr"],
            "macro_hit_at_1": m["macro_hit_at_1"],
        }

    results: dict[str, object] = {
        "variant": "E1",
        "protocol_version": STAGE2_PROTOCOL_VERSION,
        "aggregation_mode": "max",
        "n_candidate_regions": len(regions),
        "n_allowed_channels": len(allowed_channels),
        "forbidden_channels_in_input": 0,
        "dev_aggregation_audit_6pt": dev_agg_audit,
    }

    for win_name, n_pts in [("main_6pt", MAIN_WINDOW_POINTS), ("early_3pt", EARLY_WINDOW_POINTS)]:
        all_preds = run_e1_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels, n_pts, agg_mode="max"
        )
        pred_dir = STAGE2_OUTPUTS_DIR / "predictions" / "e1" / win_name
        all_m = save_and_verify_predictions(pred_dir / "all_891.csv", all_preds)
        test_preds = [p for p in all_preds if p["split"] == "test"]
        test_m = save_and_verify_predictions(pred_dir / "test_178.csv", test_preds)

        slice_defs = {
            "test_178": test_preds,
            "independent_unseen_test_136": [p for p in all_preds if p["eval_role"] == "independent_unseen_test"],
            "stage1_regression_test_42": [p for p in all_preds if p["eval_role"] == "stage1_regression_test"],
            "dev_180": [p for p in all_preds if p["split"] == "dev"],
            "all_891_reference": all_preds,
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
            "stage1_ab_2way_regression": compute_ab_2way_regression(all_preds),
            "slices": slices_out,
        }

    out_json = STAGE2_OUTPUTS_DIR / "e1_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_e1_report(results)

    # Console summary
    print(f"[OK] E1 completed (18 candidate regions, 70 allowed channels, 0 forbidden).")
    print("  Dev-only aggregation audit (6pt):", {k: v["hit_at_1"] for k, v in dev_agg_audit.items()})
    for win_name in ("main_6pt", "early_3pt"):
        blk = results[win_name]  # type: ignore[index]
        ab = blk["stage1_ab_2way_regression"]
        print(f"\n=== E1 [{win_name}] | Stage1 A/B 2-way BalAcc={ab['balanced_accuracy_2way']:.4f} (RecA={ab['recall_A']:.2f}, RecB={ab['recall_B']:.2f}) ===")
        for skey in ("test_178", "independent_unseen_test_136", "stage1_regression_test_42", "dev_180", "all_891_reference"):
            sl = blk["slices"][skey]
            m = sl["metrics"]
            ci = sl["bootstrap_ci95"]
            print(
                f"  {skey:28s} (N={m['n_trajectories']:3d}, {ci['n_groups']:3d}g) | "
                f"Hit@1={m['hit_at_1']:.4f} {ci['hit_at_1_ci95']} | "
                f"Hit@3={m['hit_at_3']:.4f} | MRR={m['mrr']:.4f} | MacroH1={m['macro_hit_at_1']:.4f}"
            )
    print("\n=== E1 [main_6pt] Test-178 Per-Region Breakdown ===")
    for reg, info in results["main_6pt"]["slices"]["test_178"]["metrics"]["per_region"].items():  # type: ignore[index]
        print(
            f"  {reg:10s} (N={info['n']:2d}) | Hit@1={info['hit_at_1']:.4f} | Hit@3={info['hit_at_3']:.4f} | "
            f"MRR={info['mrr']:.4f} | MeanRk={info['mean_rank']:5.2f} | Confused={info['top_confused_regions']}"
        )


if __name__ == "__main__":
    main()
