"""Stage 2 — E2 Ablation (First-Breach Onset Timing + Deviation Arbitration).

Implements E2 per `docs/stage2/README.md` on top of the frozen E1.1 (CIRCA-NSigma)
standardized deviation series:
  - Identical 18 candidate physical regions and 70 allowed ordinary channels (0 forbidden).
  - Identical pre-fault reference window W_ref = [10, 20, ..., 100] s and train-only
    robust `frozen_scale_floor` (v1.1 median_std + rel_floor).
  - For each region r and post-anchor window W = [t_0, ..., t_{L-1}]:
      a_r(t_k)      = max_{c in C(r)} a_c(t_k)
      k_onset(r)    = min { k : a_r(t_k) >= tau }  (or NO_BREACH if never breached)
      S_max(r)      = max_{k} a_r(t_k)             (full-window E1.1 score)
      S_onset(r)    = a_r(t_{k_onset(r)})          (deviation at onset step; S_max if unbreached)
  - Lexicographic conservative ranking:
      primary   : ascending k_onset(r)  (earlier breach batch strictly precedes later batch)
      secondary : descending arbitration deviation score (either `window_max` or `onset_step_dev`)
      fallback  : if NO region breaches `tau` anywhere in W, fallback_to_e1=True -> E1.1 ranking.
  - Strict zero-leakage protocol:
      All candidate (tau, arb_mode) pairs are audited strictly on `dev_180` (`main_6pt`),
      frozen once before evaluating `test_178` (`main_6pt` and `early_3pt`).
      The zero-tuning canonical anchor (tau=3.0, window_max) is also logged for reference.
  - Paired comparisons on identical frozen splits:
      Primary : E2 - E1.1 (CIRCA-NSigma) with 10,000-iter homologous-group cluster bootstrap 95% CI
      Reference: E2 - E1.0 (single-point t_pre baseline)

Outputs:
  - outputs/stage2/predictions/e2/{main_6pt,early_3pt}/{test_178,all_891}.csv
  - outputs/stage2/e2_results.json
  - outputs/stage2/e2_onset_report.md

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

from common import (
    cluster_bootstrap_ci,
    compute_ranking_metrics,
    load_frozen_stage2_assets,
    load_nsigma_deviations,
    paired_cluster_bootstrap_diff,
    rank_regions_lexicographic_conservative,
    save_and_verify_predictions,
)
from config import (
    EARLY_WINDOW_POINTS,
    MAIN_WINDOW_POINTS,
    SAMPLING_DT_S,
    STAGE2_OUTPUTS_DIR,
    STAGE2_PROTOCOL_VERSION,
)
from run_e1 import compute_ab_2way_regression, run_e1_on_samples
from run_e1_1 import REF_END_S, REF_START_S, run_e1_1_on_samples

NO_BREACH_STEP = 10**9
TAU_GRID: list[float] = [3.0, 5.0, 10.0, 20.0, 50.0, 100.0]
ARB_MODES: list[str] = ["window_max", "onset_step_dev"]
CANONICAL_TAU = 3.0
CANONICAL_MODE = "window_max"

E2_EXTRA_FIELDS = [
    "first_breach_time_s",
    "first_breach_batch_size",
    "first_breach_regions",
    "true_onset_time_s",
    "top1_onset_time_s",
    "true_in_first_batch",
    "fallback_to_e1",
]


def extract_region_onset_features(
    sample: dict[str, object],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    region_to_channels: dict[str, list[str]],
    n_points: int,
    tau: float,
) -> dict[str, object]:
    """Compute per-region onset step, window-max score, onset-step score, and evidence channels.

    Reusable building block for E2, E3, E4, and E5.
    """
    z_series = load_nsigma_deviations(
        sample,
        allowed_channels,
        channels_meta,
        n_points,
        ref_start_s=REF_START_S,
        ref_end_s=REF_END_S,
    )
    anchor = float(sample["anchor_time_s"])

    onset_step: dict[str, int] = {}
    onset_time_s: dict[str, float | None] = {}
    window_max_score: dict[str, float] = {}
    onset_step_score: dict[str, float] = {}
    window_top_ch: dict[str, str] = {}
    onset_top_ch: dict[str, str] = {}
    region_series: dict[str, list[float]] = {}

    for r in regions:
        chs = region_to_channels[r]
        if not chs:
            region_series[r] = [0.0] * n_points
            window_max_score[r] = 0.0
            window_top_ch[r] = "NONE"
            onset_step[r] = NO_BREACH_STEP
            onset_time_s[r] = None
            onset_step_score[r] = 0.0
            onset_top_ch[r] = "NONE"
            continue
        # Per-time-step max across channels belonging to region r
        r_series: list[float] = []
        r_step_ch: list[str] = []
        for k in range(n_points):
            best_c = max(chs, key=lambda c: (z_series[c][k], -chs.index(c)))
            r_series.append(z_series[best_c][k])
            r_step_ch.append(best_c)
        region_series[r] = r_series

        # Full-window max (identical to E1.1)
        ch_max = {c: max(z_series[c]) for c in chs}
        top_c_win = max(chs, key=lambda c: (ch_max[c], -chs.index(c)))
        window_max_score[r] = ch_max[top_c_win]
        window_top_ch[r] = top_c_win

        # Earliest step k where region r breaches threshold tau
        k_hit = NO_BREACH_STEP
        for k, val in enumerate(r_series):
            if val >= tau:
                k_hit = k
                break
        onset_step[r] = k_hit
        if k_hit < NO_BREACH_STEP:
            onset_time_s[r] = anchor + k_hit * SAMPLING_DT_S
            onset_step_score[r] = r_series[k_hit]
            onset_top_ch[r] = r_step_ch[k_hit]
        else:
            onset_time_s[r] = None
            onset_step_score[r] = window_max_score[r]
            onset_top_ch[r] = top_c_win

    min_k = min(onset_step.values())
    fallback = min_k >= NO_BREACH_STEP
    if fallback:
        first_batch: list[str] = []
        first_breach_time_s: float | None = None
    else:
        first_batch = [r for r in regions if onset_step[r] == min_k]
        first_breach_time_s = anchor + min_k * SAMPLING_DT_S

    return {
        "anchor_time_s": anchor,
        "onset_step": onset_step,
        "onset_time_s": onset_time_s,
        "window_max_score": window_max_score,
        "onset_step_score": onset_step_score,
        "window_top_ch": window_top_ch,
        "onset_top_ch": onset_top_ch,
        "region_series": region_series,
        "min_onset_step": min_k,
        "first_batch_regions": first_batch,
        "first_breach_time_s": first_breach_time_s,
        "fallback_to_e1": fallback,
    }


def run_e2_on_samples(
    samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    region_to_channels: dict[str, list[str]],
    n_points: int,
    tau: float,
    arb_mode: str = "window_max",
) -> list[dict[str, object]]:
    assert arb_mode in ARB_MODES, f"Unsupported arb_mode: {arb_mode}"
    preds: list[dict[str, object]] = []

    for s in samples:
        feat = extract_region_onset_features(
            s, regions, allowed_channels, channels_meta, region_to_channels, n_points, tau
        )
        onset_step: dict[str, int] = feat["onset_step"]  # type: ignore[assignment]
        onset_time_s: dict[str, float | None] = feat["onset_time_s"]  # type: ignore[assignment]
        fallback = bool(feat["fallback_to_e1"])

        if fallback:
            primary_key = {r: 0 for r in regions}
            sec_scores: dict[str, float] = feat["window_max_score"]  # type: ignore[assignment]
            ev_ch_map: dict[str, str] = feat["window_top_ch"]  # type: ignore[assignment]
        else:
            primary_key = onset_step
            if arb_mode == "window_max":
                sec_scores = feat["window_max_score"]  # type: ignore[assignment]
                ev_ch_map = feat["window_top_ch"]  # type: ignore[assignment]
            else:
                sec_scores = feat["onset_step_score"]  # type: ignore[assignment]
                ev_ch_map = feat["onset_top_ch"]  # type: ignore[assignment]

        true_reg = str(s["source_region"])
        rk = rank_regions_lexicographic_conservative(primary_key, sec_scores, regions, true_reg)
        top1_reg = str(rk["top1_region"])

        # E2's own A/B 2-way comparison (onset priority first, then secondary score)
        ka, kb = primary_key["SG_A"], primary_key["SG_B"]
        sa, sb = sec_scores["SG_A"], sec_scores["SG_B"]
        if (ka < kb) or (ka == kb and sa > sb + 1e-12):
            ab_pred = "SG_A"
        elif (kb < ka) or (ka == kb and sb > sa + 1e-12):
            ab_pred = "SG_B"
        else:
            ab_pred = "TIE"

        first_batch: list[str] = feat["first_batch_regions"]  # type: ignore[assignment]
        # Sort first_batch by secondary score descending for readable CSV evidence
        first_batch_sorted = sorted(first_batch, key=lambda r: (-sec_scores[r], regions.index(r)))

        fb_t = feat["first_breach_time_s"]
        tr_t = onset_time_s[true_reg]
        t1_t = onset_time_s[top1_reg]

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
                "top1_evidence_channel": ev_ch_map[top1_reg],
                "true_evidence_channel": ev_ch_map[true_reg],
                "e4_scram_status": s["e4_scram_status"],
                "ab_2way_pred": ab_pred,
                "first_breach_time_s": "" if fb_t is None else f"{float(fb_t):.1f}",
                "first_breach_batch_size": len(first_batch_sorted),
                "first_breach_regions": "|".join(first_batch_sorted),
                "true_onset_time_s": "" if tr_t is None else f"{float(tr_t):.1f}",
                "top1_onset_time_s": "" if t1_t is None else f"{float(t1_t):.1f}",
                "true_in_first_batch": (not fallback) and (true_reg in first_batch),
                "fallback_to_e1": fallback,
            }
        )
    return preds


def summarize_onset_diagnostics(preds: list[dict[str, object]]) -> dict[str, object]:
    n = len(preds)
    n_fallback = sum(1 for p in preds if p["fallback_to_e1"])
    n_true_breached = sum(1 for p in preds if p["true_onset_time_s"] != "")
    n_true_first_batch = sum(1 for p in preds if p["true_in_first_batch"])
    n_true_unique_first = sum(
        1 for p in preds if p["true_in_first_batch"] and int(p["first_breach_batch_size"]) == 1
    )
    batch_sizes = [int(p["first_breach_batch_size"]) for p in preds if not p["fallback_to_e1"]]

    by_cls: dict[str, list[dict[str, object]]] = defaultdict(list)
    for p in preds:
        by_cls[str(p["accident_class"])].append(p)

    per_class: dict[str, dict[str, object]] = {}
    for cls in sorted(by_cls.keys()):
        items = by_cls[cls]
        m = len(items)
        b_sizes = [int(p["first_breach_batch_size"]) for p in items if not p["fallback_to_e1"]]
        fb_times = [float(p["first_breach_time_s"]) for p in items if p["first_breach_time_s"] != ""]
        tr_times = [float(p["true_onset_time_s"]) for p in items if p["true_onset_time_s"] != ""]
        per_class[cls] = {
            "source_region": str(items[0]["true_region"]),
            "n": m,
            "fallback_count": sum(1 for p in items if p["fallback_to_e1"]),
            "true_breached_rate": round(sum(1 for p in items if p["true_onset_time_s"] != "") / m, 4),
            "true_in_first_batch_rate": round(sum(1 for p in items if p["true_in_first_batch"]) / m, 4),
            "true_unique_first_rate": round(
                sum(1 for p in items if p["true_in_first_batch"] and int(p["first_breach_batch_size"]) == 1) / m,
                4,
            ),
            "median_first_batch_size": statistics.median(b_sizes) if b_sizes else 0,
            "median_first_breach_time_s": statistics.median(fb_times) if fb_times else None,
            "median_true_onset_time_s": statistics.median(tr_times) if tr_times else None,
        }

    return {
        "n": n,
        "fallback_count": n_fallback,
        "fallback_rate": round(n_fallback / n, 6) if n else 0.0,
        "true_breached_rate": round(n_true_breached / n, 6) if n else 0.0,
        "true_in_first_batch_rate": round(n_true_first_batch / n, 6) if n else 0.0,
        "true_unique_first_rate": round(n_true_unique_first / n, 6) if n else 0.0,
        "median_first_batch_size": statistics.median(batch_sizes) if batch_sizes else 0,
        "mean_first_batch_size": round(sum(batch_sizes) / len(batch_sizes), 2) if batch_sizes else 0.0,
        "per_class": per_class,
    }


def audit_dev_grid(
    dev_samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    region_to_channels: dict[str, list[str]],
) -> tuple[list[dict[str, object]], float, str]:
    """Strictly dev-only threshold & arbitration-mode audit on main_6pt."""
    audit_rows: list[dict[str, object]] = []
    for mode in ARB_MODES:
        for tau in TAU_GRID:
            preds = run_e2_on_samples(
                dev_samples,
                regions,
                allowed_channels,
                channels_meta,
                region_to_channels,
                MAIN_WINDOW_POINTS,
                tau=tau,
                arb_mode=mode,
            )
            m = compute_ranking_metrics(preds)
            od = summarize_onset_diagnostics(preds)
            audit_rows.append(
                {
                    "tau": tau,
                    "arb_mode": mode,
                    "hit_at_1": m["hit_at_1"],
                    "hit_at_3": m["hit_at_3"],
                    "hit_at_5": m["hit_at_5"],
                    "avg_at_5": m["avg_at_5"],
                    "mrr": m["mrr"],
                    "macro_hit_at_1": m["macro_hit_at_1"],
                    "fallback_count": od["fallback_count"],
                    "true_in_first_batch_rate": od["true_in_first_batch_rate"],
                    "true_unique_first_rate": od["true_unique_first_rate"],
                    "median_first_batch_size": od["median_first_batch_size"],
                }
            )

    # Deterministic selection strictly on dev main_6pt:
    # maximize Hit@1, then Hit@3, then minimize fallbacks, then prefer smallest tau
    # (avoids chasing tiny rank-9-vs-10 MRR noise at high tau that drops true-source onset recall),
    # then window_max.
    best = max(
        audit_rows,
        key=lambda r: (
            float(r["hit_at_1"]),
            float(r["hit_at_3"]),
            -int(r["fallback_count"]),
            -float(r["tau"]),
            1 if r["arb_mode"] == "window_max" else 0,
        ),
    )
    return audit_rows, float(best["tau"]), str(best["arb_mode"])


def write_e2_report(results: dict[str, object]) -> None:
    m6 = results["main_6pt"]  # type: ignore[index]
    e3 = results["early_3pt"]  # type: ignore[index]
    tau_star = results["frozen_tau"]
    mode_star = results["frozen_arb_mode"]

    lines: list[str] = [
        "# Stage 2 — E2 消融报告（首批越限 + 偏差裁决）",
        "",
        f"- **协议版本**：`{STAGE2_PROTOCOL_VERSION}` / 变体 `E2 (First-Breach Onset + Deviation Arbitration)`",
        f"- **冻结配置（严格仅在 `dev_180` 6 点主窗锁定）**：越限阈值 $\\tau^* = {tau_star}\\sigma$，同批偏差裁决方式 `{mode_star}`。",
        "- **输入一致性与防泄漏核验**：与 `E1.1` 完全相同的 18 个候选物理区域、70 个白名单活跃常规通道（0 禁用泄漏字段）、故障前参考窗 `W_ref = [10..100] s` 与 `train`-only 稳健尺度下限。",
        "- **排序规则**：按区域首次越过 $\\tau^*$ 的原生采样步 $k_{\\text{onset}}(r)$ 升序排列（首批越限严格优先）；同一采样步内按偏差得分降序裁决（保守悲观平局排名）；全窗无任何区域越限时回退 `E1.1` 并记录 `fallback_to_e1 = True`。",
        "",
        "---",
        "",
        "## 一、`dev_180` 阈值与同批裁决审计表（冻结测试前）",
        "",
        "| 同批裁决方式 | 阈值 $\\tau$ | `dev Hit@1` | `dev Hit@3` | `dev MRR` | Macro `Hit@1` | 真源进首批比例 | 中位首批区域数 | 回退数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results["dev_grid_audit_main6pt"]:  # type: ignore[index]
        mark = " **(选定)**" if (r["tau"] == tau_star and r["arb_mode"] == mode_star) else ""
        lines.append(
            f"| `{r['arb_mode']}`{mark} | `{r['tau']}σ` | {r['hit_at_1']:.4f} | {r['hit_at_3']:.4f} | "
            f"{r['mrr']:.4f} | {r['macro_hit_at_1']:.4f} | {r['true_in_first_batch_rate']*100:.1f}% | "
            f"{r['median_first_batch_size']} | {r['fallback_count']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、主指标汇总（`Hit@1`、`Hit@3`、`Hit@5 / Avg@5`、`MRR`）",
            "",
            "| 窗口与评估切片 | 样本数 (组数) | `Hit@1` (95% CI) | `Hit@3` | `Hit@5` / `Avg@5` | `MRR` (95% CI) | Macro `Hit@1` / `MRR` |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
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
            "## 三、配对增益检验：`E2 − E1.1`（主配对）与 `E2 − E1.0`（对照）（同源组聚类 95% CI）",
            "",
            "| 窗口与配对对象 | 评估切片 | `ΔHit@1` (95% CI) | `ΔHit@3` (95% CI) | `ΔMRR` (95% CI) | Stage 1 A/B 2-way |",
            "| --- | --- | :---: | :---: | :---: | :---: |",
        ]
    )
    for wlbl, blk in [("6pt主窗", m6), ("3pt早窗", e3)]:
        ab = blk["stage1_ab_2way_regression"]
        ab_str = f"**{ab['balanced_accuracy_2way']:.4f}** ({ab['recall_A']:.2f}/{ab['recall_B']:.2f})"
        for plbl, pkey, slbl in [
            ("E2 − E1.1 (主配对)", "paired_diff_e2_minus_e1_1_test178", "test_178"),
            ("E2 − E1.1 (独立未见)", "paired_diff_e2_minus_e1_1_indep136", "indep_136"),
            ("E2 − E1.0 (工程对照)", "paired_diff_e2_minus_e1_0_test178", "test_178"),
        ]:
            d = blk[pkey]
            lines.append(
                f"| {wlbl} · {plbl} | `{slbl}` | "
                f"**{d['hit_at_1_diff']:+.4f}** `[{d['hit_at_1_ci95'][0]:+.3f}, {d['hit_at_1_ci95'][1]:+.3f}]` | "
                f"{d['hit_at_3_diff']:+.4f} `[{d['hit_at_3_ci95'][0]:+.3f}, {d['hit_at_3_ci95'][1]:+.3f}]` | "
                f"**{d['mrr_diff']:+.4f}** `[{d['mrr_ci95'][0]:+.3f}, {d['mrr_ci95'][1]:+.3f}]` | "
                f"{ab_str if slbl == 'test_178' and '主配对' in plbl else '—'} |"
            )

    # Zero-tuning canonical anchor reference
    ca6 = m6["canonical_3sigma_window_max_test178"]
    ca6d = ca6["paired_diff_minus_e1_1"]
    lines.extend(
        [
            "",
            f"> **零调参规范锚点对照（$\\tau = {CANONICAL_TAU}\\sigma$, `{CANONICAL_MODE}`, `test_178`, `main_6pt`）**："
            f"`Hit@1 = {ca6['metrics']['hit_at_1']:.4f}` (`ΔHit@1 = {ca6d['hit_at_1_diff']:+.4f}` "
            f"`[{ca6d['hit_at_1_ci95'][0]:+.3f}, {ca6d['hit_at_1_ci95'][1]:+.3f}]`), "
            f"`Hit@3 = {ca6['metrics']['hit_at_3']:.4f}`, `MRR = {ca6['metrics']['mrr']:.4f}` "
            f"(`ΔMRR = {ca6d['mrr_diff']:+.4f}`), 回退数 `{ca6['onset_diagnostics']['fallback_count']}`。",
            "",
            "---",
            "",
            "## 四、首批越限诊断（冻结测试集 178 例，6 点主窗）",
            "",
        ]
    )
    od6 = m6["onset_diagnostics_test178"]
    lines.extend(
        [
            f"- **无越限回退数**：`{od6['fallback_count']} / {od6['n']}`（`{od6['fallback_rate']*100:.2f}%`）",
            f"- **真实源区越限比例**：`{od6['true_breached_rate']*100:.2f}%`；**进入首批越限比例**：**`{od6['true_in_first_batch_rate']*100:.2f}%`**；**唯一最早越限比例**：`{od6['true_unique_first_rate']*100:.2f}%`",
            f"- **首批并发越限区域数**：中位数 **`{od6['median_first_batch_size']} / 18`**，均值 `{od6['mean_first_batch_size']} / 18`",
            "",
            "| 事故类别 | 真实源区 | 样本数 | 越限比例 | 进入首批比例 | 唯一最早比例 | 中位首批区域数 | 中位首批时刻 | 中位真源起跳时刻 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cls, info in od6["per_class"].items():
        fb_t = "—" if info["median_first_breach_time_s"] is None else f"{info['median_first_breach_time_s']:.0f} s"
        tr_t = "—" if info["median_true_onset_time_s"] is None else f"{info['median_true_onset_time_s']:.0f} s"
        lines.append(
            f"| `{cls}` | `{info['source_region']}` | {info['n']} | {info['true_breached_rate']*100:.1f}% | "
            f"{info['true_in_first_batch_rate']*100:.1f}% | {info['true_unique_first_rate']*100:.1f}% | "
            f"{info['median_first_batch_size']} | {fb_t} | {tr_t} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 五、冻结测试集（178 例，6 点主窗）分源区域与分事故明细",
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

    out_md = STAGE2_OUTPUTS_DIR / "e2_onset_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE2_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assets = load_frozen_stage2_assets()
    regions: list[str] = assets["regions"]  # type: ignore[assignment]
    allowed_channels: list[str] = assets["allowed_channels"]  # type: ignore[assignment]
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    region_to_channels: dict[str, list[str]] = assets["region_to_channels"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = assets["samples"]  # type: ignore[assignment]

    dev_samples = [s for s in samples if s["split"] == "dev"]
    dev_grid, tau_star, mode_star = audit_dev_grid(
        dev_samples, regions, allowed_channels, channels_meta, region_to_channels
    )

    results: dict[str, object] = {
        "variant": "E2_FirstBreach_Onset_Deviation",
        "protocol_version": STAGE2_PROTOCOL_VERSION,
        "ref_window_s": [REF_START_S, REF_END_S],
        "dev_grid_audit_main6pt": dev_grid,
        "frozen_tau": tau_star,
        "frozen_arb_mode": mode_star,
        "canonical_anchor": {"tau": CANONICAL_TAU, "arb_mode": CANONICAL_MODE},
        "n_candidate_regions": len(regions),
        "n_allowed_channels": len(allowed_channels),
        "forbidden_channels_in_input": 0,
    }

    for win_name, n_pts in [("main_6pt", MAIN_WINDOW_POINTS), ("early_3pt", EARLY_WINDOW_POINTS)]:
        preds_e2 = run_e2_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels,
            n_pts, tau=tau_star, arb_mode=mode_star,
        )
        preds_e1_1 = run_e1_1_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels, n_pts
        )
        preds_e1_0 = run_e1_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels, n_pts, agg_mode="max"
        )

        pred_dir = STAGE2_OUTPUTS_DIR / "predictions" / "e2" / win_name
        all_m = save_and_verify_predictions(pred_dir / "all_891.csv", preds_e2, extra_fields=E2_EXTRA_FIELDS)

        test_e2 = [p for p in preds_e2 if p["split"] == "test"]
        test_e1_1 = [p for p in preds_e1_1 if p["split"] == "test"]
        test_e1_0 = [p for p in preds_e1_0 if p["split"] == "test"]
        test_m = save_and_verify_predictions(pred_dir / "test_178.csv", test_e2, extra_fields=E2_EXTRA_FIELDS)

        indep_e2 = [p for p in preds_e2 if p["eval_role"] == "independent_unseen_test"]
        indep_e1_1 = [p for p in preds_e1_1 if p["eval_role"] == "independent_unseen_test"]

        # Also evaluate zero-tuning canonical anchor on test_178 for transparency
        test_samples = [s for s in samples if s["split"] == "test"]
        test_canon = run_e2_on_samples(
            test_samples, regions, allowed_channels, channels_meta, region_to_channels,
            n_pts, tau=CANONICAL_TAU, arb_mode=CANONICAL_MODE,
        )

        slice_defs = {
            "test_178": test_e2,
            "independent_unseen_test_136": indep_e2,
            "stage1_regression_test_42": [p for p in preds_e2 if p["eval_role"] == "stage1_regression_test"],
            "dev_180": [p for p in preds_e2 if p["split"] == "dev"],
            "all_891_reference": preds_e2,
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
            "stage1_ab_2way_regression": compute_ab_2way_regression(preds_e2),
            "onset_diagnostics_test178": summarize_onset_diagnostics(test_e2),
            "paired_diff_e2_minus_e1_1_test178": paired_cluster_bootstrap_diff(test_e2, test_e1_1),
            "paired_diff_e2_minus_e1_1_indep136": paired_cluster_bootstrap_diff(indep_e2, indep_e1_1),
            "paired_diff_e2_minus_e1_0_test178": paired_cluster_bootstrap_diff(test_e2, test_e1_0),
            "canonical_3sigma_window_max_test178": {
                "metrics": compute_ranking_metrics(test_canon),
                "onset_diagnostics": summarize_onset_diagnostics(test_canon),
                "paired_diff_minus_e1_1": paired_cluster_bootstrap_diff(test_canon, test_e1_1),
            },
            "slices": slices_out,
        }

    out_json = STAGE2_OUTPUTS_DIR / "e2_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_e2_report(results)

    print(f"[OK] E2 completed & verified on disk. Frozen on dev_180: tau*={tau_star}sigma, arb_mode={mode_star}")
    print("\n=== Dev-180 Grid Audit (main_6pt) ===")
    for r in dev_grid:
        star = " <-- SELECTED" if (r["tau"] == tau_star and r["arb_mode"] == mode_star) else ""
        print(
            f"  mode={r['arb_mode']:14s} tau={r['tau']:5.1f} | Hit@1={r['hit_at_1']:.4f} | Hit@3={r['hit_at_3']:.4f} | "
            f"MRR={r['mrr']:.4f} | true_1st={r['true_in_first_batch_rate']*100:5.1f}% | med_batch={r['median_first_batch_size']:4.1f} | fb={r['fallback_count']}{star}"
        )

    for win_name in ("main_6pt", "early_3pt"):
        blk = results[win_name]  # type: ignore[index]
        ab = blk["stage1_ab_2way_regression"]
        od = blk["onset_diagnostics_test178"]
        d11 = blk["paired_diff_e2_minus_e1_1_test178"]
        d136 = blk["paired_diff_e2_minus_e1_1_indep136"]
        ca = blk["canonical_3sigma_window_max_test178"]
        print(
            f"\n=== E2 [{win_name}] | A/B 2-way={ab['balanced_accuracy_2way']:.4f} | "
            f"onset: fb={od['fallback_count']}, true_1st={od['true_in_first_batch_rate']*100:.1f}%, "
            f"med_batch={od['median_first_batch_size']}/18 ==="
        )
        print(
            f"  Paired (E2 - E1.1) test_178 : dHit@1={d11['hit_at_1_diff']:+.4f} {d11['hit_at_1_ci95']} | "
            f"dHit@3={d11['hit_at_3_diff']:+.4f} {d11['hit_at_3_ci95']} | dMRR={d11['mrr_diff']:+.4f} {d11['mrr_ci95']}"
        )
        print(
            f"  Paired (E2 - E1.1) indep_136: dHit@1={d136['hit_at_1_diff']:+.4f} {d136['hit_at_1_ci95']} | "
            f"dHit@3={d136['hit_at_3_diff']:+.4f} {d136['hit_at_3_ci95']} | dMRR={d136['mrr_diff']:+.4f} {d136['mrr_ci95']}"
        )
        print(
            f"  Canonical (3s, win_max) t178: Hit@1={ca['metrics']['hit_at_1']:.4f} (d={ca['paired_diff_minus_e1_1']['hit_at_1_diff']:+.4f}) | "
            f"Hit@3={ca['metrics']['hit_at_3']:.4f} | MRR={ca['metrics']['mrr']:.4f}"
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

    print("\n=== E2 [main_6pt] Test-178 Per-Region Breakdown ===")
    for reg, info in results["main_6pt"]["slices"]["test_178"]["metrics"]["per_region"].items():  # type: ignore[index]
        print(
            f"  {reg:10s} (N={info['n']:2d}) | Hit@1={info['hit_at_1']:.4f} | Hit@3={info['hit_at_3']:.4f} | "
            f"Hit@5={info['hit_at_5']:.4f} | MRR={info['mrr']:.4f} | MeanRk={info['mean_rank']:5.2f} | "
            f"Confused={info['top_confused_regions']}"
        )


if __name__ == "__main__":
    main()
