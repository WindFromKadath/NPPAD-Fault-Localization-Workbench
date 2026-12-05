"""Stage 2 — E4.1 Alignment (Ouyang et al. 2005 MFM Pre-Trip Multi-Step Consistency).

Aligns Stage 2 E4 with Ouyang, Yang, Yoshikawa & Zhou (JNST 2005, 42(8), 695-705):
  - §IV-6 & Table 6 (Pre-Trip vs Post-Trip Regime Boundary):
      Evaluates whether truncating strictly before reactor trip (`t < t_scram`) improves
      multi-frame causal diagnosis on NPPAD (`dt = 10 s`), honestly contrasting against
      Ouyang's 1 s RELAP5 setting.
  - §V-1 Eq. (3) & Fig. 13 (Temporal Consistency Intersection R_t = E_{t-1} ∩ E_t):
      Evaluates frame-wise E3.1 (`v1.2-ccpg` known-causal-graph) scores across all valid
      frames k = 0..L-1 and combines them via:
        1. `min_score_intersection`: S_min(r) = min_k S^(k)(r)  (strict continuous intersection)
        2. `decayed_borda` (lambda in {0.3, 0.5, 0.7, 1.0}):
             S_cons(r) = sum_k (lambda^k * (|V|+1 - rank^(k)(r))) / sum_k lambda^k
           where lambda -> 0 recovers single first-frame E3.1 and lambda = 1.0 is equal-weight
           multi-frame rank consistency.
  - Strict Zero-Leakage Protocol:
      All candidate consistency modes are audited strictly on `dev_180` (`eligible_dev_160`
      and full `dev_180`), locking ONE primary configuration before evaluating `test_178`,
      `eligible_test_159`, and `truncated_test_44`.
      Also reports `min_score_intersection` and `borda (lambda=1.0)` transparently.

Outputs:
  - outputs/stage2/predictions/e4_1/{pretrip_elig_test_159,fix6pt_test_178,fix6pt_all_891}.csv
  - outputs/stage2/e4_1_results.json
  - outputs/stage2/e4_1_mfm_report.md

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import json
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
    MAIN_WINDOW_POINTS,
    SAMPLING_DT_S,
    STAGE2_OUTPUTS_DIR,
    STAGE2_PROTOCOL_VERSION,
)
from run_e1 import compute_ab_2way_regression
from run_e1_1 import REF_END_S, REF_START_S
from run_e2 import NO_BREACH_STEP
from run_e3 import (
    E3_FROZEN_TAU,
    audit_dev_graph_configs,
    build_known_graph_structures,
    run_e3_on_samples,
    score_known_graph_arbitration,
)
from run_e3_1 import build_ccpg_decoupled_assets, exact_mcnemar_test, fmt_p

E4_1_EXTRA_FIELDS = [
    "actual_window_points",
    "actual_window_end_s",
    "e4_window_truncated",
    "consistency_mode",
    "e3_1_true_rank",
    "rank_delta_vs_e3_1",
]

CANDIDATE_MODES: list[dict[str, object]] = [
    {"id": "min_score_intersection", "kind": "min_score", "decay": 1.0},
    {"id": "decayed_borda_l03", "kind": "decayed_borda", "decay": 0.3},
    {"id": "decayed_borda_l05", "kind": "decayed_borda", "decay": 0.5},
    {"id": "decayed_borda_l07", "kind": "decayed_borda", "decay": 0.7},
    {"id": "decayed_borda_l10", "kind": "decayed_borda", "decay": 1.0},
]

_FRAME_SCORE_CACHE: dict[tuple[str, int], list[dict[str, float]]] = {}


def get_frame_e3_1_scores(
    sample: dict[str, object],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    r2c_v12: dict[str, list[str]],
    graph_v12: dict[str, object],
    cfg_v12: dict[str, object],
    n_points: int,
) -> list[dict[str, float]]:
    """Compute & cache per-frame E3.1 known-graph scores S^(k)(r) for k = 0..n_points-1."""
    tid = str(sample["trajectory_id"])
    ckey = (tid, n_points)
    if ckey in _FRAME_SCORE_CACHE:
        return _FRAME_SCORE_CACHE[ckey]

    z_ser = load_nsigma_deviations(
        sample, allowed_channels, channels_meta, n_points, ref_start_s=REF_START_S, ref_end_s=REF_END_S
    )
    frame_scores: list[dict[str, float]] = []
    for k in range(n_points):
        f_sc: dict[str, float] = {}
        f_pk: dict[str, int] = {}
        for r in regions:
            rc = r2c_v12[r]
            v = max((z_ser[c][k] for c in rc), default=0.0)
            f_sc[r] = v
            f_pk[r] = 0 if v >= E3_FROZEN_TAU else NO_BREACH_STEP
        fb = all(v >= NO_BREACH_STEP for v in f_pk.values())
        pseudo = {
            "fallback_to_e1": fb,
            "onset_step": f_pk,
            "onset_step_score": f_sc,
            "window_max_score": f_sc,
        }
        g_out = score_known_graph_arbitration(
            pseudo,
            regions,
            graph_v12,
            family=str(cfg_v12["family"]),
            alpha=float(cfg_v12.get("alpha", 1.0)),
            beta=float(cfg_v12.get("beta", 0.5)),
            n_hops=int(cfg_v12.get("n_hops", 2)),
        )
        # Preserve breach priority inside each frame by giving breached regions a large offset
        pk_k: dict[str, int] = g_out["primary_key"]  # type: ignore[assignment]
        sc_k: dict[str, float] = g_out["scores"]  # type: ignore[assignment]
        combined_k = {r: (1000.0 if pk_k[r] < NO_BREACH_STEP else 0.0) + sc_k[r] for r in regions}
        frame_scores.append(combined_k)

    _FRAME_SCORE_CACHE[ckey] = frame_scores
    return frame_scores


def run_e4_1_on_samples(
    samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    r2c_v12: dict[str, list[str]],
    graph_v12: dict[str, object],
    cfg_v12: dict[str, object],
    mode_cfg: dict[str, object],
    window_points_by_tid: dict[str, int] | None = None,
    default_points: int = MAIN_WINDOW_POINTS,
    e3_1_ranks_by_tid: dict[str, int] | None = None,
) -> list[dict[str, object]]:
    """Run Ouyang Eq.(3)-inspired multi-step temporal consistency over E3.1 frame scores."""
    kind = str(mode_cfg["kind"])
    decay = float(mode_cfg.get("decay", 1.0))
    mode_id = str(mode_cfg["id"])
    n_reg = len(regions)

    preds: list[dict[str, object]] = []
    for s in samples:
        tid = str(s["trajectory_id"])
        pts = window_points_by_tid[tid] if (window_points_by_tid and tid in window_points_by_tid) else default_points
        anchor = float(s["anchor_time_s"])
        end_s = anchor + (pts - 1) * SAMPLING_DT_S

        frames = get_frame_e3_1_scores(
            s, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, cfg_v12, pts
        )
        if kind == "min_score":
            agg_scores = {r: min(f[r] for f in frames) for r in regions}
        elif kind == "decayed_borda":
            weights = [decay**k for k in range(len(frames))]
            w_sum = sum(weights)
            agg_scores = {r: 0.0 for r in regions}
            for w, fsc in zip(weights, frames):
                for r in regions:
                    rk_r = int(rank_regions_conservative(fsc, regions, r)["true_rank"])
                    agg_scores[r] += (w / w_sum) * float(n_reg + 1 - rk_r)
        else:
            raise ValueError(f"Unknown E4.1 kind: {kind}")

        true_reg = str(s["source_region"])
        rk = rank_regions_conservative(agg_scores, regions, true_reg)
        top1_reg = str(rk["top1_region"])

        sa, sb = agg_scores["SG_A"], agg_scores["SG_B"]
        ab_pred = "SG_A" if sa > sb + 1e-12 else ("SG_B" if sb > sa + 1e-12 else "TIE")

        # Top evidence channel at first frame for traceability
        z_ser = load_nsigma_deviations(
            s, allowed_channels, channels_meta, pts, ref_start_s=REF_START_S, ref_end_s=REF_END_S
        )
        top1_ch = max(r2c_v12[top1_reg], key=lambda c: max(z_ser[c]))
        true_ch = max(r2c_v12[true_reg], key=lambda c: max(z_ser[c]))
        e31_rk = e3_1_ranks_by_tid[tid] if (e3_1_ranks_by_tid and tid in e3_1_ranks_by_tid) else int(rk["true_rank"])

        preds.append(
            {
                "trajectory_id": tid,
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
                "top1_evidence_channel": top1_ch,
                "true_evidence_channel": true_ch,
                "e4_scram_status": s["e4_scram_status"],
                "ab_2way_pred": ab_pred,
                "actual_window_points": pts,
                "actual_window_end_s": f"{end_s:.1f}",
                "e4_window_truncated": bool(pts < default_points),
                "consistency_mode": mode_id,
                "e3_1_true_rank": e31_rk,
                "rank_delta_vs_e3_1": e31_rk - int(rk["true_rank"]),
            }
        )
    return preds


def write_e4_1_report(results: dict[str, object]) -> None:
    cfg = results["frozen_e4_1_mode"]  # type: ignore[index]
    dev_a = results["dev_audit"]  # type: ignore[index]
    pt = results["pretrip_vs_fix6pt_test"]  # type: ignore[index]
    f6 = results["fix6pt_vs_e3_1_test"]  # type: ignore[index]
    alt = results["alternative_modes_test"]  # type: ignore[index]

    lines: list[str] = [
        "# Stage 2 — E4.1 报告（Ouyang et al. 2005 MFM 多步时间一致性与停堆边界对齐）",
        "",
        f"- **协议版本**：`{STAGE2_PROTOCOL_VERSION}` / 变体 `E4.1 (MFM Multi-Step Temporal Consistency)`",
        "- **论文对齐依据**：Ouyang, Yang, Yoshikawa & Zhou (*JNST* 2005, 42(8), 695–705)：",
        "  - §V-1 Eq. (3) 与 Fig. 13：在多时间片上执行候选一致性交集 $R_t = E_{t-1} \\cap E_t$ 以滤除单帧瞬时伪根因；",
        "  - §IV-6 与 Table 6：检验反应堆停堆前截窗（`PreTrip`）与固定 6 点窗（`Fix6pt`）在多帧一致性下的真实差异。",
        f"- **冻结主配置（严格仅在 `dev_180` 锁定）**：`{cfg['id']}`（`kind={cfg['kind']}`, `decay={cfg['decay']}`），规则：先保 `Hit@1` 最高（无 `Hit@1` 损失），再最大化 `MRR` 与 `Hit@3`。",
        "",
        "---",
        "",
        "## 一、`dev_180` 多步时间一致性算子审计（冻结测试前，基于 `E3.1 v1.2-ccpg` 逐帧图分）",
        "",
        "| 算子模式 | `dev_180` (固定6pt) `Hit@1 / Hit@3 / Hit@5 / MRR` | `dev_elig_160` (停堆前) `Hit@1 / Hit@3 / Hit@5 / MRR` |",
        "| --- | :---: | :---: |",
    ]
    for r in dev_a:
        mark = " **(选定)**" if r["id"] == cfg["id"] else ""
        mf = r["dev_180_fix6pt"]
        mp = r["dev_elig_160_pretrip"]
        lines.append(
            f"| `{r['id']}`{mark} | **`{mf['hit_at_1']:.4f}`** / `{mf['hit_at_3']:.4f}` / `{mf['hit_at_5']:.4f}` / `{mf['mrr']:.4f}` | "
            f"`{mp['hit_at_1']:.4f}` / `{mp['hit_at_3']:.4f}` / `{mp['hit_at_5']:.4f}` / `{mp['mrr']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、停堆截窗检验（`E4.1_PreTrip − E4.1_Fix6pt`，冻结测试集同批配对）",
            "",
            "| 评估子集 | 样本数 (组数) | `Fix6pt` `Hit@1 / Hit@3 / MRR` | `PreTrip` `Hit@1 / Hit@3 / MRR` | `ΔHit@1` (95% CI) | `ΔHit@3` (95% CI) | `ΔMRR` (95% CI) |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for skey, sname in [("truncated_test_44", "实际截断子集 (`truncated_test_44`)"), ("eligible_test_159", "全量有效停堆前子集 (`eligible_test_159`)")]:
        blk = pt[skey]
        mf = blk["fix6pt_metrics"]
        mp = blk["pretrip_metrics"]
        d = blk["paired_pretrip_minus_fix6pt"]
        lines.append(
            f"| {sname} | {mf['n_trajectories']} ({d['n_groups']}g) | "
            f"`{mf['hit_at_1']:.4f} / {mf['hit_at_3']:.4f} / {mf['mrr']:.4f}` | "
            f"`{mp['hit_at_1']:.4f} / {mp['hit_at_3']:.4f} / {mp['mrr']:.4f}` | "
            f"`{d['hit_at_1_diff']:+.4f}` `[{d['hit_at_1_ci95'][0]:+.3f}, {d['hit_at_1_ci95'][1]:+.3f}]` | "
            f"`{d['hit_at_3_diff']:+.4f}` `[{d['hit_at_3_ci95'][0]:+.3f}, {d['hit_at_3_ci95'][1]:+.3f}]` | "
            f"`{d['mrr_diff']:+.4f}` `[{d['mrr_ci95'][0]:+.3f}, {d['mrr_ci95'][1]:+.3f}]` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 三、多步一致性净增益检验：`E4.1 ({cfg['id']}) − E3.1`（冻结测试集全量固定 6 点窗）",
            "",
            "| 评估切片 | `E3.1` `Hit@1 / Hit@3 / Hit@5 / MRR` | **`E4.1` `Hit@1 / Hit@3 / Hit@5 / MRR`** | `ΔHit@1` (95% CI) | **`ΔHit@3` (95% CI)** | **`ΔMRR` (95% CI)** | Stage 1 A/B |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for skey, sname in [
        ("test_178", "冻结测试集全量 (178)"),
        ("independent_unseen_test_136", "独立未见测试集 (136)"),
        ("stage1_regression_test_42", "Stage 1 回归子集 (42)"),
    ]:
        blk = f6[skey]
        m3 = blk["e3_1_metrics"]
        m4 = blk["e4_1_metrics"]
        d = blk["paired_e4_1_minus_e3_1"]
        ab_s = f"**{results['stage1_ab_2way_e4_1']['balanced_accuracy_2way']:.4f}**" if skey == "test_178" else "—"  # type: ignore[index]
        lines.append(
            f"| {sname} | `{m3['hit_at_1']:.4f} / {m3['hit_at_3']:.4f} / {m3['hit_at_5']:.4f} / {m3['mrr']:.4f}` | "
            f"**`{m4['hit_at_1']:.4f} / {m4['hit_at_3']:.4f} / {m4['hit_at_5']:.4f} / {m4['mrr']:.4f}`** | "
            f"`{d['hit_at_1_diff']:+.4f}` `[{d['hit_at_1_ci95'][0]:+.3f}, {d['hit_at_1_ci95'][1]:+.3f}]` | "
            f"**`{d['hit_at_3_diff']:+.4f}`** `[{d['hit_at_3_ci95'][0]:+.3f}, {d['hit_at_3_ci95'][1]:+.3f}]` | "
            f"**`{d['mrr_diff']:+.4f}`** `[{d['mrr_ci95'][0]:+.3f}, {d['mrr_ci95'][1]:+.3f}]` | {ab_s} |"
        )

    lines.extend(
        [
            "",
            "### 附：其他 MFM 多步一致性变体在 `test_178`（固定 6 点窗）上的完整对照",
            "",
            "| 变体 | `Hit@1` | `Hit@3` | `Hit@5` / `Avg@5` | `MRR` | `ΔHit@1 vs E3.1` | `ΔHit@3 vs E3.1` | `ΔMRR vs E3.1` |",
            "| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in alt:
        mm = r["metrics"]
        dd = r["diff_vs_e3_1"]
        lines.append(
            f"| `{r['id']}` | {mm['hit_at_1']:.4f} | **{mm['hit_at_3']:.4f}** | "
            f"{mm['hit_at_5']:.4f} / {mm['avg_at_5']:.4f} | **{mm['mrr']:.4f}** | "
            f"{dd['hit_at_1_diff']:+.4f} | **{dd['hit_at_3_diff']:+.4f}** | {dd['mrr_diff']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 四、`E4.1` 分源区域明细（`test_178`, 固定 6 点窗）",
            "",
            "| 真实源区域 | 样本数 | `Hit@1` | `Hit@3` (`E3.1 → E4.1`) | `Hit@5` | `MRR` | 平均排名 (`E3.1 → E4.1`) | 抢占 Top-1 的区域 |",
            "| --- | ---: | ---: | :---: | ---: | ---: | :---: | --- |",
        ]
    )
    e3_per = f6["test_178"]["e3_1_metrics"]["per_region"]
    for reg, info in f6["test_178"]["e4_1_metrics"]["per_region"].items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        lines.append(
            f"| `{reg}` | {info['n']} | **{info['hit_at_1']:.4f}** | "
            f"`{e3_per[reg]['hit_at_3']:.4f} → {info['hit_at_3']:.4f}` | {info['hit_at_5']:.4f} | "
            f"{info['mrr']:.4f} | `{e3_per[reg]['mean_rank']:.2f} → {info['mean_rank']:.2f}` | {conf} |"
        )

    out_md = STAGE2_OUTPUTS_DIR / "e4_1_mfm_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE2_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assets = load_frozen_stage2_assets()
    regions: list[str] = assets["regions"]  # type: ignore[assignment]
    allowed_channels: list[str] = assets["allowed_channels"]  # type: ignore[assignment]
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    r2c_v11: dict[str, list[str]] = assets["region_to_channels"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = assets["samples"]  # type: ignore[assignment]

    r2c_v12, graph_v12 = build_ccpg_decoupled_assets(
        regions, allowed_channels, r2c_v11, assets["graph"]  # type: ignore[arg-type]
    )
    dev_samples = [s for s in samples if s["split"] == "dev"]
    test_samples = [s for s in samples if s["split"] == "test"]
    _, cfg_v12 = audit_dev_graph_configs(dev_samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12)

    elig_statuses = {"no_scram", "scram_after_window", "truncated_valid"}
    dev_elig = [s for s in dev_samples if str(s["e4_scram_status"]) in elig_statuses]
    test_elig = [s for s in test_samples if str(s["e4_scram_status"]) in elig_statuses]
    test_trunc = [s for s in test_samples if str(s["e4_scram_status"]) == "truncated_valid"]

    win_pts_map: dict[str, int] = {}
    for s in samples:
        tid = str(s["trajectory_id"])
        if str(s["e4_scram_status"]) == "truncated_valid":
            win_pts_map[tid] = int(s["e4_pre_scram_points"])  # type: ignore[arg-type]
        elif str(s["e4_scram_status"]) in elig_statuses:
            win_pts_map[tid] = MAIN_WINDOW_POINTS

    # Baseline E3.1 predictions across all_891 (fixed 6pt)
    e3_1_all = run_e3_on_samples(
        samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, MAIN_WINDOW_POINTS, cfg_v12
    )
    e3_1_ranks_by_tid = {str(p["trajectory_id"]): int(p["true_rank"]) for p in e3_1_all}

    # Strictly dev-only audit across all candidate MFM consistency modes
    dev_audit: list[dict[str, object]] = []
    for mc in CANDIDATE_MODES:
        p_d180 = run_e4_1_on_samples(
            dev_samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, cfg_v12,
            mc, None, MAIN_WINDOW_POINTS, e3_1_ranks_by_tid,
        )
        p_d160_pt = run_e4_1_on_samples(
            dev_elig, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, cfg_v12,
            mc, win_pts_map, MAIN_WINDOW_POINTS, e3_1_ranks_by_tid,
        )
        dev_audit.append(
            {
                "id": mc["id"],
                "mode_cfg": mc,
                "dev_180_fix6pt": compute_ranking_metrics(p_d180),
                "dev_elig_160_pretrip": compute_ranking_metrics(p_d160_pt),
            }
        )

    # Lock ONE primary E4.1 config strictly on dev_180 (maximize Hit@1 first, then MRR, then Hit@3)
    best_row = max(
        dev_audit,
        key=lambda r: (
            float(r["dev_180_fix6pt"]["hit_at_1"]),  # type: ignore[index]
            float(r["dev_180_fix6pt"]["mrr"]),  # type: ignore[index]
            float(r["dev_180_fix6pt"]["hit_at_3"]),  # type: ignore[index]
        ),
    )
    frozen_mode: dict[str, object] = best_row["mode_cfg"]  # type: ignore[assignment]

    # Run frozen E4.1 on all_891 (fixed 6pt) and on test_elig (pre-scram truncated)
    e4_1_all_fix6 = run_e4_1_on_samples(
        samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, cfg_v12,
        frozen_mode, None, MAIN_WINDOW_POINTS, e3_1_ranks_by_tid,
    )
    e4_1_elig_test_pt = run_e4_1_on_samples(
        test_elig, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, cfg_v12,
        frozen_mode, win_pts_map, MAIN_WINDOW_POINTS, e3_1_ranks_by_tid,
    )

    pred_dir = STAGE2_OUTPUTS_DIR / "predictions" / "e4_1"
    e4_1_test_fix6 = [p for p in e4_1_all_fix6 if p["split"] == "test"]
    save_and_verify_predictions(pred_dir / "fix6pt_all_891.csv", e4_1_all_fix6, extra_fields=E4_1_EXTRA_FIELDS)
    save_and_verify_predictions(pred_dir / "fix6pt_test_178.csv", e4_1_test_fix6, extra_fields=E4_1_EXTRA_FIELDS)
    save_and_verify_predictions(pred_dir / "pretrip_elig_test_159.csv", e4_1_elig_test_pt, extra_fields=E4_1_EXTRA_FIELDS)

    by_tid_fix6 = {str(p["trajectory_id"]): p for p in e4_1_test_fix6}
    by_tid_pt = {str(p["trajectory_id"]): p for p in e4_1_elig_test_pt}
    by_tid_e31 = {str(p["trajectory_id"]): p for p in e3_1_all if p["split"] == "test"}

    def paired_pt_block(sub: list[dict[str, object]]) -> dict[str, object]:
        tids = [str(s["trajectory_id"]) for s in sub]
        pf = [by_tid_fix6[t] for t in tids]
        pp = [by_tid_pt[t] for t in tids]
        return {
            "fix6pt_metrics": compute_ranking_metrics(pf),
            "pretrip_metrics": compute_ranking_metrics(pp),
            "paired_pretrip_minus_fix6pt": paired_cluster_bootstrap_diff(pp, pf),
            "exact_mcnemar": exact_mcnemar_test(pp, pf),
        }

    e3_1_test = [p for p in e3_1_all if p["split"] == "test"]
    indep_tids = [str(s["trajectory_id"]) for s in test_samples if s["eval_role"] == "independent_unseen_test"]
    s1_tids = [str(s["trajectory_id"]) for s in test_samples if s["eval_role"] == "stage1_regression_test"]

    def paired_e31_block(tids: list[str]) -> dict[str, object]:
        p4 = [by_tid_fix6[t] for t in tids]
        p3 = [by_tid_e31[t] for t in tids]
        return {
            "e3_1_metrics": compute_ranking_metrics(p3),
            "e4_1_metrics": compute_ranking_metrics(p4),
            "e4_1_bootstrap_ci95": cluster_bootstrap_ci(p4),
            "paired_e4_1_minus_e3_1": paired_cluster_bootstrap_diff(p4, p3),
            "exact_mcnemar": exact_mcnemar_test(p4, p3),
        }

    # Alternative modes on test_178 for transparency
    alt_modes_test: list[dict[str, object]] = []
    for mc in CANDIDATE_MODES:
        pm = run_e4_1_on_samples(
            test_samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, cfg_v12,
            mc, None, MAIN_WINDOW_POINTS, e3_1_ranks_by_tid,
        )
        alt_modes_test.append(
            {
                "id": mc["id"],
                "metrics": compute_ranking_metrics(pm),
                "diff_vs_e3_1": paired_cluster_bootstrap_diff(pm, e3_1_test),
                "mcnemar_vs_e3_1": exact_mcnemar_test(pm, e3_1_test),
            }
        )

    results: dict[str, object] = {
        "variant": "E4.1_MFM_MultiStep_Consistency",
        "protocol_version": STAGE2_PROTOCOL_VERSION,
        "paper_reference": "Ouyang, Yang, Yoshikawa & Zhou (JNST 2005, 42(8), 695-705)",
        "frozen_e4_1_mode": frozen_mode,
        "dev_audit": [
            {
                "id": r["id"],
                "dev_180_fix6pt": r["dev_180_fix6pt"],
                "dev_elig_160_pretrip": r["dev_elig_160_pretrip"],
            }
            for r in dev_audit
        ],
        "stage1_ab_2way_e4_1": compute_ab_2way_regression(e4_1_all_fix6),
        "pretrip_vs_fix6pt_test": {
            "truncated_test_44": paired_pt_block(test_trunc),
            "eligible_test_159": paired_pt_block(test_elig),
        },
        "fix6pt_vs_e3_1_test": {
            "test_178": paired_e31_block([str(s["trajectory_id"]) for s in test_samples]),
            "independent_unseen_test_136": paired_e31_block(indep_tids),
            "stage1_regression_test_42": paired_e31_block(s1_tids),
        },
        "alternative_modes_test": alt_modes_test,
        "forbidden_channels_in_input": 0,
    }

    out_json = STAGE2_OUTPUTS_DIR / "e4_1_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_e4_1_report(results)

    print(f"[OK] E4.1 (MFM Multi-Step Consistency) completed & verified. Frozen on dev_180: {frozen_mode['id']}")
    print("\n=== Dev-180 Audit ===")
    for r in dev_audit:
        mf = r["dev_180_fix6pt"]
        mp = r["dev_elig_160_pretrip"]
        st = " <-- SELECTED" if r["id"] == frozen_mode["id"] else ""
        print(
            f"  {r['id']:24s} | dev180 Fix6: H@1={mf['hit_at_1']:.4f} H@3={mf['hit_at_3']:.4f} H@5={mf['hit_at_5']:.4f} MRR={mf['mrr']:.4f} | "
            f"dev160 PreTrip: H@1={mp['hit_at_1']:.4f} H@3={mp['hit_at_3']:.4f} MRR={mp['mrr']:.4f}{st}"
        )

    print("\n=== Test PreTrip vs Fix6pt (Frozen E4.1) ===")
    for skey in ("truncated_test_44", "eligible_test_159"):
        blk = results["pretrip_vs_fix6pt_test"][skey]  # type: ignore[index]
        d = blk["paired_pretrip_minus_fix6pt"]
        print(
            f"  {skey:20s} | Fix6={blk['fix6pt_metrics']['hit_at_1']:.4f}/{blk['fix6pt_metrics']['hit_at_3']:.4f}/{blk['fix6pt_metrics']['mrr']:.4f} -> "
            f"PreTrip={blk['pretrip_metrics']['hit_at_1']:.4f}/{blk['pretrip_metrics']['hit_at_3']:.4f}/{blk['pretrip_metrics']['mrr']:.4f} | "
            f"dH@1={d['hit_at_1_diff']:+.4f} dH@3={d['hit_at_3_diff']:+.4f} {d['hit_at_3_ci95']} dMRR={d['mrr_diff']:+.4f}"
        )

    print("\n=== Test Fix6pt: E4.1 vs E3.1 ===")
    for skey in ("test_178", "independent_unseen_test_136", "stage1_regression_test_42"):
        blk = results["fix6pt_vs_e3_1_test"][skey]  # type: ignore[index]
        m3 = blk["e3_1_metrics"]
        m4 = blk["e4_1_metrics"]
        d = blk["paired_e4_1_minus_e3_1"]
        print(
            f"  {skey:28s} | E3.1={m3['hit_at_1']:.4f}/{m3['hit_at_3']:.4f}/{m3['hit_at_5']:.4f}/{m3['mrr']:.4f} -> "
            f"E4.1={m4['hit_at_1']:.4f}/{m4['hit_at_3']:.4f}/{m4['hit_at_5']:.4f}/{m4['mrr']:.4f} | "
            f"dH@1={d['hit_at_1_diff']:+.4f} {d['hit_at_1_ci95']} | dH@3={d['hit_at_3_diff']:+.4f} {d['hit_at_3_ci95']} | "
            f"dMRR={d['mrr_diff']:+.4f} {d['mrr_ci95']}"
        )

    print("\n=== All MFM Consistency Modes on test_178 (Fix6pt) ===")
    for r in alt_modes_test:
        mm = r["metrics"]
        dd = r["diff_vs_e3_1"]
        print(
            f"  {r['id']:24s} | H@1={mm['hit_at_1']:.4f} (d={dd['hit_at_1_diff']:+.4f}) | "
            f"H@3={mm['hit_at_3']:.4f} (d={dd['hit_at_3_diff']:+.4f}) | H@5={mm['hit_at_5']:.4f} | "
            f"MRR={mm['mrr']:.4f} (d={dd['mrr_diff']:+.4f})"
        )


if __name__ == "__main__":
    main()
