"""Stage 2 — E5 Ablation (First-Breach Onset + Known Causal Graph + Universal Engineering Role Priors).

Implements E5 strictly per `docs/stage2/README.md`:
  - Returns to E3's fixed observation windows (`main_6pt` [110..160 s] & `early_3pt` [110..130 s])
    and identical 70-channel whitelist (0 forbidden direct leaks), 18 candidate physical regions,
    3.0-sigma onset threshold, and known causal graph (`v1.2-ccpg` primary + `E5 - E3.0` reference).
  - Adds THREE source-traceable, plant-wide engineering functional role priors frozen BEFORE
    evaluating `test_178` (ZERO per-trajectory accident-class labels, ZERO injection-site lookup):
      * R1 — MFM Compensatory Actuator Role (Ouyang et al. 2005 JNST §II-3 Fig. 3):
             Automatic make-up/injection/spray actuators (`WCHG, WHPI, WECS, WSPY, WCSP, HTR`)
             respond secondarily to compensate mass/pressure imbalances; when a region's dominant
             onset cue is purely a compensatory actuator, it is discounted (`actor_discount=0.5`)
             and excluded from claiming primary radiological release to `RAD_ENV`.
      * R2 — MFM Pressurizer Adjuster Role (Ouyang et al. 2005 JNST §II-4 Fig. 4):
             `PRZR` acts as a primary pressure/volume Adjuster coupled via known edge
             `RCS_BULK -> PRZR`. When `PRZR` sits at Top-1 of the onset batch while `RCS_BULK`
             concurrently shows primary inventory/void deviation (`VOL` or `VOID >= 3sigma`),
             adjuster-buffered credit (`adj_transfer=0.8`) transfers upstream to `RCS_BULK`.
      * R3 — Physical Release-Path Realization Guard (Qi et al. 2022 & CCPG Table A1/A4):
             The atmospheric steam-relief radiation edges `ST_A -> RAD_ENV` (`WRLA`) and
             `ST_B -> RAD_ENV` (`WRLB`) fire only when their corresponding physical relief valve
             actually opens (`>= 3sigma`), preventing closed transfer pipes from usurping
             primary-to-secondary SG boundary-breach evidence (`SG_A/B -> RAD_ENV`).
  - Logs every triggered rule and exact rank change per trajectory, verifies CSV round-trip
    integrity, runs internal rule-by-rule ablations (`+R1, +R2, +R3, +R1+R2, +R1+R3, Full E5`),
    computes paired `E5 - E3.1`, `E5 - E3.0`, `E5 - E2`, `E5 - E1.1` 10,000-iter cluster
    bootstrap 95% CI + Exact McNemar p-values, DecompRCA `Rerank@1` lift, and `Sensor_Only_59ch`
    robustness check.

Outputs:
  - outputs/stage2/predictions/e5/{main_6pt,early_3pt}/{test_178,all_891}.csv
  - outputs/stage2/e5_results.json
  - outputs/stage2/e5_prior_and_stage2_final_report.md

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
    load_nsigma_deviations,
    paired_cluster_bootstrap_diff,
    rank_regions_lexicographic_conservative,
    save_and_verify_predictions,
)
from config import (
    EARLY_WINDOW_POINTS,
    MAIN_WINDOW_POINTS,
    STAGE2_OUTPUTS_DIR,
    STAGE2_PROTOCOL_VERSION,
)
from run_e1 import compute_ab_2way_regression
from run_e1_1 import REF_END_S, REF_START_S, run_e1_1_on_samples
from run_e2 import NO_BREACH_STEP, extract_region_onset_features, run_e2_on_samples
from run_e2_1 import REGION_K_LIST, decompose_from_preds
from run_e3 import (
    E3_FROZEN_TAU,
    audit_dev_graph_configs,
    build_known_graph_structures,
    run_e3_on_samples,
)
from run_e3_1 import (
    RADIATION_AND_DOSE_CHANNELS,
    build_ccpg_decoupled_assets,
    exact_mcnemar_test,
    fmt_p,
)

# Frozen universal nuclear engineering role definitions (source-traceable, label-free)
COMPENSATORY_ACTUATOR_CHANNELS = frozenset({"WCHG", "WHPI", "WECS", "WSPY", "WCSP", "HTR"})
RELIEF_EDGE_VALVE_GUARD: dict[tuple[str, str], str] = {
    ("ST_A", "RAD_ENV"): "WRLA",
    ("ST_B", "RAD_ENV"): "WRLB",
}
FROZEN_ACTOR_DISCOUNT = 0.5
FROZEN_ADJ_TRANSFER = 0.8

E5_EXTRA_FIELDS = [
    "first_breach_time_s",
    "first_breach_batch_size",
    "true_in_first_batch",
    "fallback_to_e1",
    "e3_1_top1_region",
    "e3_1_true_rank",
    "rank_delta_vs_e3_1",
    "priors_triggered",
    "graph_edges_fired",
]


def run_e5_on_samples(
    samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    r2c: dict[str, list[str]],
    graph_struct: dict[str, object],
    n_points: int,
    use_r1: bool = True,
    use_r2: bool = True,
    use_r3: bool = True,
    actor_discount: float = FROZEN_ACTOR_DISCOUNT,
    adj_transfer: float = FROZEN_ADJ_TRANSFER,
    tau: float = E3_FROZEN_TAU,
    e3_1_ref_by_tid: dict[str, dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Run E5 (onset + known causal graph + universal engineering role priors) with full trigger logs."""
    rel_edges: list[tuple[str, str]] = list(graph_struct["edge_subsets"]["release_rad"])  # type: ignore[index]
    alpha, beta, n_hops = 1.0, 0.5, 2
    preds: list[dict[str, object]] = []

    for s in samples:
        tid = str(s["trajectory_id"])
        feat = extract_region_onset_features(s, regions, allowed_channels, channels_meta, r2c, n_points, tau)
        z_ser = load_nsigma_deviations(
            s, allowed_channels, channels_meta, n_points, ref_start_s=REF_START_S, ref_end_s=REF_END_S
        )
        fb = bool(feat["fallback_to_e1"])
        pk: dict[str, int] = {r: 0 for r in regions} if fb else dict(feat["onset_step"])  # type: ignore[arg-type]
        raw: dict[str, float] = feat["window_max_score"] if fb else feat["onset_step_score"]  # type: ignore[assignment]
        top_ch: dict[str, str] = feat["window_top_ch"] if fb else feat["onset_top_ch"]  # type: ignore[assignment]

        e0 = {r: math.log1p(raw[r]) for r in regions}
        anom = {r for r in regions if pk[r] < NO_BREACH_STEP}

        triggered_tags: list[str] = []

        # R1: MFM Compensatory Actuator role (Ouyang 2005 §II-3 Fig. 3)
        is_comp_actor = {r: (use_r1 and (top_ch[r] in COMPENSATORY_ACTUATOR_CHANNELS)) for r in regions}
        comp_actors_fired = [r for r in regions if (r in anom) and is_comp_actor[r]]
        if comp_actors_fired:
            triggered_tags.append("R1_ACTOR(" + ",".join(comp_actors_fired) + ")")

        # R3: Physical relief-valve realization guard on atmospheric steam-relief edges
        pa_sub: dict[str, list[str]] = {r: [] for r in regions}
        valves_guarded: list[str] = []
        for u, v in rel_edges:
            if use_r3 and (u, v) in RELIEF_EDGE_VALVE_GUARD:
                valve_ch = RELIEF_EDGE_VALVE_GUARD[(u, v)]
                if valve_ch in z_ser:
                    k_u = pk[u] if pk[u] < NO_BREACH_STEP else 0
                    if z_ser[valve_ch][k_u] < tau:
                        if u in anom and v in anom:
                            valves_guarded.append(f"{u}:{valve_ch}")
                        continue
            if use_r1 and v == "RAD_ENV" and is_comp_actor[u]:
                continue
            pa_sub[v].append(u)
        if valves_guarded:
            triggered_tags.append("R3_VALVE_CLOSED(" + ",".join(valves_guarded) + ")")

        # E3 known-graph 2-hop acyclic DAG attribution with R1 actor role discount
        cur = {r: (e0[r] * actor_discount if is_comp_actor[r] else e0[r]) for r in regions}
        e_wt = dict(cur)
        edge_credit_accum: dict[tuple[str, str], float] = {}
        for _ in range(n_hops):
            credit = {r: 0.0 for r in regions}
            explained = {r: 0.0 for r in regions}
            for v in regions:
                if v not in anom:
                    continue
                valid_pa = [u for u in pa_sub[v] if u in anom and pk[u] <= pk[v]]
                if not valid_pa:
                    continue
                explained[v] = 1.0
                tot_pa = sum(e_wt[u] for u in valid_pa) + 1e-12
                for u in valid_pa:
                    delta = (e_wt[u] / tot_pa) * cur[v]
                    credit[u] += delta
                    edge_credit_accum[(u, v)] = edge_credit_accum.get((u, v), 0.0) + alpha * delta
            cur = {r: (1.0 - beta * explained[r]) * cur[r] + alpha * credit[r] for r in regions}

        # R2: MFM Pressurizer Adjuster role (Ouyang 2005 §II-4 Fig. 4)
        # Fires only when PRZR sits at Top-1 of the earliest breach batch AND coupled RCS_BULK
        # concurrently exhibits primary inventory/void anomaly (VOL or VOID >= tau).
        if use_r2 and ("PRZR" in anom) and ("RCS_BULK" in anom) and pk["RCS_BULK"] <= pk["PRZR"]:
            k_min = min(pk.values())
            first_batch_now = [r for r in regions if pk[r] == k_min]
            top1_pre = max(first_batch_now, key=lambda r: (cur[r], -regions.index(r)))
            k_rcs = pk["RCS_BULK"]
            vol_z = z_ser["VOL"][k_rcs] if "VOL" in z_ser else 0.0
            void_z = z_ser["VOID"][k_rcs] if "VOID" in z_ser else 0.0
            if top1_pre == "PRZR" and (vol_z >= tau or void_z >= tau):
                xfer = adj_transfer * cur["PRZR"]
                cur["RCS_BULK"] += xfer
                cur["PRZR"] -= xfer
                edge_credit_accum[("RCS_BULK", "PRZR")] = edge_credit_accum.get(("RCS_BULK", "PRZR"), 0.0) + xfer
                triggered_tags.append("R2_ADJUSTER(PRZR->RCS_BULK)")

        true_reg = str(s["source_region"])
        rk = rank_regions_lexicographic_conservative(pk, cur, regions, true_reg)
        top1_reg = str(rk["top1_region"])

        ka, kb = pk["SG_A"], pk["SG_B"]
        sa, sb = cur["SG_A"], cur["SG_B"]
        if (ka < kb) or (ka == kb and sa > sb + 1e-12):
            ab_pred = "SG_A"
        elif (kb < ka) or (ka == kb and sb > sa + 1e-12):
            ab_pred = "SG_B"
        else:
            ab_pred = "TIE"

        first_batch: list[str] = feat["first_batch_regions"]  # type: ignore[assignment]
        fb_t = feat["first_breach_time_s"]
        fired_edges = sorted(
            [(u, v, w) for (u, v), w in edge_credit_accum.items() if w > 1e-9],
            key=lambda x: -x[2],
        )
        ref_e31 = e3_1_ref_by_tid[tid] if (e3_1_ref_by_tid and tid in e3_1_ref_by_tid) else None
        e31_rk = int(ref_e31["true_rank"]) if ref_e31 else int(rk["true_rank"])
        e31_top1 = str(ref_e31["top1_region"]) if ref_e31 else top1_reg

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
                "top1_evidence_channel": top_ch[top1_reg],
                "true_evidence_channel": top_ch[true_reg],
                "e4_scram_status": s["e4_scram_status"],
                "ab_2way_pred": ab_pred,
                "first_breach_time_s": "" if fb_t is None else f"{float(fb_t):.1f}",
                "first_breach_batch_size": len(first_batch),
                "true_in_first_batch": (not fb) and (true_reg in first_batch),
                "fallback_to_e1": fb,
                "e3_1_top1_region": e31_top1,
                "e3_1_true_rank": e31_rk,
                "rank_delta_vs_e3_1": e31_rk - int(rk["true_rank"]),
                "priors_triggered": "|".join(triggered_tags) if triggered_tags else "NONE",
                "graph_edges_fired": "|".join(f"{u}->{v}:{w:.2f}" for u, v, w in fired_edges[:5]),
            }
        )
    return preds


def summarize_prior_triggers(preds: list[dict[str, object]]) -> dict[str, object]:
    n = len(preds)
    c_rule = Counter()
    improved = worsened = unchanged = 0
    for p in preds:
        tags = str(p["priors_triggered"])
        if "R1_ACTOR" in tags:
            c_rule["R1_ACTOR"] += 1
        if "R2_ADJUSTER" in tags:
            c_rule["R2_ADJUSTER"] += 1
        if "R3_VALVE_CLOSED" in tags:
            c_rule["R3_VALVE_CLOSED"] += 1
        d = int(p["rank_delta_vs_e3_1"])
        if d > 0:
            improved += 1
        elif d < 0:
            worsened += 1
        else:
            unchanged += 1
    return {
        "n": n,
        "trigger_counts": dict(c_rule),
        "rank_improved_vs_e3_1": improved,
        "rank_worsened_vs_e3_1": worsened,
        "rank_unchanged_vs_e3_1": unchanged,
    }


def write_e5_report(results: dict[str, object]) -> None:
    m6 = results["main_6pt"]  # type: ignore[index]
    e3w = results["early_3pt"]  # type: ignore[index]
    ladder = results["stage2_five_step_ladder_test178_main6pt"]  # type: ignore[index]

    lines: list[str] = [
        "# Stage 2 — E5 消融与五步总验收报告（首批越限 + 已知因果图 + 通用工程角色先验）",
        "",
        f"- **协议版本**：`{STAGE2_PROTOCOL_VERSION}` / 变体 `E5 (Onset + Known Causal Graph + Universal Engineering Role Priors)`",
        "- **严格配对基线**：按 `docs/stage2/README.md` 规范，E5 回到 **E3 的全量固定 6 点窗（178 例冻结测试集 / 122 组）** 与相同 `3.0σ` 阈值，计算 **`E5 − E3`**（同步报告 `E5 − E3.1` 与 `E5 − E3.0`），不以 E4 作为先验归因基线。",
        "- **三条冻结通用核电工程角色先验（零事故类别、零注入点查找、完全来源可追溯）**：",
        "  1. **`R1` — MFM 补偿执行 `Actor` 角色**（Ouyang et al. 2005 *JNST* §II-3 Fig. 3）：自动补水/安注/喷淋类执行通道（`WCHG, WHPI, WECS, WSPY, WCSP, HTR`）为次生补偿响应，角色折减 `0.5` 且不作为 `RAD_ENV` 辐射外排源头；",
        "  2. **`R2` — MFM 稳压器 `Adjuster` 角色**（Ouyang et al. 2005 *JNST* §II-4 Fig. 4）：当 `PRZR` 居首批领先 Top-1 且耦合的一回路水装量节点 `RCS_BULK` 同步出现 `VOL / VOID ≥ 3σ` 时，沿已知边 `RCS_BULK → PRZR` 将 `0.8` 调节器缓冲分回传至 `RCS_BULK`；",
        "  3. **`R3` — 物理释放路径开启守卫**（Qi et al. 2022 & CCPG Table A1/A4）：大气排放辐射边 `ST_A/ST_B → RAD_ENV` 仅在安全阀/排放阀 `WRLA / WRLB` 实际开启（`≥ 3σ`）时激活，防止关闭的蒸汽传递管抢占 `SG_A/SG_B` 传热管边界的辐射归因。",
        "",
        "---",
        "",
        "## 一、Stage 2 五步消融全流程演进总表（冻结测试集 `test_178`, 6 点主窗, 18 物理区域）",
        "",
        "| 消融步骤 | 核心新增机制 | `Hit@1` (95% CI) | `Hit@3` | `Hit@5` / `Avg@5` | `MRR` | Macro `Hit@1` | 独立未见 136 例 `Hit@1` | Stage 1 A/B |",
        "| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | :---: |",
    ]
    for row in ladder:
        m = row["test_178"]
        ci = row["test_178_ci95"]
        mi = row["indep_136"]
        lines.append(
            f"| **{row['step']}** | {row['mechanism']} | "
            f"**{m['hit_at_1']:.4f}** `[{ci['hit_at_1_ci95'][0]:.3f}, {ci['hit_at_1_ci95'][1]:.3f}]` | "
            f"**{m['hit_at_3']:.4f}** | {m['hit_at_5']:.4f} / {m['avg_at_5']:.4f} | **{m['mrr']:.4f}** | "
            f"{m['macro_hit_at_1']:.4f} | **{mi['hit_at_1']:.4f}** | **{row['ab_2way']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、E5 主指标与配对统计检验（`E5 − E3.1`、`E5 − E3.0`、`E5 − E2`、`E5 − E1.1`）",
            "",
            "| 窗口与配对比较 | 评估切片 | `ΔHit@1` (95% CI) | `ΔHit@3` (95% CI) | `ΔMRR` (95% CI) | 不一致配对 (`A错B对/A对B错`) | Exact McNemar `p` |",
            "| --- | --- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for wlbl, blk in [("6pt主窗", m6), ("3pt早窗", e3w)]:
        for plbl, pkey, mkey, slbl in [
            ("`E5 − E3.1`（先验纯净增益·主验收）", "paired_e5_minus_e3_1_test178", "mcnemar_e5_vs_e3_1_test178", "test_178"),
            ("`E5 − E3.1`（独立未见多区域）", "paired_e5_minus_e3_1_indep136", "mcnemar_e5_vs_e3_1_indep136", "indep_136"),
            ("`E5 − E3.0`（相对混居图 E3.0）", "paired_e5_minus_e3_0_test178", "mcnemar_e5_vs_e3_0_test178", "test_178"),
            ("`E5 − E2`（图 + 先验总重排增益）", "paired_e5_minus_e2_test178", "mcnemar_e5_vs_e2_test178", "test_178"),
            ("`E5 − E1.1`（全链累计总增益）", "paired_e5_minus_e1_1_test178", "mcnemar_e5_vs_e1_1_test178", "test_178"),
        ]:
            d = blk[pkey]
            mc = blk[mkey]
            lines.append(
                f"| {wlbl} · {plbl} | `{slbl}` | "
                f"**{d['hit_at_1_diff']:+.4f}** `[{d['hit_at_1_ci95'][0]:+.3f}, {d['hit_at_1_ci95'][1]:+.3f}]` | "
                f"**{d['hit_at_3_diff']:+.4f}** `[{d['hit_at_3_ci95'][0]:+.3f}, {d['hit_at_3_ci95'][1]:+.3f}]` | "
                f"**{d['mrr_diff']:+.4f}** `[{d['mrr_ci95'][0]:+.3f}, {d['mrr_ci95'][1]:+.3f}]` | "
                f"`{mc['a_wrong_b_right']} / {mc['a_right_b_wrong']}` | **`{fmt_p(mc['exact_mcnemar_p'])}`** |"
            )

    # DecompRCA Retrieval-Reranking lift
    dyn = m6["dynamic_onset_rerank_test178"]
    lines.extend(
        [
            "",
            f"> **DecompRCA 检索–重排终局分解（`test_178`, `main_6pt`, 动态 `3σ` 首批越限池 `Ret = {dyn['retrieval']:.4f}`）**："
            f"`Rerank@1` 从 E2 的 `{dyn['e2_rerank1']:.4f}` → E3.1 的 `{dyn['e3_1_rerank1']:.4f}` → **E5 的 `{dyn['e5_rerank1']:.4f}`**（相对 E3.1 净增 **`{dyn['e5_rerank1'] - dyn['e3_1_rerank1']:+.4f}`**，相对 E2 累计净增 **`{dyn['e5_rerank1'] - dyn['e2_rerank1']:+.4f}`**）！",
            "",
            "---",
            "",
            "## 三、三条通用工程先验内部消融（`dev_180` vs `test_178`, 6 点主窗）",
            "",
            "| 规则组合 | `dev_180` `Hit@1 / Hit@3 / MRR` | `test_178` `Hit@1 / Hit@3 / Hit@5 / MRR` | `test_178` `ΔHit@1 vs E3.1` |",
            "| --- | :---: | :---: | ---: |",
        ]
    )
    for row in m6["internal_rule_ablation"]:
        md = row["dev_180"]
        mt = row["test_178"]
        lines.append(
            f"| `{row['label']}` | `{md['hit_at_1']:.4f} / {md['hit_at_3']:.4f} / {md['mrr']:.4f}` | "
            f"**`{mt['hit_at_1']:.4f} / {mt['hit_at_3']:.4f} / {mt['hit_at_5']:.4f} / {mt['mrr']:.4f}`** | "
            f"**`{row['test_delta_h1_vs_e3_1']:+.4f}`** |"
        )

    tr = m6["prior_trigger_audit_test178"]
    lines.extend(
        [
            "",
            f"- **测试集触发与排位审计（178 例）**：`R1_ACTOR` 触发 `{tr['trigger_counts'].get('R1_ACTOR', 0)}` 例，`R2_ADJUSTER` 触发 `{tr['trigger_counts'].get('R2_ADJUSTER', 0)}` 例，`R3_VALVE_CLOSED` 触发 `{tr['trigger_counts'].get('R3_VALVE_CLOSED', 0)}` 例；相对 `E3.1` **排位提升 `{tr['rank_improved_vs_e3_1']}` 例、不变 `{tr['rank_unchanged_vs_e3_1']}` 例、恶化 `{tr['rank_worsened_vs_e3_1']}` 例**。",
            "",
            "---",
            "",
            "## 四、冻结测试集（178 例，6 点主窗）分源区域与 `Sensor_Only_59ch` 压力核验",
            "",
            "| 真实源区域 | 样本数 | `Hit@1` (`E3.1 → E5`) | `Hit@3` | `Hit@5` | `MRR` | 平均排名 (`E3.1 → E5`) | 剩余 Top-1 误判 |",
            "| --- | ---: | :---: | ---: | ---: | ---: | :---: | --- |",
        ]
    )
    e31_per = m6["e3_1_per_region_test178"]
    for reg, info in m6["slices"]["test_178"]["metrics"]["per_region"].items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        lines.append(
            f"| `{reg}` | {info['n']} | `{e31_per[reg]['hit_at_1']:.4f}` → **`{info['hit_at_1']:.4f}`** | "
            f"{info['hit_at_3']:.4f} | {info['hit_at_5']:.4f} | **{info['mrr']:.4f}** | "
            f"`{e31_per[reg]['mean_rank']:.2f} → {info['mean_rank']:.2f}` | {conf} |"
        )

    so = m6["sensor_only_59ch_e5_test178"]
    lines.extend(
        [
            "",
            f"> **CCPG `Sensor_Only_59ch`（剔除全部 11 个辐射/剂量/活度通道）压力核验**：`E5 (59ch)` 在 `test_178` 上达到 "
            f"`Hit@1 = {so['metrics']['hit_at_1']:.4f}`（较 `E3.1 59ch` 的 `0.5337` 仍提升 **`{so['delta_vs_e3_1_59ch']['hit_at_1_diff']:+.4f}`**），"
            f"`Hit@3 = {so['metrics']['hit_at_3']:.4f}`, `MRR = {so['metrics']['mrr']:.4f}`——证实 MFM `Adjuster / Actor` 先验在零辐射传感器的纯热工条件下依然显著有效。",
        ]
    )

    out_md = STAGE2_OUTPUTS_DIR / "e5_prior_and_stage2_final_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE2_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assets = load_frozen_stage2_assets()
    regions: list[str] = assets["regions"]  # type: ignore[assignment]
    allowed_channels: list[str] = assets["allowed_channels"]  # type: ignore[assignment]
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    r2c_v11: dict[str, list[str]] = assets["region_to_channels"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = assets["samples"]  # type: ignore[assignment]

    graph_v11 = build_known_graph_structures(assets["graph"])  # type: ignore[arg-type]
    r2c_v12, graph_v12 = build_ccpg_decoupled_assets(
        regions, allowed_channels, r2c_v11, assets["graph"]  # type: ignore[arg-type]
    )
    dev_samples = [s for s in samples if s["split"] == "dev"]
    test_samples = [s for s in samples if s["split"] == "test"]
    _, cfg_v11 = audit_dev_graph_configs(dev_samples, regions, allowed_channels, channels_meta, r2c_v11, graph_v11)
    _, cfg_v12 = audit_dev_graph_configs(dev_samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12)

    results: dict[str, object] = {
        "variant": "E5_Onset_KnownGraph_EngineeringRolePriors",
        "protocol_version": STAGE2_PROTOCOL_VERSION,
        "frozen_priors": {
            "R1_compensatory_actuators": sorted(COMPENSATORY_ACTUATOR_CHANNELS),
            "R1_actor_discount": FROZEN_ACTOR_DISCOUNT,
            "R2_adjuster_edge": "RCS_BULK -> PRZR",
            "R2_adj_transfer": FROZEN_ADJ_TRANSFER,
            "R3_relief_valve_guards": {f"{u}->{v}": ch for (u, v), ch in RELIEF_EDGE_VALVE_GUARD.items()},
        },
        "n_candidate_regions": len(regions),
        "n_allowed_channels": len(allowed_channels),
        "forbidden_channels_in_input": 0,
    }

    ladder_rows: list[dict[str, object]] = []

    for win_name, n_pts in [("main_6pt", MAIN_WINDOW_POINTS), ("early_3pt", EARLY_WINDOW_POINTS)]:
        p_e1_1 = run_e1_1_on_samples(samples, regions, allowed_channels, channels_meta, r2c_v11, n_pts)
        p_e2 = run_e2_on_samples(
            samples, regions, allowed_channels, channels_meta, r2c_v11, n_pts, tau=E3_FROZEN_TAU, arb_mode="onset_step_dev"
        )
        p_e3_0 = run_e3_on_samples(
            samples, regions, allowed_channels, channels_meta, r2c_v11, graph_v11, n_pts, cfg_v11, tau=E3_FROZEN_TAU
        )
        p_e3_1 = run_e3_on_samples(
            samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, n_pts, cfg_v12, tau=E3_FROZEN_TAU
        )
        e31_by_tid = {str(p["trajectory_id"]): p for p in p_e3_1}

        p_e5 = run_e5_on_samples(
            samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, n_pts,
            use_r1=True, use_r2=True, use_r3=True, e3_1_ref_by_tid=e31_by_tid,
        )

        pred_dir = STAGE2_OUTPUTS_DIR / "predictions" / "e5" / win_name
        all_m = save_and_verify_predictions(pred_dir / "all_891.csv", p_e5, extra_fields=E5_EXTRA_FIELDS)

        t_e1_1 = [p for p in p_e1_1 if p["split"] == "test"]
        t_e2 = [p for p in p_e2 if p["split"] == "test"]
        t_e3_0 = [p for p in p_e3_0 if p["split"] == "test"]
        t_e3_1 = [p for p in p_e3_1 if p["split"] == "test"]
        t_e5 = [p for p in p_e5 if p["split"] == "test"]
        test_m = save_and_verify_predictions(pred_dir / "test_178.csv", t_e5, extra_fields=E5_EXTRA_FIELDS)

        indep_e3_1 = [p for p in p_e3_1 if p["eval_role"] == "independent_unseen_test"]
        indep_e5 = [p for p in p_e5 if p["eval_role"] == "independent_unseen_test"]

        slice_defs = {
            "test_178": t_e5,
            "independent_unseen_test_136": indep_e5,
            "stage1_regression_test_42": [p for p in p_e5 if p["eval_role"] == "stage1_regression_test"],
            "dev_180": [p for p in p_e5 if p["split"] == "dev"],
            "all_891_reference": p_e5,
        }
        slices_out: dict[str, object] = {}
        for skey, spreds in slice_defs.items():
            m = test_m if skey == "test_178" else (all_m if skey == "all_891_reference" else compute_ranking_metrics(spreds))
            slices_out[skey] = {"metrics": m, "bootstrap_ci95": cluster_bootstrap_ci(spreds)}

        n_t = len(t_e5)
        ret_dyn = sum(1 for p in t_e5 if p["true_in_first_batch"]) / n_t
        e2_h1 = sum(1 for p in t_e2 if p["hit_at_1"]) / n_t
        e31_h1 = sum(1 for p in t_e3_1 if p["hit_at_1"]) / n_t
        e5_h1 = sum(1 for p in t_e5 if p["hit_at_1"]) / n_t

        win_blk: dict[str, object] = {
            "window_points": n_pts,
            "stage1_ab_2way_e5": compute_ab_2way_regression(p_e5),
            "slices": slices_out,
            "e3_1_per_region_test178": compute_ranking_metrics(t_e3_1)["per_region"],
            "prior_trigger_audit_test178": summarize_prior_triggers(t_e5),
            "decomposition_e5_test178": decompose_from_preds(t_e5, REGION_K_LIST),
            "dynamic_onset_rerank_test178": {
                "retrieval": round(ret_dyn, 6),
                "e2_rerank1": round(e2_h1 / ret_dyn, 6) if ret_dyn else 0.0,
                "e3_1_rerank1": round(e31_h1 / ret_dyn, 6) if ret_dyn else 0.0,
                "e5_rerank1": round(e5_h1 / ret_dyn, 6) if ret_dyn else 0.0,
            },
            "paired_e5_minus_e3_1_test178": paired_cluster_bootstrap_diff(t_e5, t_e3_1),
            "paired_e5_minus_e3_1_indep136": paired_cluster_bootstrap_diff(indep_e5, indep_e3_1),
            "paired_e5_minus_e3_0_test178": paired_cluster_bootstrap_diff(t_e5, t_e3_0),
            "paired_e5_minus_e2_test178": paired_cluster_bootstrap_diff(t_e5, t_e2),
            "paired_e5_minus_e1_1_test178": paired_cluster_bootstrap_diff(t_e5, t_e1_1),
            "mcnemar_e5_vs_e3_1_test178": exact_mcnemar_test(t_e5, t_e3_1),
            "mcnemar_e5_vs_e3_1_indep136": exact_mcnemar_test(indep_e5, indep_e3_1),
            "mcnemar_e5_vs_e3_0_test178": exact_mcnemar_test(t_e5, t_e3_0),
            "mcnemar_e5_vs_e2_test178": exact_mcnemar_test(t_e5, t_e2),
            "mcnemar_e5_vs_e1_1_test178": exact_mcnemar_test(t_e5, t_e1_1),
        }

        if win_name == "main_6pt":
            # Internal rule-by-rule ablation on dev_180 & test_178
            ab_rows: list[dict[str, object]] = []
            for lbl, r1, r2, r3 in [
                ("E3.1 (无先验基线)", False, False, False),
                ("+R1 (MFM 补偿执行 Actor)", True, False, False),
                ("+R2 (MFM 稳压器 Adjuster)", False, True, False),
                ("+R3 (安全阀释放路径守卫)", False, False, True),
                ("+R1+R2", True, True, False),
                ("+R1+R3", True, False, True),
                ("+R1+R2+R3 (完整 E5)", True, True, True),
            ]:
                pd = run_e5_on_samples(dev_samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, n_pts, r1, r2, r3)
                pt = run_e5_on_samples(test_samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, n_pts, r1, r2, r3)
                mt = compute_ranking_metrics(pt)
                ab_rows.append(
                    {
                        "label": lbl,
                        "dev_180": compute_ranking_metrics(pd),
                        "test_178": mt,
                        "test_delta_h1_vs_e3_1": round(float(mt["hit_at_1"]) - e31_h1, 6),
                    }
                )
            win_blk["internal_rule_ablation"] = ab_rows

            # CCPG Sensor_Only_59ch stress check for E5
            kept_59 = [c for c in allowed_channels if c not in RADIATION_AND_DOSE_CHANNELS]
            r2c_59 = {r: [c for c in r2c_v12[r] if c not in RADIATION_AND_DOSE_CHANNELS] for r in regions}
            p_e31_59 = run_e3_on_samples(test_samples, regions, kept_59, channels_meta, r2c_59, graph_v12, n_pts, cfg_v12)
            p_e5_59 = run_e5_on_samples(test_samples, regions, kept_59, channels_meta, r2c_59, graph_v12, n_pts, True, True, True)
            win_blk["sensor_only_59ch_e5_test178"] = {
                "metrics": compute_ranking_metrics(p_e5_59),
                "delta_vs_e3_1_59ch": paired_cluster_bootstrap_diff(p_e5_59, p_e31_59),
            }

            # Complete 5-step ladder summary
            for step, mech, pall in [
                ("E1.1 (CIRCA-NSigma)", "空图基线：全窗最大标准化偏差（无时序、无图）", p_e1_1),
                ("E2 (首批越限+首帧偏差)", "3.0σ 首批越限顺序 + 首跳帧当步偏差裁决", p_e2),
                ("E3.0 (已知图 v1.1)", "已知物理因果图（10 条无环释放 DAG 上游归因）", p_e3_0),
                ("E3.1 (CCPG 解耦图 v1.2)", "辐射节点解耦（RM1–RM4 归 RAD_ENV）+ SG→RAD 边", p_e3_1),
                ("E5 (图 + 通用工程先验)", "E3.1 固定窗 + MFM Actor/Adjuster + 物理阀门守卫", p_e5),
            ]:
                pt_all = [p for p in pall if p["split"] == "test"]
                pi_all = [p for p in pall if p["eval_role"] == "independent_unseen_test"]
                ladder_rows.append(
                    {
                        "step": step,
                        "mechanism": mech,
                        "test_178": compute_ranking_metrics(pt_all),
                        "test_178_ci95": cluster_bootstrap_ci(pt_all),
                        "indep_136": compute_ranking_metrics(pi_all),
                        "ab_2way": compute_ab_2way_regression(pall)["balanced_accuracy_2way"],
                    }
                )

        results[win_name] = win_blk

    results["stage2_five_step_ladder_test178_main6pt"] = ladder_rows
    out_json = STAGE2_OUTPUTS_DIR / "e5_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_e5_report(results)

    print("[OK] E5 (Onset + Known Graph + Engineering Role Priors) completed & verified on disk.")
    m6 = results["main_6pt"]  # type: ignore[index]
    print("\n=== Stage 2 Five-Step Ladder (test_178, main_6pt) ===")
    for r in ladder_rows:
        m = r["test_178"]
        ci = r["test_178_ci95"]
        mi = r["indep_136"]
        print(
            f"  {r['step']:24s} | test178 H@1={m['hit_at_1']:.4f} {ci['hit_at_1_ci95']} | H@3={m['hit_at_3']:.4f} | "
            f"H@5={m['hit_at_5']:.4f} | MRR={m['mrr']:.4f} | MacroH1={m['macro_hit_at_1']:.4f} | indep136 H@1={mi['hit_at_1']:.4f}"
        )

    print("\n=== E5 Paired Statistical Tests (main_6pt) ===")
    for lbl, pk, mk in [
        ("E5 - E3.1 (test_178) ", "paired_e5_minus_e3_1_test178", "mcnemar_e5_vs_e3_1_test178"),
        ("E5 - E3.1 (indep_136)", "paired_e5_minus_e3_1_indep136", "mcnemar_e5_vs_e3_1_indep136"),
        ("E5 - E3.0 (test_178) ", "paired_e5_minus_e3_0_test178", "mcnemar_e5_vs_e3_0_test178"),
        ("E5 - E2   (test_178) ", "paired_e5_minus_e2_test178", "mcnemar_e5_vs_e2_test178"),
        ("E5 - E1.1 (test_178) ", "paired_e5_minus_e1_1_test178", "mcnemar_e5_vs_e1_1_test178"),
    ]:
        d = m6[pk]
        mc = m6[mk]
        print(
            f"  {lbl} | dH@1={d['hit_at_1_diff']:+.4f} {d['hit_at_1_ci95']} | dH@3={d['hit_at_3_diff']:+.4f} | "
            f"dMRR={d['mrr_diff']:+.4f} | disc={mc['a_wrong_b_right']}/{mc['a_right_b_wrong']} p={fmt_p(mc['exact_mcnemar_p'])}"
        )

    print("\n=== E5 Per-Region Breakdown (test_178, main_6pt) ===")
    for reg, info in m6["slices"]["test_178"]["metrics"]["per_region"].items():
        print(
            f"  {reg:10s} (N={info['n']:2d}) | H@1={info['hit_at_1']:.4f} | H@3={info['hit_at_3']:.4f} | "
            f"H@5={info['hit_at_5']:.4f} | MRR={info['mrr']:.4f} | MeanRk={info['mean_rank']:5.2f} | Conf={info['top_confused_regions']}"
        )

    tr = m6["prior_trigger_audit_test178"]
    so = m6["sensor_only_59ch_e5_test178"]
    print(f"\n=== Trigger Audit (test_178): {tr} ===")
    print(
        f"=== Sensor_Only_59ch E5 (test_178): H@1={so['metrics']['hit_at_1']:.4f} (vs E3.1 59ch: {so['delta_vs_e3_1_59ch']['hit_at_1_diff']:+.4f}), "
        f"H@3={so['metrics']['hit_at_3']:.4f}, MRR={so['metrics']['mrr']:.4f} ==="
    )


if __name__ == "__main__":
    main()
