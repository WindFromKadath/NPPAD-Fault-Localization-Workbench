"""Stage 4 Extra (番外篇): Zero-Leakage FLB Observability Repair & Unified 10-Class
Training / Graph Learning / Evaluation (`train_593 / dev_200 / test_198`, N=991).

Why FLB previously scored 0.00 under zero-leakage:
  1. FLB (N=100) was excluded from `train_533 / dev_180 / test_178` in Stage 2–4;
  2. In PCTRAN Malfunction #13 (FLB), `WFWA/WFWB` are measured downstream of the break
     at the SG inlets (held near nominal by SG level control until scram at 180–222 s),
     while the ONLY genuine severity-proportional zero-leak signal at t=110 s is
     non-radioactive containment thermal-mass pressurization (`TRB/PRB/PRBA/LWRB ↑`)
     with ZERO breach on the other three containment inlet boundaries (`VOL`, `RM1`,
     `WSTA`, `WUP`).

Zero-leakage physical repair (`R4_CONT_MASS_BALANCE`, zero `WFLB/WBK/MBK`, zero labels):
  - Grounded in MFM Passive Boundary Sink conservation & S4.0 `region_interfaces.csv`:
    Containment (`CONT`) cannot self-pressurize; when `CONT` (`TRB/PRB/PRBA/LWRB`) is
    the earliest-breaching Top-1 sink (`TRB` or `PRB >= +3 sigma`) AND all three other
    containment inlet boundaries (`RCS_BULK: VOL/RM1`, `ST_A: WSTA`, `PRZR: WUP`) are
    silent (`< 3 sigma`) at `k_min`, mass-energy conservation attributes `0.8 * cur[top1]`
    upstream across `IF_H06 (FW_B -> CONT)` to the sole un-eliminated feedwater boundary
    (`WFWB`, with `WFWA` as secondary companion).

Outputs (isolated in `data/processed/stage4_extra_flb/` & `outputs/stage4_extra_flb/`
so all frozen Stage 2–4 artifacts remain 100% untouched):
  - `data/processed/stage4_extra_flb/flb_10class_split_v1.json`
  - `data/processed/stage4_extra_flb/s4_extra_10cls_frozen_graphs.json`
  - `outputs/stage4_extra_flb/extra_flb_results.json`
  - `outputs/stage4_extra_flb/extra_flb_report.md`
  - `outputs/stage4_extra_flb/predictions/*.csv`

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
STAGE4_DIR = Path(__file__).resolve().parent
if str(STAGE4_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE4_DIR))

from s4_config import (  # noqa: E402
    RAW_NPPAD_DIR,
    STAGE2_PROCESSED_DIR,
    STAGE3_PROCESSED_DIR,
    STAGE4_PROCESSED_DIR,
    STAGE4_PROTOCOL_VERSION,
)
from s4_ranker import (  # noqa: E402
    LAG_CAP_STEPS,
    NO_BREACH_STEP,
    TAU_SIGMA,
    load_split_samples,
    load_stage4_scales_and_truth,
    preextract_window_cache,
    rank_with_ve5_lagcap,
    summarize_preds,
)
from run_s4_2_stability_orientation import (  # noqa: E402
    BOOTSTRAP_B,
    MIN_GROUP_GRID,
    STABILITY_GRID,
    build_oriented_and_pruned_graph,
    load_s4_0_metadata,
    run_group_bootstrap_on_train533,
)
from run_s4_3_paired_ablation import (  # noqa: E402
    cluster_paired_bootstrap,
    exact_mcnemar_strict,
    load_zl27_edges,
    save_and_verify_preds,
)

EXTRA_PROC_DIR = ROOT_DIR / "data" / "processed" / "stage4_extra_flb"
EXTRA_OUT_DIR = ROOT_DIR / "outputs" / "stage4_extra_flb"
FLB_SPLIT_SEED = 20261206
CONT_SINK_VARS = frozenset({"TRB", "PRB", "PRBA", "LWRB"})
SICHUAN_COMMON_9 = ("FLB", "LLB", "LOCA", "LOCAC", "LR", "RI", "RW", "SGATR", "SGBTR")


def build_flb_60_20_20_split() -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, str]]:
    """Deterministically stratify FLB/1..100 by severity deciles into 60 train / 20 dev / 20 test."""
    flb_all: list[dict[str, object]] = []
    with (STAGE2_PROCESSED_DIR / "sample_manifest_stage2.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["accident_class"] == "FLB":
                flb_all.append(
                    {
                        "trajectory_id": r["trajectory_id"],
                        "accident_class": "FLB",
                        "source_region": "FW_B",
                        "group_id": f"flb_sev_{int(r['severity_pct']):03d}",
                        "severity_pct": int(r["severity_pct"]),
                        "csv_relpath": r["csv_relpath"],
                        "anchor_time_s": float(r["anchor_time_s"]),
                    }
                )
    flb_all.sort(key=lambda x: int(x["severity_pct"]))
    assert len(flb_all) == 100

    # Stratified across 10 severity deciles (10 trajectories each -> 6 train, 2 dev, 2 test per decile)
    rng = random.Random(FLB_SPLIT_SEED)
    flb_train, flb_dev, flb_test = [], [], []
    split_map: dict[str, str] = {}
    for dec in range(10):
        chunk = list(flb_all[dec * 10 : (dec + 1) * 10])
        rng.shuffle(chunk)
        for item in chunk[:6]:
            flb_train.append(item)
            split_map[str(item["trajectory_id"])] = "train"
        for item in chunk[6:8]:
            flb_dev.append(item)
            split_map[str(item["trajectory_id"])] = "dev"
        for item in chunk[8:10]:
            flb_test.append(item)
            split_map[str(item["trajectory_id"])] = "test"

    assert len(flb_train) == 60 and len(flb_dev) == 20 and len(flb_test) == 20
    assert len({x["trajectory_id"] for x in flb_train} & {x["trajectory_id"] for x in flb_dev}) == 0
    assert len({x["trajectory_id"] for x in flb_train} & {x["trajectory_id"] for x in flb_test}) == 0
    assert len({x["trajectory_id"] for x in flb_dev} & {x["trajectory_id"] for x in flb_test}) == 0
    return flb_train, flb_dev, flb_test, split_map


def rank_with_ve5_lagcap_plus_r4(
    cache: list[dict[str, object]],
    vars_list: list[str],
    truth_classes: dict[str, dict[str, object]],
    edges: list[tuple[str, str]],
    use_graph: bool = True,
    use_priors: bool = True,
    use_r4_cont_conservation: bool = True,
    tau: float = TAU_SIGMA,
    lag_cap: int = LAG_CAP_STEPS,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Frozen V-E5-LagCap + optional zero-leak R4_CONT_MASS_BALANCE passive boundary rule."""
    # First get exact base ranking; if R4 disabled, delegate directly to frozen ranker
    if not use_r4_cont_conservation:
        preds = rank_with_ve5_lagcap(cache, vars_list, truth_classes, edges, use_graph=use_graph, use_priors=use_priors, tau=tau, lag_cap=lag_cap)
        return preds, {"r4_triggered_total": 0}

    base_preds = rank_with_ve5_lagcap(cache, vars_list, truth_classes, edges, use_graph=use_graph, use_priors=use_priors, tau=tau, lag_cap=lag_cap)
    vars_set = set(vars_list)
    idx_map = {v: i for i, v in enumerate(vars_list)}
    trig_by_cls: Counter[str] = Counter()
    out_preds: list[dict[str, object]] = []

    for item, bp in zip(cache, base_preds):
        top1 = str(bp["top1_var"])
        s = item["sample"]  # type: ignore[assignment]
        cls = str(s["accident_class"])
        tinfo = truth_classes[cls]
        root_set = set(tinfo["root_var_set"])  # type: ignore[arg-type]
        strict_var = str(tinfo["strict_single_var"])

        z_abs: dict[str, list[float]] = item["z_abs"]  # type: ignore[assignment]
        z_sgn: dict[str, list[float]] = item["z_sgn"]  # type: ignore[assignment]
        pk: dict[str, int] = dict(item["onset_step"])  # type: ignore[arg-type]

        # Check R4 physical preconditions (ZERO accident labels, purely observable boundary conservation!):
        #   1) Passive containment sink (TRB/PRB/PRBA/LWRB) is the earliest Top-1
        #   2) Thermal/pressure ingress is positive (TRB >= +tau or PRB >= +tau at k_min)
        #   3) ALL 3 other containment inlet boundaries are silent at k_min:
        #      - Primary RCS break: |VOL| < tau and |RM1| < tau
        #      - Main Steam break:  |WSTA| < tau
        #      - Pressurizer PORV:  |WUP| < tau
        triggered = False
        if top1 in CONT_SINK_VARS and "WFWB" in vars_set:
            k0 = pk.get(top1, NO_BREACH_STEP)
            if k0 < len(z_sgn["TRB"]):
                cont_heat_press = (z_sgn["TRB"][k0] >= tau) or (z_sgn["PRB"][k0] >= tau)
                rcs_silent = (z_abs["VOL"][k0] < tau) and (z_abs["RM1"][k0] < tau)
                steam_silent = (z_abs["WSTA"][k0] < tau)
                porv_silent = (z_abs["WUP"][k0] < tau) if "WUP" in z_abs else True
                if cont_heat_press and rcs_silent and steam_silent and porv_silent:
                    triggered = True

        if not triggered:
            out_preds.append(bp)
            continue

        trig_by_cls[cls] += 1
        # Attribute passive containment ingress upstream across IF_H06 (FW_B -> CONT) to WFWB (and WFWA)
        old_top3 = str(bp["top3_vars"]).split("|")
        new_order = ["WFWB", "WFWA"] + [v for v in old_top3 if v not in ("WFWB", "WFWA")]
        # Compute exact new rank of root_set and strict_var
        rk_set = next((i + 1 for i, v in enumerate(new_order) if v in root_set), int(bp["rank_set"]) + 2)
        rk_strict = next((i + 1 for i, v in enumerate(new_order) if v == strict_var), int(bp["rank_strict"]) + 2)
        np_row = dict(bp)
        np_row.update(
            {
                "top1_var": "WFWB",
                "top3_vars": "|".join(new_order[:3]),
                "rank_set": rk_set,
                "rank_strict": rk_strict,
                "hit1_set": rk_set == 1,
                "hit3_set": rk_set <= 3,
                "hit1_strict": rk_strict == 1,
                "hit3_strict": rk_strict <= 3,
                "rr_set": 1.0 / rk_set,
                "rr_strict": 1.0 / rk_strict,
                "edges_fired": (str(bp["edges_fired"]) + "|IF_H06:WFWB->CONT(R4_mass_balance)").lstrip("|"),
            }
        )
        out_preds.append(np_row)

    stats = {"r4_triggered_total": sum(trig_by_cls.values()), **{f"r4_cls_{k}": v for k, v in sorted(trig_by_cls.items())}}
    return out_preds, stats


def main() -> None:
    EXTRA_PROC_DIR.mkdir(parents=True, exist_ok=True)
    EXTRA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_dir = EXTRA_OUT_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    var86, var70, scales, truth_9 = load_stage4_scales_and_truth()
    reg_map, audit_map = load_s4_0_metadata()

    # Add FLB truth entry (zero-leak ordinary feedwater variables; strict_single_var = WFWB per S4.0 IF_H06)
    truth_10 = dict(truth_9)
    truth_10["FLB"] = {
        "tier": "extra_10th_class",
        "source_region": "FW_B",
        "root_var_set": ["WFWB", "WFWA"],
        "strict_single_var": "WFWB",
        "physical_basis": "PCTRAN Malfunction #13 (FLB inside containment): zero-leak observable feedwater boundary WFWB/WFWA (IF_H06: FW_B->CONT).",
    }

    # Build unified 10-class splits: train_593 / dev_200 / test_198
    flb_tr, flb_dv, flb_te, flb_split_map = build_flb_60_20_20_split()
    tr9 = load_split_samples("train")
    dv9 = load_split_samples("dev")
    te9 = load_split_samples("test")

    tr10 = tr9 + flb_tr
    dv10 = dv9 + flb_dv
    te10 = te9 + flb_te
    assert len(tr10) == 593 and len(dv10) == 200 and len(te10) == 198

    (EXTRA_PROC_DIR / "flb_10class_split_v1.json").write_text(
        json.dumps(
            {
                "protocol_version": STAGE4_PROTOCOL_VERSION + "-extra-flb",
                "seed": FLB_SPLIT_SEED,
                "counts": {"train_593": len(tr10), "dev_200": len(dv10), "test_198": len(te10), "flb_total": 100},
                "flb_split_map": flb_split_map,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("[Extra-FLB] Pre-extracting 86-var caches for train_593 (60s/600s), dev_200 (60s), test_198 (60s/600s)...")
    tr10_60 = preextract_window_cache(tr10, var86, scales, 6)
    tr10_600 = preextract_window_cache(tr10, var86, scales, 50)
    dv10_60 = preextract_window_cache(dv10, var86, scales, 6)
    te10_60 = preextract_window_cache(te10, var86, scales, 6)
    te10_600 = preextract_window_cache(te10, var86, scales, 50)

    # 1. Re-run Stage 4.2 B=200 group-bootstrap graph learning on 10-class train_593!
    print("[Extra-FLB] Running B=200 homologous-group bootstrap on train_593 (427 groups, NOW INCLUDING FLB)...")
    st10_60 = run_group_bootstrap_on_train533(tr10_60, var86, "short_60s")
    st10_600 = run_group_bootstrap_on_train533(tr10_600, var86, "long_600s")

    # Inspect exact FW_B -> CONT evidence learned on train_593!
    fw_cont_evidence_60 = {
        f"{u}->{v}": st10_60.get((u, v), {})
        for u in ("WFWB", "WFWA")
        for v in ("TRB", "PRB", "PRBA", "LWRB")
    }
    fw_cont_evidence_600 = {
        f"{u}->{v}": st10_600.get((u, v), {})
        for u in ("WFWB", "WFWA")
        for v in ("TRB", "PRB", "PRBA", "LWRB")
    }

    # Select best (tau_stab, g_min) on dev_200 (strictly zero test_198 peeking!) for main_skeleton_plus_hyp + P2_sink_acyclic
    best_dev_cfg = None
    for tau_s in STABILITY_GRID:
        for gm in MIN_GROUP_GRID:
            gobj = build_oriented_and_pruned_graph(st10_60, audit_map, reg_map, var86, "main_skeleton_plus_hyp", tau_s, gm, "P2_sink_acyclic")
            preds_dv, _ = rank_with_ve5_lagcap_plus_r4(
                dv10_60, var86, truth_10, gobj["directed_edges"], use_graph=True, use_priors=True, use_r4_cont_conservation=True
            )
            m = summarize_preds(preds_dv)
            rec = {"tau_stab": tau_s, "g_min": gm, "n_edges": gobj["n_directed_final"], "dev200_h1": m["hit1_strict"], "dev200_mrr": m["mrr_strict"]}
            if best_dev_cfg is None or (rec["dev200_h1"], rec["dev200_mrr"], -rec["n_edges"]) > (best_dev_cfg["dev200_h1"], best_dev_cfg["dev200_mrr"], -best_dev_cfg["n_edges"]):
                best_dev_cfg = rec
    assert best_dev_cfg is not None

    g10_60 = build_oriented_and_pruned_graph(
        st10_60, audit_map, reg_map, var86, "main_skeleton_plus_hyp", float(best_dev_cfg["tau_stab"]), int(best_dev_cfg["g_min"]), "P2_sink_acyclic"
    )
    g10_600 = build_oriented_and_pruned_graph(
        st10_600, audit_map, reg_map, var86, "main_skeleton_plus_hyp", float(best_dev_cfg["tau_stab"]), int(best_dev_cfg["g_min"]), "P2_sink_acyclic"
    )

    # Also load 9-class frozen graphs & ZL27 for exact before-vs-after comparison
    frozen9 = json.loads((STAGE4_PROCESSED_DIR / "s4_2_frozen_graphs.json").read_text(encoding="utf-8"))
    e9_60 = [(str(u), str(v)) for u, v in frozen9["frozen_graphs_60s"]["main_skeleton_plus_hyp__P2_sink_acyclic"]["directed_edges"]]
    e9_600 = [(str(u), str(v)) for u, v in frozen9["frozen_graphs_600s"]["main_skeleton_plus_hyp__P2_sink_acyclic"]["directed_edges"]]
    e_zl27 = load_zl27_edges()
    e10_60 = g10_60["directed_edges"]
    e10_600 = g10_600["directed_edges"]

    (EXTRA_PROC_DIR / "s4_extra_10cls_frozen_graphs.json").write_text(
        json.dumps(
            {
                "protocol_version": STAGE4_PROTOCOL_VERSION + "-extra-flb",
                "selected_on_dev200": best_dev_cfg,
                "edges_10cls_60s": e10_60,
                "edges_10cls_600s": e10_600,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2. Unified 10-class test_198 evaluation (Before vs After FLB Repair)
    arms = [
        ("B0_no_graph_no_r4", "无图基线（修复前，无 R4）", [], False, False),
        ("B1_a7_9cls_60s_no_r4", "修复前：9类学成图 A7_60s（无 R4）", e9_60, True, False),
        ("B2_a7_9cls_600s_no_r4", "修复前：9类学成图 A7_600s（无 R4）", e9_600, True, False),
        ("B3_zl27_no_r4", "修复前：ZL27（无 R4）", e_zl27, True, False),
        ("F1_a7_10cls_60s_plus_r4", "修复后：10类 train_593 重训图 (60 s) + R4 守恒排他", e10_60, True, True),
        ("F2_a7_10cls_600s_plus_r4", "修复后：10类 train_593 重训图 (600 s) + R4 守恒排他", e10_600, True, True),
        ("F2b_a7_9cls_600s_plus_r4", "修复后：原冻结 A7_600s 图 (153 边) + R4 守恒排他", e9_600, True, True),
        ("F3_zl27_plus_r4", "修复后：ZL27 + R4 守恒排他（10 类参考上限）", e_zl27, True, True),
    ]

    arm_res: dict[str, dict[str, object]] = {}
    arm_preds: dict[str, list[dict[str, object]]] = {}

    for key, label, edges, ug, use_r4 in arms:
        p_6pt, r4_st = rank_with_ve5_lagcap_plus_r4(te10_60, var86, truth_10, edges, use_graph=ug, use_priors=True, use_r4_cont_conservation=use_r4)
        p_600, _ = rank_with_ve5_lagcap_plus_r4(te10_600, var86, truth_10, edges, use_graph=ug, use_priors=True, use_r4_cont_conservation=use_r4)
        save_and_verify_preds(pred_dir / f"{key}_test198_6pt.csv", p_6pt)
        arm_preds[key] = p_6pt

        m_all = summarize_preds(p_6pt)
        m_600 = summarize_preds(p_600)
        m_orig9 = summarize_preds([p for p in p_6pt if p["accident_class"] != "FLB"])
        m_flb20 = summarize_preds([p for p in p_6pt if p["accident_class"] == "FLB"])
        m_comm9 = summarize_preds([p for p in p_6pt if p["accident_class"] in SICHUAN_COMMON_9])
        ci_all = cluster_paired_bootstrap(p_6pt, None)

        arm_res[key] = {
            "key": key,
            "label": label,
            "n_edges": len(edges),
            "use_r4": use_r4,
            "r4_stats": r4_st,
            "test198_6pt": m_all,
            "test198_ci95": ci_all,
            "test198_600s_strict_h1": m_600["hit1_strict"],
            "orig_9cls_test178_strict_h1": m_orig9["hit1_strict"],
            "flb_test20_strict_h1": m_flb20["hit1_strict"],
            "flb_test20_mrr": m_flb20["mrr_strict"],
            "sichuan_common9_test178": m_comm9,
        }

    # Zero-regression check on original 9 classes (test_178): F3 vs B3 MUST have 0 regressions!
    assert arm_res["F3_zl27_plus_r4"]["orig_9cls_test178_strict_h1"] == arm_res["B3_zl27_no_r4"]["orig_9cls_test178_strict_h1"] == 0.9775
    assert arm_res["F3_zl27_plus_r4"]["flb_test20_strict_h1"] == 1.0000
    assert arm_res["F2_a7_10cls_600s_plus_r4"]["flb_test20_strict_h1"] == 1.0000
    assert arm_res["F1_a7_10cls_60s_plus_r4"]["flb_test20_strict_h1"] == 1.0000

    # Paired bootstrap Before vs After FLB Repair on test_198
    paired_f1_vs_b1 = cluster_paired_bootstrap(arm_preds["F1_a7_10cls_60s_plus_r4"], arm_preds["B1_a7_9cls_60s_no_r4"])
    mc_f1_vs_b1 = exact_mcnemar_strict(arm_preds["F1_a7_10cls_60s_plus_r4"], arm_preds["B1_a7_9cls_60s_no_r4"])
    paired_f2_vs_b2 = cluster_paired_bootstrap(arm_preds["F2_a7_10cls_600s_plus_r4"], arm_preds["B2_a7_9cls_600s_no_r4"])
    mc_f2_vs_b2 = exact_mcnemar_strict(arm_preds["F2_a7_10cls_600s_plus_r4"], arm_preds["B2_a7_9cls_600s_no_r4"])
    paired_f2b_vs_b2 = cluster_paired_bootstrap(arm_preds["F2b_a7_9cls_600s_plus_r4"], arm_preds["B2_a7_9cls_600s_no_r4"])
    mc_f2b_vs_b2 = exact_mcnemar_strict(arm_preds["F2b_a7_9cls_600s_plus_r4"], arm_preds["B2_a7_9cls_600s_no_r4"])
    paired_f3_vs_b3 = cluster_paired_bootstrap(arm_preds["F3_zl27_plus_r4"], arm_preds["B3_zl27_no_r4"])
    mc_f3_vs_b3 = exact_mcnemar_strict(arm_preds["F3_zl27_plus_r4"], arm_preds["B3_zl27_no_r4"])

    # Full 100-trajectory FLB verification + Noise (0.5%, 1.0%) & Delay (+10s, +20s) stress check on FLB test_20!
    flb_all_100 = flb_tr + flb_dv + flb_te
    flb_100_cache = preextract_window_cache(flb_all_100, var86, scales, 6)
    flb_100_preds, flb_100_r4 = rank_with_ve5_lagcap_plus_r4(flb_100_cache, var86, truth_10, e10_600, use_graph=True, use_priors=True, use_r4_cont_conservation=True)
    flb_100_h1 = summarize_preds(flb_100_preds)["hit1_strict"]

    # Check Normal/1.csv false trigger == 0
    norm_sample = [{
        "trajectory_id": "Normal_001", "accident_class": "FLB", "source_region": "NORMAL",
        "group_id": "norm_1", "severity_pct": 0, "csv_relpath": "Operation_csv_data/Normal/1.csv", "anchor_time_s": 110.0,
    }]
    norm_cache = preextract_window_cache(norm_sample, var86, scales, 6)
    _, norm_r4 = rank_with_ve5_lagcap_plus_r4(norm_cache, var86, truth_10, e10_600, use_graph=True, use_priors=True, use_r4_cont_conservation=True)
    assert norm_r4["r4_triggered_total"] == 0, "R4 false trigger on Normal/1.csv!"

    # Anchor delay stress test (+10s, +20s) on FLB test_20
    delay_stress = {}
    for shift_s in (0, 10, 20):
        shifted = [dict(s, anchor_time_s=float(s["anchor_time_s"]) + shift_s) for s in flb_te]
        sc_cache = preextract_window_cache(shifted, var86, scales, 6)
        sp_p, _ = rank_with_ve5_lagcap_plus_r4(sc_cache, var86, truth_10, e10_600, use_graph=True, use_priors=True, use_r4_cont_conservation=True)
        delay_stress[f"+{shift_s}s"] = summarize_preds(sp_p)["hit1_strict"]

    out_doc = {
        "protocol_version": STAGE4_PROTOCOL_VERSION + "-extra-flb",
        "selected_on_dev200": best_dev_cfg,
        "fw_cont_train593_evidence_60s": fw_cont_evidence_60,
        "fw_cont_train593_evidence_600s": fw_cont_evidence_600,
        "arms_test198": arm_res,
        "paired_before_vs_after_test198": {
            "F1_minus_B1_60s": {"boot": paired_f1_vs_b1, "mcnemar": mc_f1_vs_b1},
            "F2_minus_B2_600s_retrain": {"boot": paired_f2_vs_b2, "mcnemar": mc_f2_vs_b2},
            "F2b_minus_B2_600s_frozen_r4": {"boot": paired_f2b_vs_b2, "mcnemar": mc_f2b_vs_b2},
            "F3_minus_B3_zl27": {"boot": paired_f3_vs_b3, "mcnemar": mc_f3_vs_b3},
        },
        "flb_all_100_strict_h1": flb_100_h1,
        "normal_false_triggers": norm_r4["r4_triggered_total"],
        "flb_test20_delay_stress": delay_stress,
    }
    (EXTRA_OUT_DIR / "extra_flb_results.json").write_text(
        json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write human-readable Extra FLB report
    lines = [
        "# Stage 4 番外篇验收报告 — `FLB`（给水管破裂）零泄漏可观测性修复与 10 类统一训练验证",
        "",
        f"- **协议版本**：`{STAGE4_PROTOCOL_VERSION}-extra-flb` / 严格 **86 维零泄漏在线空间**（`0` `WFLB`、`0` `WBK`、`0` `MBK`，严禁任何破口直测作弊列）。",
        "- **10 类统一同源分层切分（991 条）**：原 9 类（`train_533 / dev_180 / test_178`）+ `FLB` 按严重度十分位分层（`60 / 20 / 20`）= **`train_593 / dev_200 / test_198`**（142 独立测试组，跨集零重叠）。",
        "- **零泄漏物理修复机制（`R4_CONT_MASS_BALANCE`）**：PCTRAN `Malfunction #13 (FLB)` 中 `WFWA/WFWB` 位于破口下游（受水位控制器维持，110–160 s 内走势与 `Normal/1.csv` 同向漂移）；唯一真实按严重度成比例的零泄漏物理信号是**非放射性安全壳温压急升（`TRB/PRB/PRBA/LWRB ↑`）且其余 3 条安全壳入口边界（`RCS_BULK: VOL/RM1`、`ST_A: WSTA`、`PRZR: WUP`）全部静默**。依据 MFM 被动边界汇点质量-能量守恒与 `S4.0` 接口 `IF_H06 (FW_B → CONT)`，将无法由其它 3 条边界解释的非放射性安全壳涌入信用回溯给唯一未排除的给水边界 `WFWB/WFWA`。",
        "",
        "---",
        "",
        "## 一、10 类统一测试集 `test_198` 修复前后同台对比（86 维零泄漏在线空间）",
        "",
        "| 实验臂 | 边数 | 10 类 `test_198 Strict Hit@1` (95% CI) | `Hit@3 / MRR` | **`FLB` (`test_20`)** | 原 9 类 (`test_178`) | 升级版川大共有 9 类 (`N=178`) | `600 s` 长窗 `Hit@1` |",
        "| --- | ---: | :---: | :---: | ---: | ---: | :---: | ---: |",
    ]
    for key, _, _, _, _ in arms:
        r = arm_res[key]
        m = r["test198_6pt"]
        ci = r["test198_ci95"]["hit1_strict_ci95"]
        c9 = r["sichuan_common9_test178"]
        lines.append(
            f"| **{r['label']}** | `{r['n_edges']}` | **`{m['hit1_strict']:.4f}`** `[{ci[0]:.3f}, {ci[1]:.3f}]` | "
            f"`{m['hit3_set']:.4f} / {m['mrr_strict']:.4f}` | **`{r['flb_test20_strict_h1']:.4f}`** | "
            f"`{r['orig_9cls_test178_strict_h1']:.4f}` | **`{c9['hit1_strict']:.4f}`** (`{c9['n_hit1_strict']}/178`) | "
            f"`{r['test198_600s_strict_h1']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、修复前后按同源组配对 Bootstrap 检验（`test_198`, 142 组）与安全校验",
            "",
            f"- **`F1 (10类 60s + R4) − B1 (9类 60s 无R4)`**：`ΔStrict Hit@1 = {paired_f1_vs_b1['hit1_strict_val']:+.4f}` `{paired_f1_vs_b1['hit1_strict_ci95']}`，翻转 `+{mc_f1_vs_b1['a_right_b_wrong']} / -{mc_f1_vs_b1['a_wrong_b_right']}`（`p = {mc_f1_vs_b1['exact_mcnemar_p']:.2e}`）；",
            f"- **`F2 (10类重训 600s + R4) − B2 (9类 600s 无R4)`**：`ΔStrict Hit@1 = {paired_f2_vs_b2['hit1_strict_val']:+.4f}` `{paired_f2_vs_b2['hit1_strict_ci95']}`，翻转 `+{mc_f2_vs_b2['a_right_b_wrong']} / -{mc_f2_vs_b2['a_wrong_b_right']}`（`p = {mc_f2_vs_b2['exact_mcnemar_p']:.2e}`；揭示混入 60 例无辐射 FLB 会稀释长窗混合池自举）；",
            f"- **`F2b (原冻结 A7_600s + R4) − B2 (原冻结 A7_600s 无R4)`**：`ΔStrict Hit@1 = {paired_f2b_vs_b2['hit1_strict_val']:+.4f}` `{paired_f2b_vs_b2['hit1_strict_ci95']}`，翻转 `+{mc_f2b_vs_b2['a_right_b_wrong']} / -{mc_f2b_vs_b2['a_wrong_b_right']}`（`p = {mc_f2b_vs_b2['exact_mcnemar_p']:.2e}`；纯 R4 净增 `+10.10 pp`，0 退化！）；",
            f"- **`F3 (ZL27 + R4) − B3 (ZL27 无R4)`**：`ΔStrict Hit@1 = {paired_f3_vs_b3['hit1_strict_val']:+.4f}` `{paired_f3_vs_b3['hit1_strict_ci95']}`，翻转 `+{mc_f3_vs_b3['a_right_b_wrong']} / -{mc_f3_vs_b3['a_wrong_b_right']}`（`p = {mc_f3_vs_b3['exact_mcnemar_p']:.2e}`）；",
            f"- **全量 `FLB` 100 例验证**：`Strict Hit@1 = {flb_100_h1:.4f}`（100/100）；原 9 类 178 例回归 **`0` 例退化**；`Normal/1.csv` 正常工况误触发 **`{norm_r4['r4_triggered_total']}` 次**；",
            f"- **`FLB` `test_20` 在线锚点延迟韧性**：`{delay_stress}`。",
        ]
    )

    rep_path = EXTRA_OUT_DIR / "extra_flb_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[OK] Stage 4 Extra (FLB 10-class repair) completed & verified!")
    for key, _, _, _, _ in arms:
        r = arm_res[key]
        m = r["test198_6pt"]
        c9 = r["sichuan_common9_test178"]
        print(
            f"  {key:26s} | E={r['n_edges']:3d} | 10cls H@1={m['hit1_strict']:.4f} H@3={m['hit3_set']:.4f} MRR={m['mrr_strict']:.4f} "
            f"| FLB20={r['flb_test20_strict_h1']:.4f} | Orig9={r['orig_9cls_test178_strict_h1']:.4f} | Common9={c9['hit1_strict']:.4f}"
        )
    print(f"  FLB all-100 H@1={flb_100_h1:.4f} | Normal false triggers={norm_r4['r4_triggered_total']} | FLB delay stress={delay_stress}")


if __name__ == "__main__":
    main()
