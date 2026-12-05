"""Stage 2 — E3.1 Alignment (CCPG-Aligned Known-Graph Verification, Decoupling & Stress Protocols).

Aligns Stage 2 E3 with Sun et al. (Applied Sciences 2026, 16, 5930, CCPG) while keeping
our unsupervised, zero-leakage, known-causal-graph 18-region localization setting intact:

  - Experiment A (CCPG Table 5 Topology Sensitivity + Table 8 Exact McNemar Test):
      Tests Physical Known Graph vs:
        1. Reversed-Edge Graph (flipping u->v to v->u on the release_rad DAG)
        2. 100-seed Isomorphic Node-Permuted Random Graph (preserves exact degree/DAG/sink
           structure while destroying true physical-node correspondence)
        3. 100-seed Random Directed Graph (same edge count)
      plus Exact two-sided McNemar test on paired case-level Hit@1 predictions.

  - Experiment B (CCPG Table A1 & Table A4 Radiation-Node Decoupled Known Graph `v1.2-ccpg`):
      Per CCPG Table A1 (`N08` vs `N12`) and Table A4 (`SGATR: N06 -> N12`):
        * Unifies area/process radiation monitors `RM1, RM2, RM3` into `RAD_ENV` (`N12`),
          purifying `TURB_COND` (`[TBLD]`) and `CONT` (`[PRB, PRBA, TRB, LWRB, WCSP]`).
        * Adds the two published primary-to-secondary radiation-evidence edges
          `SG_A -> RAD_ENV` and `SG_B -> RAD_ENV` to the acyclic `release_rad` DAG (12 edges).
      Isolates cleanly via paired comparisons:
        * `E2_v1.2 - E2_v1.1` (pure node-decoupling effect, no graph)
        * `E3.1 - E2_v1.2`    (pure known-graph effect on decoupled nodes)
        * `E3.1 - E3.0`       (v1.2 CCPG-aligned graph vs v1.1 mixed graph)
        * `E3.1 - E1.1`       (cumulative total gain)

  - Experiment C (CCPG Table 6 & Table A3 Feature-Restricted Stress Protocols + Fig. 6 Evidence Cards):
      Evaluates `E1.1 -> E2 -> E3.0 / E3.1` across:
        1. `Full_70ch`        : 70 allowed ordinary channels (0 direct leaks)
        2. `No_Dose_68ch`     : removes `DTHY, DWB` (exact CCPG No-dose)
        3. `Sensor_Only_59ch` : removes all 11 dose & radiation/activity channels
                                (`RM1-RM4, RC87, RC131, STRB, STSG, STTB, DTHY, DWB`)
      and emits CCPG Fig. 6 style operator-reviewable case evidence cards.

Outputs:
  - outputs/stage2/predictions/e3_1/{main_6pt,early_3pt}/{test_178,all_891}.csv
  - outputs/stage2/e3_1_results.json
  - outputs/stage2/e3_1_ccpg_report.md

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import copy
import json
import math
import random
import statistics
from pathlib import Path

from common import (
    cluster_bootstrap_ci,
    compute_ranking_metrics,
    load_frozen_stage2_assets,
    paired_cluster_bootstrap_diff,
    save_and_verify_predictions,
)
from config import (
    EARLY_WINDOW_POINTS,
    MAIN_WINDOW_POINTS,
    RANDOM_SEED,
    STAGE2_OUTPUTS_DIR,
    STAGE2_PROTOCOL_VERSION,
)
from run_e1 import compute_ab_2way_regression
from run_e1_1 import run_e1_1_on_samples
from run_e2 import run_e2_on_samples
from run_e2_1 import REGION_K_LIST, decompose_from_preds
from run_e3 import (
    E3_EXTRA_FIELDS,
    E3_FROZEN_TAU,
    audit_dev_graph_configs,
    build_known_graph_structures,
    run_e3_on_samples,
)

N_RANDOM_GRAPH_SEEDS = 100

# CCPG Table A1 radiation-monitor decoupling (RM1-RM4 unified in RAD_ENV / N12)
CCPG_DECOUPLED_MOVES: dict[str, str] = {
    "RM1": "RAD_ENV",  # from CONT -> RAD_ENV
    "RM2": "RAD_ENV",  # from TURB_COND -> RAD_ENV
    "RM3": "RAD_ENV",  # from TURB_COND -> RAD_ENV
}
CCPG_EXTRA_REL_EDGES: list[dict[str, str]] = [
    {"source": "SG_A", "target": "RAD_ENV", "type": "release_rad", "label": "CCPG Table A4: SG-A传热管破口辐射监测(N06->N12)"},
    {"source": "SG_B", "target": "RAD_ENV", "type": "release_rad", "label": "CCPG Table A4: SG-B传热管破口辐射监测(N07->N12)"},
]

# CCPG Table A3 feature-restricted channel removal sets
DOSE_CHANNELS = frozenset({"DTHY", "DWB"})
RADIATION_AND_DOSE_CHANNELS = frozenset(
    {"RM1", "RM2", "RM3", "RM4", "RC87", "RC131", "STRB", "STSG", "STTB", "DTHY", "DWB"}
)


def exact_mcnemar_test(preds_a: list[dict[str, object]], preds_b: list[dict[str, object]]) -> dict[str, object]:
    """Exact two-sided McNemar test on paired case-level Hit@1 (CCPG Table 8)."""
    assert [p["trajectory_id"] for p in preds_a] == [p["trajectory_id"] for p in preds_b]
    a_wrong_b_right = 0
    a_right_b_wrong = 0
    for pa, pb in zip(preds_a, preds_b):
        ha = bool(pa["hit_at_1"])
        hb = bool(pb["hit_at_1"])
        if (not ha) and hb:
            a_wrong_b_right += 1
        elif ha and (not hb):
            a_right_b_wrong += 1
    n_disc = a_wrong_b_right + a_right_b_wrong
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(a_wrong_b_right, a_right_b_wrong)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0**n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": len(preds_a),
        "a_wrong_b_right": a_wrong_b_right,
        "a_right_b_wrong": a_right_b_wrong,
        "n_discordant": n_disc,
        "exact_mcnemar_p": p_val,
    }


def build_ccpg_decoupled_assets(
    regions: list[str],
    allowed_channels: list[str],
    region_to_channels: dict[str, list[str]],
    graph_data: dict[str, object],
) -> tuple[dict[str, list[str]], dict[str, object]]:
    """Construct CCPG Table A1/A4 radiation-decoupled region mapping & v1.2-ccpg known graph."""
    new_r2c: dict[str, list[str]] = {r: [] for r in regions}
    for r in regions:
        for ch in region_to_channels[r]:
            dst = CCPG_DECOUPLED_MOVES.get(ch, r)
            new_r2c[dst].append(ch)
    assert sum(len(v) for v in new_r2c.values()) == len(allowed_channels)
    assert all(len(new_r2c[r]) > 0 for r in regions), "Every region keeps >=1 channel in v1.2-ccpg"

    g_v12 = copy.deepcopy(graph_data)
    g_v12["graph_version"] = "pctran-3loop-full-plant-v1.2-ccpg-decoupled"
    edges: list[dict[str, object]] = g_v12["edges"]  # type: ignore[assignment]
    existing = {(str(e["source"]), str(e["target"])) for e in edges}
    for extra in CCPG_EXTRA_REL_EDGES:
        if (extra["source"], extra["target"]) not in existing:
            edges.append(dict(extra))
    g_struct_v12 = build_known_graph_structures(g_v12)
    return new_r2c, g_struct_v12


def make_custom_rel_graph_struct(
    base_struct: dict[str, object],
    new_rel_edges: list[tuple[str, str]],
) -> dict[str, object]:
    """Create a shallow graph_struct copy with replaced `release_rad` edge pairs for topology controls."""
    g = copy.deepcopy(base_struct)
    g["edge_subsets"]["release_rad"] = list(new_rel_edges)  # type: ignore[index]
    return g


def run_topology_sensitivity_controls(
    test_samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    region_to_channels: dict[str, list[str]],
    graph_struct: dict[str, object],
    frozen_cfg: dict[str, object],
    phys_preds: list[dict[str, object]],
    n_points: int = MAIN_WINDOW_POINTS,
) -> dict[str, object]:
    """CCPG Table 5 topology sensitivity: Physical vs Reversed vs 100-seed Isomorphic Permuted vs 100-seed Random."""
    phys_edges: list[tuple[str, str]] = list(graph_struct["edge_subsets"]["release_rad"])  # type: ignore[index]
    n_edges = len(phys_edges)
    phys_m = compute_ranking_metrics(phys_preds)

    # 1. Reversed-direction graph (same undirected skeleton, opposite causal direction)
    rev_edges = [(v, u) for u, v in phys_edges]
    rev_struct = make_custom_rel_graph_struct(graph_struct, rev_edges)
    rev_preds = run_e3_on_samples(
        test_samples, regions, allowed_channels, channels_meta, region_to_channels,
        rev_struct, n_points, frozen_cfg, tau=E3_FROZEN_TAU,
    )
    rev_m = compute_ranking_metrics(rev_preds)
    rev_mcnemar = exact_mcnemar_test(phys_preds, rev_preds)
    rev_diff = paired_cluster_bootstrap_diff(phys_preds, rev_preds)

    # 2. 100-seed Isomorphic Node-Permuted Random Graph (exact same DAG topology & degree distribution)
    rng_iso = random.Random(RANDOM_SEED + 101)
    iso_h1: list[float] = []
    iso_h3: list[float] = []
    iso_h5: list[float] = []
    iso_mrr: list[float] = []
    iso_ge_phys = 0
    for _ in range(N_RANDOM_GRAPH_SEEDS):
        perm = list(regions)
        rng_iso.shuffle(perm)
        rmap = dict(zip(regions, perm))
        perm_edges = [(rmap[u], rmap[v]) for u, v in phys_edges]
        p_struct = make_custom_rel_graph_struct(graph_struct, perm_edges)
        pp = run_e3_on_samples(
            test_samples, regions, allowed_channels, channels_meta, region_to_channels,
            p_struct, n_points, frozen_cfg, tau=E3_FROZEN_TAU,
        )
        pm = compute_ranking_metrics(pp)
        iso_h1.append(float(pm["hit_at_1"]))
        iso_h3.append(float(pm["hit_at_3"]))
        iso_h5.append(float(pm["hit_at_5"]))
        iso_mrr.append(float(pm["mrr"]))
        if float(pm["hit_at_1"]) >= float(phys_m["hit_at_1"]) - 1e-12:
            iso_ge_phys += 1

    # 3. 100-seed Uniform Random Directed Graph (same edge count, no self-loops)
    all_pairs = [(u, v) for u in regions for v in regions if u != v]
    rng_er = random.Random(RANDOM_SEED + 202)
    er_h1: list[float] = []
    er_h3: list[float] = []
    er_h5: list[float] = []
    er_mrr: list[float] = []
    er_ge_phys = 0
    for _ in range(N_RANDOM_GRAPH_SEEDS):
        rand_edges = rng_er.sample(all_pairs, n_edges)
        r_struct = make_custom_rel_graph_struct(graph_struct, rand_edges)
        rp = run_e3_on_samples(
            test_samples, regions, allowed_channels, channels_meta, region_to_channels,
            r_struct, n_points, frozen_cfg, tau=E3_FROZEN_TAU,
        )
        rm = compute_ranking_metrics(rp)
        er_h1.append(float(rm["hit_at_1"]))
        er_h3.append(float(rm["hit_at_3"]))
        er_h5.append(float(rm["hit_at_5"]))
        er_mrr.append(float(rm["mrr"]))
        if float(rm["hit_at_1"]) >= float(phys_m["hit_at_1"]) - 1e-12:
            er_ge_phys += 1

    def summarize_dist(vals: list[float]) -> dict[str, float]:
        return {
            "mean": round(statistics.mean(vals), 6),
            "std": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
        }

    return {
        "n_edges": n_edges,
        "n_random_seeds": N_RANDOM_GRAPH_SEEDS,
        "physical_graph": {
            "hit_at_1": phys_m["hit_at_1"],
            "hit_at_3": phys_m["hit_at_3"],
            "hit_at_5": phys_m["hit_at_5"],
            "mrr": phys_m["mrr"],
        },
        "reversed_edge_graph": {
            "hit_at_1": rev_m["hit_at_1"],
            "hit_at_3": rev_m["hit_at_3"],
            "hit_at_5": rev_m["hit_at_5"],
            "mrr": rev_m["mrr"],
            "phys_minus_rev": rev_diff,
            "exact_mcnemar_phys_vs_rev": rev_mcnemar,
        },
        "isomorphic_node_permuted_100": {
            "hit_at_1": summarize_dist(iso_h1),
            "hit_at_3": summarize_dist(iso_h3),
            "hit_at_5": summarize_dist(iso_h5),
            "mrr": summarize_dist(iso_mrr),
            "seeds_ge_physical_hit1": iso_ge_phys,
            "empirical_p_hit1": round((iso_ge_phys + 1) / (N_RANDOM_GRAPH_SEEDS + 1), 6),
        },
        "random_directed_100": {
            "hit_at_1": summarize_dist(er_h1),
            "hit_at_3": summarize_dist(er_h3),
            "hit_at_5": summarize_dist(er_h5),
            "mrr": summarize_dist(er_mrr),
            "seeds_ge_physical_hit1": er_ge_phys,
            "empirical_p_hit1": round((er_ge_phys + 1) / (N_RANDOM_GRAPH_SEEDS + 1), 6),
        },
    }


def run_feature_restricted_stress_protocols(
    test_samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    r2c_v11: dict[str, list[str]],
    r2c_v12: dict[str, list[str]],
    g_v11: dict[str, object],
    g_v12: dict[str, object],
    cfg_v11: dict[str, object],
    cfg_v12: dict[str, object],
    n_points: int,
) -> dict[str, object]:
    """CCPG Table 6 & Table A3 feature-restricted stress protocols on test_178."""
    regimes = [
        ("Full_70ch", frozenset()),
        ("No_Dose_68ch", DOSE_CHANNELS),
        ("Sensor_Only_59ch", RADIATION_AND_DOSE_CHANNELS),
    ]
    out: dict[str, object] = {}
    for name, drop_set in regimes:
        kept_chs = [c for c in allowed_channels if c not in drop_set]
        r2c_11_f = {r: [c for c in r2c_v11[r] if c not in drop_set] for r in regions}
        r2c_12_f = {r: [c for c in r2c_v12[r] if c not in drop_set] for r in regions}

        # Note: E1.1 handles empty region lists gracefully? Let's guard via run_e2/run_e3 or custom E1.1 pass.
        # On Sensor_Only_59ch, RAD_ENV has 0 channels, so wrap E1.1 safely:
        def run_e1_1_safe(r2c_map: dict[str, list[str]]) -> list[dict[str, object]]:
            if all(len(v) > 0 for v in r2c_map.values()):
                return run_e1_1_on_samples(test_samples, regions, kept_chs, channels_meta, r2c_map, n_points)
            # Reuse E2 with tau=1e18 (forces fallback_to_e1=True -> exact E1.1 window_max ranking!)
            return run_e2_on_samples(
                test_samples, regions, kept_chs, channels_meta, r2c_map, n_points, tau=1e18, arb_mode="window_max"
            )

        p_e1_1 = run_e1_1_safe(r2c_11_f)
        p_e2_11 = run_e2_on_samples(
            test_samples, regions, kept_chs, channels_meta, r2c_11_f, n_points, tau=E3_FROZEN_TAU, arb_mode="onset_step_dev"
        )
        p_e3_0 = run_e3_on_samples(
            test_samples, regions, kept_chs, channels_meta, r2c_11_f, g_v11, n_points, cfg_v11, tau=E3_FROZEN_TAU
        )
        p_e2_12 = run_e2_on_samples(
            test_samples, regions, kept_chs, channels_meta, r2c_12_f, n_points, tau=E3_FROZEN_TAU, arb_mode="onset_step_dev"
        )
        p_e3_1 = run_e3_on_samples(
            test_samples, regions, kept_chs, channels_meta, r2c_12_f, g_v12, n_points, cfg_v12, tau=E3_FROZEN_TAU
        )

        out[name] = {
            "n_channels": len(kept_chs),
            "dropped_channels": sorted(drop_set & set(allowed_channels)),
            "e1_1_v11": compute_ranking_metrics(p_e1_1),
            "e2_v11": compute_ranking_metrics(p_e2_11),
            "e3_0_v11": compute_ranking_metrics(p_e3_0),
            "e2_v12": compute_ranking_metrics(p_e2_12),
            "e3_1_v12": compute_ranking_metrics(p_e3_1),
            "ab_2way_e3_1": compute_ab_2way_regression(p_e3_1),
            "paired_e3_1_minus_e2_v12": paired_cluster_bootstrap_diff(p_e3_1, p_e2_12),
        }
    return out


def build_case_evidence_cards(
    test_e1_1: list[dict[str, object]],
    test_e2: list[dict[str, object]],
    test_e3_0: list[dict[str, object]],
    test_e3_1: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Build CCPG Fig. 6 style operator-reviewable evidence cards (1 representative per source region)."""
    by_tid = {
        "e1_1": {str(p["trajectory_id"]): p for p in test_e1_1},
        "e2": {str(p["trajectory_id"]): p for p in test_e2},
        "e3_0": {str(p["trajectory_id"]): p for p in test_e3_0},
        "e3_1": {str(p["trajectory_id"]): p for p in test_e3_1},
    }
    # Pick median-severity representative test trajectory per source region (deterministic)
    by_reg: dict[str, list[dict[str, object]]] = {}
    for p in test_e3_1:
        by_reg.setdefault(str(p["true_region"]), []).append(p)

    cards: list[dict[str, object]] = []
    for reg in sorted(by_reg.keys()):
        items = sorted(by_reg[reg], key=lambda x: (int(x["severity_pct"]), str(x["trajectory_id"])))
        rep = items[len(items) // 2]
        tid = str(rep["trajectory_id"])
        p1 = by_tid["e1_1"][tid]
        p2 = by_tid["e2"][tid]
        p30 = by_tid["e3_0"][tid]
        p31 = by_tid["e3_1"][tid]
        cards.append(
            {
                "trajectory_id": tid,
                "accident_class": rep["accident_class"],
                "severity_pct": rep["severity_pct"],
                "true_region": reg,
                "rank_progression": {
                    "e1_1": int(p1["true_rank"]),
                    "e2": int(p2["true_rank"]),
                    "e3_0": int(p30["true_rank"]),
                    "e3_1": int(p31["true_rank"]),
                },
                "e3_1_top3_regions": p31["top3_regions"],
                "e3_1_top1_channel": p31["top1_evidence_channel"],
                "e3_1_true_channel": p31["true_evidence_channel"],
                "first_breach_time_s": p31["first_breach_time_s"],
                "first_breach_batch_size": p31["first_breach_batch_size"],
                "true_in_first_batch": p31["true_in_first_batch"],
                "graph_edges_fired": p31["graph_edges_fired"],
            }
        )
    return cards


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def write_e3_1_report(results: dict[str, object]) -> None:
    m6 = results["main_6pt"]  # type: ignore[index]
    e3w = results["early_3pt"]  # type: ignore[index]
    cfg = results["frozen_e3_1_config"]  # type: ignore[index]

    lines: list[str] = [
        "# Stage 2 — E3.1 报告（CCPG 对齐：已知因果图严谨性验证、辐射解耦与特征压力协议）",
        "",
        f"- **协议版本**：`{STAGE2_PROTOCOL_VERSION}` / 变体 `E3.1 (CCPG-Aligned Known-Graph Verification)`",
        "- **论文对齐依据**：Sun et al. (*Applied Sciences* 2026, 16, 5930, **CCPG**)：",
        "  - **实验 A（Table 5 & Table 8）**：物理因果图 vs 反转方向图 vs 100-seed 同构节点置换随机图 vs 100-seed 均匀随机图 + Exact McNemar 检验；",
        "  - **实验 B（Table A1 & Table A4）**：将 `RM1–RM3` 与 `RM4` 统一收口至独立辐射节点 `RAD_ENV`（纯化 `TURB_COND` 与 `CONT`），并补齐已知一→二回路辐射边 `SG_A → RAD_ENV`、`SG_B → RAD_ENV`（`v1.2-ccpg`），隔离“节点解耦”与“已知物理图”各自净贡献；",
        "  - **实验 C（Table 6 & Table A3 + Fig. 6）**：`Full_70ch` vs `No_Dose_68ch` vs `Sensor_Only_59ch`（去全部辐射与剂量测点）压力协议 + 操纵员可审查案例证据链卡片。",
        f"- **冻结配置（严格仅在 `dev_180` 6 点主窗锁定）**：`{cfg['id']}`（`family={cfg['family']}`, `alpha={cfg.get('alpha')}`, `beta={cfg.get('beta')}`, `n_hops={cfg.get('n_hops')}`），0 禁用直接泄漏字段。",
        "",
        "---",
        "",
        "## 实验 A：已知因果图拓扑敏感性对照（CCPG Table 5）与 Exact McNemar 检验（Table 8）",
        "",
        "> 对比 CCPG Table 5（有监督闭集分类中随机图达到 `1.0000`）——下表在**无监督、零标签的 18 区域故障源定位**（`test_178`, `main_6pt`）上直接检验物理因果边与方向的真实有效性。",
        "",
        "| 图版本与拓扑对照 | `Hit@1` (mean ± std) | `Hit@3` | `Hit@5` | `MRR` | 随机图≥物理图次数 (`经验p`) / Exact McNemar `p` |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for glbl, tkey in [("`E3.0 (v1.1 混居图, 10边)`", "topo_sensitivity_e3_0_test178"), ("`E3.1 (v1.2-ccpg 解耦图, 12边)`", "topo_sensitivity_e3_1_test178")]:
        ts = m6[tkey]
        pg = ts["physical_graph"]
        rv = ts["reversed_edge_graph"]
        iso = ts["isomorphic_node_permuted_100"]
        er = ts["random_directed_100"]
        lines.append(
            f"| **{glbl} · 真实物理因果图** | **{pg['hit_at_1']:.4f}** | **{pg['hit_at_3']:.4f}** | **{pg['hit_at_5']:.4f}** | **{pg['mrr']:.4f}** | 基准（真实物理方向） |"
        )
        lines.append(
            f"| {glbl} · 反转方向图 (`Reversed`) | {rv['hit_at_1']:.4f} | {rv['hit_at_3']:.4f} | {rv['hit_at_5']:.4f} | {rv['mrr']:.4f} | "
            f"McNemar `p={fmt_p(rv['exact_mcnemar_phys_vs_rev']['exact_mcnemar_p'])}` (`Δ={rv['phys_minus_rev']['hit_at_1_diff']:+.4f}`) |"
        )
        lines.append(
            f"| {glbl} · 同构节点置换随机图 (100 seeds) | `{iso['hit_at_1']['mean']:.4f} ± {iso['hit_at_1']['std']:.4f}` (max `{iso['hit_at_1']['max']:.4f}`) | "
            f"`{iso['hit_at_3']['mean']:.4f}` | `{iso['hit_at_5']['mean']:.4f}` | `{iso['mrr']['mean']:.4f}` | "
            f"`{iso['seeds_ge_physical_hit1']}/100` (`p={iso['empirical_p_hit1']:.4f}`) |"
        )
        lines.append(
            f"| {glbl} · 均匀随机有向图 (100 seeds) | `{er['hit_at_1']['mean']:.4f} ± {er['hit_at_1']['std']:.4f}` (max `{er['hit_at_1']['max']:.4f}`) | "
            f"`{er['hit_at_3']['mean']:.4f}` | `{er['hit_at_5']['mean']:.4f}` | `{er['mrr']['mean']:.4f}` | "
            f"`{er['seeds_ge_physical_hit1']}/100` (`p={er['empirical_p_hit1']:.4f}`) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 实验 B：CCPG Table A1/A4 辐射节点解耦（`v1.2-ccpg`）净贡献拆分",
            "",
            "### B.1 完整递进链主指标（`test_178` & `indep_136`，6 点主窗）",
            "",
            "| 方法与切片 | `Hit@1` (95% CI) | `Hit@3` | `Hit@5` / `Avg@5` | `MRR` | Macro `Hit@1` | Stage 1 A/B |",
            "| --- | :---: | ---: | :---: | ---: | ---: | :---: |",
        ]
    )
    for skey, sname in [
        ("test_178", "冻结测试集全量 (178)"),
        ("independent_unseen_test_136", "独立未见测试集 (136)"),
        ("stage1_regression_test_42", "Stage 1 回归子集 (42)"),
        ("dev_180", "开发集 (180)"),
        ("all_891_reference", "全量参考 (891)"),
    ]:
        sl = m6["e3_1_slices"][skey]
        m = sl["metrics"]
        ci = sl["bootstrap_ci95"]
        ab = m6["stage1_ab_2way_e3_1"]
        ab_s = f"**{ab['balanced_accuracy_2way']:.4f}**" if skey == "test_178" else "—"
        lines.append(
            f"| `E3.1 (v1.2-ccpg)` · {sname} | **{m['hit_at_1']:.4f}** `[{ci['hit_at_1_ci95'][0]:.3f}, {ci['hit_at_1_ci95'][1]:.3f}]` | "
            f"**{m['hit_at_3']:.4f}** | {m['hit_at_5']:.4f} / {m['avg_at_5']:.4f} | **{m['mrr']:.4f}** | {m['macro_hit_at_1']:.4f} | {ab_s} |"
        )

    lines.extend(
        [
            "",
            "### B.2 严格配对归因表（同源组 Bootstrap 95% CI + Exact McNemar 检验，`test_178`, 6 点主窗）",
            "",
            "| 配对比较（严格隔离变量） | `ΔHit@1` (95% CI) | `ΔHit@3` (95% CI) | `ΔMRR` (95% CI) | 不一致配对 (`A错B对 / A对B错`) | Exact McNemar `p` |",
            "| --- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for plbl, pkey, mkey in [
        ("`E3.0 − E2(v1.1)`（原混居图纯图增益）", "paired_e3_0_minus_e2_v11", "mcnemar_e3_0_vs_e2_v11"),
        ("`E2(v1.2) − E2(v1.1)`（纯辐射节点解耦，无图）", "paired_e2_v12_minus_e2_v11", "mcnemar_e2_v12_vs_e2_v11"),
        ("`E3.1 − E2(v1.2)`（解耦后已知因果图净增益）", "paired_e3_1_minus_e2_v12", "mcnemar_e3_1_vs_e2_v12"),
        ("`E3.1 − E3.0`（CCPG 解耦图 vs 混居图升级）", "paired_e3_1_minus_e3_0", "mcnemar_e3_1_vs_e3_0"),
        ("`E3.1 − E1.1`（相对空图基线累计总增益）", "paired_e3_1_minus_e1_1", "mcnemar_e3_1_vs_e1_1"),
    ]:
        d = m6[pkey]
        mc = m6[mkey]
        lines.append(
            f"| {plbl} | **{d['hit_at_1_diff']:+.4f}** `[{d['hit_at_1_ci95'][0]:+.3f}, {d['hit_at_1_ci95'][1]:+.3f}]` | "
            f"{d['hit_at_3_diff']:+.4f} `[{d['hit_at_3_ci95'][0]:+.3f}, {d['hit_at_3_ci95'][1]:+.3f}]` | "
            f"**{d['mrr_diff']:+.4f}** `[{d['mrr_ci95'][0]:+.3f}, {d['mrr_ci95'][1]:+.3f}]` | "
            f"`{mc['a_wrong_b_right']} / {mc['a_right_b_wrong']}` | `{fmt_p(mc['exact_mcnemar_p'])}` |"
        )

    lines.extend(
        [
            "",
            "### B.3 `E3.1 (v1.2-ccpg)` 分源区域明细（`test_178`, 6 点主窗）",
            "",
            "| 真实源区域 | 样本数 | `Hit@1` | `Hit@3` | `Hit@5` | `MRR` | 平均排名 (`E3.0 → E3.1`) | 抢占 Top-1 的区域 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
        ]
    )
    e30_per = m6["e3_0_per_region_test178"]
    for reg, info in m6["e3_1_slices"]["test_178"]["metrics"]["per_region"].items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        lines.append(
            f"| `{reg}` | {info['n']} | **{info['hit_at_1']:.4f}** | {info['hit_at_3']:.4f} | "
            f"{info['hit_at_5']:.4f} | {info['mrr']:.4f} | `{e30_per[reg]['mean_rank']:.2f} → {info['mean_rank']:.2f}` | {conf} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 实验 C：CCPG Table 6 特征受限压力协议与 Fig. 6 可审查案例证据链",
            "",
            "### C.1 特征剥离压力协议对比（冻结测试集 178 例，6 点主窗）",
            "",
            "| 特征协议 | 通道数 | `E1.1 Hit@1 / MRR` | `E2(v1.1) Hit@1 / MRR` | `E3.0(v1.1) Hit@1 / MRR` | `E2(v1.2) Hit@1 / MRR` | **`E3.1(v1.2) Hit@1 / MRR`** | `E3.1` Stage 1 A/B |",
            "| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    sp = m6["stress_protocols_test178"]
    for pname in ("Full_70ch", "No_Dose_68ch", "Sensor_Only_59ch"):
        blk = sp[pname]
        lines.append(
            f"| `{pname}` | {blk['n_channels']} | "
            f"`{blk['e1_1_v11']['hit_at_1']:.4f} / {blk['e1_1_v11']['mrr']:.4f}` | "
            f"`{blk['e2_v11']['hit_at_1']:.4f} / {blk['e2_v11']['mrr']:.4f}` | "
            f"`{blk['e3_0_v11']['hit_at_1']:.4f} / {blk['e3_0_v11']['mrr']:.4f}` | "
            f"`{blk['e2_v12']['hit_at_1']:.4f} / {blk['e2_v12']['mrr']:.4f}` | "
            f"**`{blk['e3_1_v12']['hit_at_1']:.4f} / {blk['e3_1_v12']['mrr']:.4f}`** | "
            f"**{blk['ab_2way_e3_1']['balanced_accuracy_2way']:.4f}** |"
        )

    # Also show Sensor_Only_59ch per-region breakdown for E3.1
    lines.extend(
        [
            "",
            "#### `Sensor_Only_59ch`（纯热工工艺测点，剔除全部 11 个辐射/剂量/活度通道）分源区表现（`E3.1`, `test_178`）",
            "",
            "| 真实源区域 | 样本数 | `Hit@1` | `Hit@3` | `Hit@5` | `MRR` | 抢占 Top-1 的区域 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for reg, info in sp["Sensor_Only_59ch"]["e3_1_v12"]["per_region"].items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        lines.append(
            f"| `{reg}` | {info['n']} | **{info['hit_at_1']:.4f}** | {info['hit_at_3']:.4f} | "
            f"{info['hit_at_5']:.4f} | {info['mrr']:.4f} | {conf} |"
        )

    lines.extend(
        [
            "",
            "### C.2 CCPG Fig. 6 风格操纵员可审查案例证据链卡片（7 源区代表性测试案例）",
            "",
            "| 案例 (`类别 / 严重度`) | 真源区 | 排位演变 (`E1.1 → E2 → E3.0 → E3.1`) | `E3.1` Top-3 候选 | 首跳时刻 / 首批规模 | 激活物理因果证据边 (Top-3) |",
            "| --- | --- | :---: | --- | :---: | --- |",
        ]
    )
    for card in m6["case_evidence_cards"]:
        rp = card["rank_progression"]
        top3_s = " > ".join(f"`{x}`" for x in card["e3_1_top3_regions"])
        edges_s = ", ".join(f"`{e}`" for e in str(card["graph_edges_fired"]).split("|")[:3] if e) or "无释放边触发"
        lines.append(
            f"| `{card['trajectory_id']}` (`{card['accident_class']}` {card['severity_pct']}%) | `{card['true_region']}` | "
            f"`{rp['e1_1']} → {rp['e2']} → {rp['e3_0']} → {rp['e3_1']}` | {top3_s} | "
            f"`{card['first_breach_time_s']} s` ({card['first_breach_batch_size']}/18) | {edges_s} |"
        )

    out_md = STAGE2_OUTPUTS_DIR / "e3_1_ccpg_report.md"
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

    # Build CCPG Table A1/A4 radiation-decoupled v1.2-ccpg graph & mapping
    r2c_v12, graph_v12 = build_ccpg_decoupled_assets(
        regions, allowed_channels, r2c_v11, assets["graph"]  # type: ignore[arg-type]
    )

    dev_samples = [s for s in samples if s["split"] == "dev"]
    test_samples = [s for s in samples if s["split"] == "test"]

    # Freeze E3.0 config on dev_180 (same as run_e3.py) and E3.1 config strictly on dev_180
    _, cfg_v11 = audit_dev_graph_configs(dev_samples, regions, allowed_channels, channels_meta, r2c_v11, graph_v11)
    dev_audit_v12, cfg_v12 = audit_dev_graph_configs(
        dev_samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12
    )

    results: dict[str, object] = {
        "variant": "E3.1_CCPG_Aligned_KnownGraph",
        "protocol_version": STAGE2_PROTOCOL_VERSION,
        "paper_reference": "Sun et al. (Applied Sciences 2026, 16, 5930, CCPG)",
        "decoupled_channel_moves": CCPG_DECOUPLED_MOVES,
        "extra_release_rad_edges": CCPG_EXTRA_REL_EDGES,
        "frozen_e3_0_config": cfg_v11,
        "frozen_e3_1_config": cfg_v12,
        "dev_audit_v12_main6pt": dev_audit_v12,
        "n_candidate_regions": len(regions),
        "n_allowed_channels": len(allowed_channels),
        "forbidden_channels_in_input": 0,
    }

    for win_name, n_pts in [("main_6pt", MAIN_WINDOW_POINTS), ("early_3pt", EARLY_WINDOW_POINTS)]:
        preds_e1_1 = run_e1_1_on_samples(samples, regions, allowed_channels, channels_meta, r2c_v11, n_pts)
        preds_e2_11 = run_e2_on_samples(
            samples, regions, allowed_channels, channels_meta, r2c_v11, n_pts, tau=E3_FROZEN_TAU, arb_mode="onset_step_dev"
        )
        preds_e3_0 = run_e3_on_samples(
            samples, regions, allowed_channels, channels_meta, r2c_v11, graph_v11, n_pts, cfg_v11, tau=E3_FROZEN_TAU
        )
        preds_e2_12 = run_e2_on_samples(
            samples, regions, allowed_channels, channels_meta, r2c_v12, n_pts, tau=E3_FROZEN_TAU, arb_mode="onset_step_dev"
        )
        preds_e3_1 = run_e3_on_samples(
            samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, n_pts, cfg_v12, tau=E3_FROZEN_TAU
        )

        pred_dir = STAGE2_OUTPUTS_DIR / "predictions" / "e3_1" / win_name
        all_m = save_and_verify_predictions(pred_dir / "all_891.csv", preds_e3_1, extra_fields=E3_EXTRA_FIELDS)

        t_e1_1 = [p for p in preds_e1_1 if p["split"] == "test"]
        t_e2_11 = [p for p in preds_e2_11 if p["split"] == "test"]
        t_e3_0 = [p for p in preds_e3_0 if p["split"] == "test"]
        t_e2_12 = [p for p in preds_e2_12 if p["split"] == "test"]
        t_e3_1 = [p for p in preds_e3_1 if p["split"] == "test"]
        test_m = save_and_verify_predictions(pred_dir / "test_178.csv", t_e3_1, extra_fields=E3_EXTRA_FIELDS)

        slice_defs = {
            "test_178": t_e3_1,
            "independent_unseen_test_136": [p for p in preds_e3_1 if p["eval_role"] == "independent_unseen_test"],
            "stage1_regression_test_42": [p for p in preds_e3_1 if p["eval_role"] == "stage1_regression_test"],
            "dev_180": [p for p in preds_e3_1 if p["split"] == "dev"],
            "all_891_reference": preds_e3_1,
        }
        e3_1_slices: dict[str, object] = {}
        for skey, spreds in slice_defs.items():
            m = test_m if skey == "test_178" else (all_m if skey == "all_891_reference" else compute_ranking_metrics(spreds))
            e3_1_slices[skey] = {"metrics": m, "bootstrap_ci95": cluster_bootstrap_ci(spreds)}

        win_blk: dict[str, object] = {
            "window_points": n_pts,
            "stage1_ab_2way_e3_1": compute_ab_2way_regression(preds_e3_1),
            "e3_1_slices": e3_1_slices,
            "e3_0_per_region_test178": compute_ranking_metrics(t_e3_0)["per_region"],
            "decomposition_e3_1_test178": decompose_from_preds(t_e3_1, REGION_K_LIST),
            "paired_e3_0_minus_e2_v11": paired_cluster_bootstrap_diff(t_e3_0, t_e2_11),
            "paired_e2_v12_minus_e2_v11": paired_cluster_bootstrap_diff(t_e2_12, t_e2_11),
            "paired_e3_1_minus_e2_v12": paired_cluster_bootstrap_diff(t_e3_1, t_e2_12),
            "paired_e3_1_minus_e3_0": paired_cluster_bootstrap_diff(t_e3_1, t_e3_0),
            "paired_e3_1_minus_e1_1": paired_cluster_bootstrap_diff(t_e3_1, t_e1_1),
            "mcnemar_e3_0_vs_e2_v11": exact_mcnemar_test(t_e3_0, t_e2_11),
            "mcnemar_e2_v12_vs_e2_v11": exact_mcnemar_test(t_e2_12, t_e2_11),
            "mcnemar_e3_1_vs_e2_v12": exact_mcnemar_test(t_e3_1, t_e2_12),
            "mcnemar_e3_1_vs_e3_0": exact_mcnemar_test(t_e3_1, t_e3_0),
            "mcnemar_e3_1_vs_e1_1": exact_mcnemar_test(t_e3_1, t_e1_1),
            "stress_protocols_test178": run_feature_restricted_stress_protocols(
                test_samples, regions, allowed_channels, channels_meta,
                r2c_v11, r2c_v12, graph_v11, graph_v12, cfg_v11, cfg_v12, n_pts,
            ),
        }

        if win_name == "main_6pt":
            win_blk["topo_sensitivity_e3_0_test178"] = run_topology_sensitivity_controls(
                test_samples, regions, allowed_channels, channels_meta, r2c_v11, graph_v11, cfg_v11, t_e3_0, n_pts
            )
            win_blk["topo_sensitivity_e3_1_test178"] = run_topology_sensitivity_controls(
                test_samples, regions, allowed_channels, channels_meta, r2c_v12, graph_v12, cfg_v12, t_e3_1, n_pts
            )
            win_blk["case_evidence_cards"] = build_case_evidence_cards(t_e1_1, t_e2_11, t_e3_0, t_e3_1)

        results[win_name] = win_blk

    out_json = STAGE2_OUTPUTS_DIR / "e3_1_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_e3_1_report(results)

    print(f"[OK] E3.1 (CCPG A+B+C) completed & verified on disk. Frozen v1.2 config: {cfg_v12['id']}")
    m6 = results["main_6pt"]  # type: ignore[index]
    print("\n=== Experiment A: Topology Sensitivity (test_178, main_6pt) ===")
    for lbl, tk in [("E3.0 (v1.1)", "topo_sensitivity_e3_0_test178"), ("E3.1 (v1.2-ccpg)", "topo_sensitivity_e3_1_test178")]:
        ts = m6[tk]
        print(
            f"  {lbl:17s} | Phys H@1={ts['physical_graph']['hit_at_1']:.4f} MRR={ts['physical_graph']['mrr']:.4f} | "
            f"Rev H@1={ts['reversed_edge_graph']['hit_at_1']:.4f} (McNemar p={fmt_p(ts['reversed_edge_graph']['exact_mcnemar_phys_vs_rev']['exact_mcnemar_p'])}) | "
            f"Iso100={ts['isomorphic_node_permuted_100']['hit_at_1']['mean']:.4f}+/-{ts['isomorphic_node_permuted_100']['hit_at_1']['std']:.4f} "
            f"(>=Phys: {ts['isomorphic_node_permuted_100']['seeds_ge_physical_hit1']}/100) | "
            f"Rand100={ts['random_directed_100']['hit_at_1']['mean']:.4f}+/-{ts['random_directed_100']['hit_at_1']['std']:.4f} "
            f"(>=Phys: {ts['random_directed_100']['seeds_ge_physical_hit1']}/100)"
        )

    print("\n=== Experiment B: Decoupling vs Known-Graph Paired Diffs (test_178, main_6pt) ===")
    for lbl, pk, mk in [
        ("E2(v1.2) - E2(v1.1)", "paired_e2_v12_minus_e2_v11", "mcnemar_e2_v12_vs_e2_v11"),
        ("E3.1 - E2(v1.2)    ", "paired_e3_1_minus_e2_v12", "mcnemar_e3_1_vs_e2_v12"),
        ("E3.1 - E3.0        ", "paired_e3_1_minus_e3_0", "mcnemar_e3_1_vs_e3_0"),
        ("E3.1 - E1.1        ", "paired_e3_1_minus_e1_1", "mcnemar_e3_1_vs_e1_1"),
    ]:
        d = m6[pk]
        mc = m6[mk]
        print(
            f"  {lbl} | dH@1={d['hit_at_1_diff']:+.4f} {d['hit_at_1_ci95']} | dH@3={d['hit_at_3_diff']:+.4f} | "
            f"dMRR={d['mrr_diff']:+.4f} | disc={mc['a_wrong_b_right']}/{mc['a_right_b_wrong']} p={fmt_p(mc['exact_mcnemar_p'])}"
        )
    print("\n=== Experiment B: E3.1 Main Metrics (main_6pt) ===")
    for skey in ("test_178", "independent_unseen_test_136", "stage1_regression_test_42", "dev_180"):
        sl = m6["e3_1_slices"][skey]
        mm = sl["metrics"]
        print(
            f"  {skey:28s} | H@1={mm['hit_at_1']:.4f} {sl['bootstrap_ci95']['hit_at_1_ci95']} | "
            f"H@3={mm['hit_at_3']:.4f} | H@5={mm['hit_at_5']:.4f} | MRR={mm['mrr']:.4f} | MacroH1={mm['macro_hit_at_1']:.4f}"
        )
    print("\n=== Experiment B: E3.1 Per-Region (test_178, main_6pt) ===")
    for reg, info in m6["e3_1_slices"]["test_178"]["metrics"]["per_region"].items():
        print(
            f"  {reg:10s} (N={info['n']:2d}) | H@1={info['hit_at_1']:.4f} | H@3={info['hit_at_3']:.4f} | "
            f"H@5={info['hit_at_5']:.4f} | MRR={info['mrr']:.4f} | MeanRk={info['mean_rank']:5.2f} | Conf={info['top_confused_regions']}"
        )

    print("\n=== Experiment C: Feature-Restricted Stress Protocols (test_178, main_6pt) ===")
    for pname in ("Full_70ch", "No_Dose_68ch", "Sensor_Only_59ch"):
        blk = m6["stress_protocols_test178"][pname]
        print(
            f"  {pname:18s} ({blk['n_channels']:2d}ch) | E1.1={blk['e1_1_v11']['hit_at_1']:.4f} | "
            f"E2(v1.1)={blk['e2_v11']['hit_at_1']:.4f} | E3.0={blk['e3_0_v11']['hit_at_1']:.4f} | "
            f"E2(v1.2)={blk['e2_v12']['hit_at_1']:.4f} | E3.1={blk['e3_1_v12']['hit_at_1']:.4f} (MRR={blk['e3_1_v12']['mrr']:.4f}, H@3={blk['e3_1_v12']['hit_at_3']:.4f})"
        )


if __name__ == "__main__":
    main()
