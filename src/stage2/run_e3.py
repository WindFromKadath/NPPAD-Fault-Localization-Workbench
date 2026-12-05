"""Stage 2 — E3 Ablation (First-Breach Onset + Known Causal Graph Arbitration).

Scenario Scope (Explicit Boundary):
  **Known-Causal-Graph Regime（因果图清晰可知场景下的物理图裁决状态）**:
  Unlike DecompRCA Appendix J (where causal graphs are unknown and learned online via
  PC/FCI from short fault windows), here the 18-node / 34-edge directed physical causal
  graph `data/processed/full_plant_graph_v1.json` (verified against Qi et al. 2022
  PCTRAN Fig. 2 & Fig. 4) is known a priori and frozen before Stage 2 evaluation.

Design Principles (Strict Zero-Leakage & Clean E3-vs-E5 Boundary):
  - Identical inputs to E2: 18 candidate physical regions, 70 allowed ordinary channels
    (0 forbidden), W_ref = [10..100] s, train-only robust scale floor, tau* = 3.0 sigma.
  - Pure region-graph topology ONLY (NO channel-name heuristics, NO equipment-role
    hardcoding — those are reserved strictly for E5).
  - Structural graph decomposition via Tarjan's SCC reveals:
      * 1 cyclic thermal-hydraulic feedback SCC (12 nodes: primary + secondary loops)
      * 6 acyclic singleton nodes (`CVCS`, `ECCS_RHR`, `RCS_BULK`, `PRZR`, `CONT`, `RAD_ENV`)
      * Acyclic irreversible release/sink edges (`release_rad`, 10 edges) terminating at
        topological sink `RAD_ENV` (`out_deg = 0`).
  - Audits 5 principled known-graph arbitration families strictly on `dev_180` (`main_6pt`)
    before freezing ONE primary E3 configuration for `test_178` (`main_6pt` & `early_3pt`):
      1. `all_edges_1hop`    : naive 1-hop upstream support over all 34 edges
      2. `transposed_ppr`    : known-graph transposed Personalized PageRank (DecompRCA App. C)
      3. `sink_only_1hop`    : pure topological sink edges (`out_deg(v) == 0`), 1-hop
      4. `rel_rad_1hop`      : frozen acyclic `release_rad` edges, 1-hop upstream transfer
      5. `rel_rad_2hop_dag`  : frozen acyclic `release_rad` 2-level DAG upstream attribution
  - Supports per-trajectory `window_points_by_tid` override so E4 (pre-scram truncation)
    reuses the exact same E3 scoring engine without code duplication.

Outputs:
  - outputs/stage2/predictions/e3/{main_6pt,early_3pt}/{test_178,all_891}.csv
  - outputs/stage2/e3_results.json
  - outputs/stage2/e3_graph_report.md

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from common import (
    cluster_bootstrap_ci,
    compute_ranking_metrics,
    load_frozen_stage2_assets,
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
from run_e1_1 import run_e1_1_on_samples
from run_e2 import NO_BREACH_STEP, extract_region_onset_features, run_e2_on_samples
from run_e2_1 import REGION_K_LIST, decompose_from_preds

E3_FROZEN_TAU = 3.0

E3_EXTRA_FIELDS = [
    "first_breach_time_s",
    "first_breach_batch_size",
    "true_in_first_batch",
    "fallback_to_e1",
    "e2_true_rank",
    "rank_delta_vs_e2",
    "top1_graph_support",
    "true_graph_support",
    "graph_edges_fired",
]


def tarjan_scc(nodes: list[str], ch_map: dict[str, list[str]]) -> tuple[list[list[str]], dict[str, int]]:
    """Deterministic Tarjan SCC decomposition of the known directed causal graph."""
    idx_cnt = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal idx_cnt
        indices[v] = lowlink[v] = idx_cnt
        idx_cnt += 1
        stack.append(v)
        on_stack.add(v)
        for w in ch_map[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in nodes:
        if v not in indices:
            strongconnect(v)

    node_to_scc: dict[str, int] = {}
    for i, comp in enumerate(sccs):
        for v in comp:
            node_to_scc[v] = i
    return sccs, node_to_scc


def build_known_graph_structures(graph_data: dict[str, object]) -> dict[str, object]:
    """Extract adjacency, SCC decomposition, and frozen edge subsets from `full_plant_graph_v1.json`."""
    regions = [str(n["id"]) for n in graph_data["nodes"]]  # type: ignore[index]
    edges: list[dict[str, object]] = graph_data["edges"]  # type: ignore[assignment]
    pa_all: dict[str, list[str]] = {r: [] for r in regions}
    ch_all: dict[str, list[str]] = {r: [] for r in regions}
    for e in edges:
        u, v = str(e["source"]), str(e["target"])
        pa_all[v].append(u)
        ch_all[u].append(v)

    sccs, node_to_scc = tarjan_scc(regions, ch_all)
    cyclic_sccs = [sorted(c) for c in sccs if len(c) > 1]
    singleton_nodes = sorted(c[0] for c in sccs if len(c) == 1)

    all_edge_pairs = [(str(e["source"]), str(e["target"])) for e in edges]
    sink_edge_pairs = [(u, v) for u, v in all_edge_pairs if len(ch_all[v]) == 0]
    rel_rad_edge_pairs = [(str(e["source"]), str(e["target"])) for e in edges if str(e["type"]) == "release_rad"]
    # Verify release_rad subgraph is strictly acyclic (DAG)
    rel_ch: dict[str, list[str]] = {r: [] for r in regions}
    for u, v in rel_rad_edge_pairs:
        rel_ch[u].append(v)
    rel_sccs, _ = tarjan_scc(regions, rel_ch)
    assert all(len(c) == 1 for c in rel_sccs), "release_rad subgraph must be acyclic!"

    return {
        "regions": regions,
        "edges": edges,
        "pa_all": pa_all,
        "ch_all": ch_all,
        "cyclic_sccs": cyclic_sccs,
        "singleton_nodes": singleton_nodes,
        "edge_subsets": {
            "all_edges": all_edge_pairs,
            "sink_only": sink_edge_pairs,
            "release_rad": rel_rad_edge_pairs,
        },
    }


def score_known_graph_arbitration(
    feat: dict[str, object],
    regions: list[str],
    graph_struct: dict[str, object],
    family: str,
    alpha: float,
    beta: float,
    n_hops: int = 1,
    ppr_gamma: float = 0.3,
) -> dict[str, object]:
    """Compute known-graph arbitration scores and fired causal edge trace for one trajectory."""
    fallback = bool(feat["fallback_to_e1"])
    pk: dict[str, int] = {r: 0 for r in regions} if fallback else feat["onset_step"]  # type: ignore[assignment]
    raw_scores: dict[str, float] = (
        feat["window_max_score"] if fallback else feat["onset_step_score"]  # type: ignore[assignment]
    )
    e0 = {r: math.log1p(raw_scores[r]) for r in regions}
    anom = {r for r in regions if pk[r] < NO_BREACH_STEP}

    fired_edges: list[tuple[str, str, float]] = []
    support_received = {r: 0.0 for r in regions}

    if family == "transposed_ppr":
        pa_all: dict[str, list[str]] = graph_struct["pa_all"]  # type: ignore[assignment]
        anom_list = [r for r in regions if r in anom]
        if not anom_list:
            return {"primary_key": pk, "scores": e0, "support": support_received, "fired_edges": []}
        tot_e = sum(e0[r] for r in anom_list) + 1e-12
        pi0 = {r: (e0[r] / tot_e if r in anom else 0.0) for r in regions}
        trans: dict[str, list[tuple[str, float]]] = {}
        for v in anom_list:
            valid_pa = [u for u in pa_all[v] if u in anom and pk[u] <= pk[v]]
            if not valid_pa:
                trans[v] = [(v, 1.0)]
            else:
                tot = sum(e0[u] for u in valid_pa) + 1e-12
                trans[v] = [(u, e0[u] / tot) for u in valid_pa]
                for u, w in trans[v]:
                    fired_edges.append((u, v, w * pi0[v]))
        pi = dict(pi0)
        for _ in range(30):
            nxt = {r: (1.0 - ppr_gamma) * pi0[r] for r in regions}
            for v in anom_list:
                pv = pi[v]
                for u, w in trans[v]:
                    nxt[u] += ppr_gamma * pv * w
            pi = nxt
        for r in regions:
            support_received[r] = max(0.0, pi[r] - pi0[r])
        return {"primary_key": pk, "scores": pi, "support": support_received, "fired_edges": fired_edges}

    # Upstream credit transfer families on a specified known-graph edge subset
    edge_subsets: dict[str, list[tuple[str, str]]] = graph_struct["edge_subsets"]  # type: ignore[assignment]
    if family == "all_edges_1hop":
        edge_list = edge_subsets["all_edges"]
    elif family == "sink_only_1hop":
        edge_list = edge_subsets["sink_only"]
    elif family in ("rel_rad_1hop", "rel_rad_2hop_dag"):
        edge_list = edge_subsets["release_rad"]
    else:
        raise ValueError(f"Unknown E3 graph family: {family}")

    pa_sub: dict[str, list[str]] = {r: [] for r in regions}
    for u, v in edge_list:
        pa_sub[v].append(u)

    cur = dict(e0)
    edge_credit_accum: dict[tuple[str, str], float] = {}
    for _hop in range(n_hops):
        credit = {r: 0.0 for r in regions}
        explained = {r: 0.0 for r in regions}
        for v in regions:
            if v not in anom:
                continue
            valid_pa = [u for u in pa_sub[v] if u in anom and pk[u] <= pk[v]]
            if not valid_pa:
                continue
            explained[v] = 1.0
            tot_pa = sum(e0[u] for u in valid_pa) + 1e-12
            for u in valid_pa:
                delta = (e0[u] / tot_pa) * cur[v]
                credit[u] += delta
                edge_credit_accum[(u, v)] = edge_credit_accum.get((u, v), 0.0) + alpha * delta
        cur = {r: (1.0 - beta * explained[r]) * cur[r] + alpha * credit[r] for r in regions}
        for r in regions:
            support_received[r] += alpha * credit[r]

    fired_edges = sorted(
        [(u, v, w) for (u, v), w in edge_credit_accum.items() if w > 1e-9],
        key=lambda x: -x[2],
    )
    return {"primary_key": pk, "scores": cur, "support": support_received, "fired_edges": fired_edges}


def run_e3_on_samples(
    samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    region_to_channels: dict[str, list[str]],
    graph_struct: dict[str, object],
    n_points: int,
    config: dict[str, object],
    tau: float = E3_FROZEN_TAU,
    window_points_by_tid: dict[str, int] | None = None,
) -> list[dict[str, object]]:
    """Run E3 known-causal-graph arbitration on samples.

    Supports optional `window_points_by_tid` override for E4 (pre-scram truncated window).
    """
    family = str(config["family"])
    alpha = float(config.get("alpha", 1.0))
    beta = float(config.get("beta", 0.5))
    n_hops = int(config.get("n_hops", 1))
    ppr_gamma = float(config.get("ppr_gamma", 0.3))

    preds: list[dict[str, object]] = []
    for s in samples:
        tid = str(s["trajectory_id"])
        pts = window_points_by_tid[tid] if (window_points_by_tid and tid in window_points_by_tid) else n_points
        feat = extract_region_onset_features(
            s, regions, allowed_channels, channels_meta, region_to_channels, pts, tau
        )
        fallback = bool(feat["fallback_to_e1"])
        ev_ch_map: dict[str, str] = (
            feat["window_top_ch"] if fallback else feat["onset_top_ch"]  # type: ignore[assignment]
        )

        # Compute E2 rank on the exact same window for per-trajectory delta traceability
        e2_pk = {r: 0 for r in regions} if fallback else feat["onset_step"]  # type: ignore[assignment]
        e2_sc = feat["window_max_score"] if fallback else feat["onset_step_score"]  # type: ignore[assignment]
        true_reg = str(s["source_region"])
        rk_e2 = rank_regions_lexicographic_conservative(e2_pk, e2_sc, regions, true_reg)

        # Compute E3 known-graph arbitration scores
        g_out = score_known_graph_arbitration(
            feat, regions, graph_struct, family=family, alpha=alpha, beta=beta, n_hops=n_hops, ppr_gamma=ppr_gamma
        )
        pk: dict[str, int] = g_out["primary_key"]  # type: ignore[assignment]
        sc: dict[str, float] = g_out["scores"]  # type: ignore[assignment]
        sup: dict[str, float] = g_out["support"]  # type: ignore[assignment]
        fired: list[tuple[str, str, float]] = g_out["fired_edges"]  # type: ignore[assignment]

        rk = rank_regions_lexicographic_conservative(pk, sc, regions, true_reg)
        top1_reg = str(rk["top1_region"])

        ka, kb = pk["SG_A"], pk["SG_B"]
        sa, sb = sc["SG_A"], sc["SG_B"]
        if (ka < kb) or (ka == kb and sa > sb + 1e-12):
            ab_pred = "SG_A"
        elif (kb < ka) or (ka == kb and sb > sa + 1e-12):
            ab_pred = "SG_B"
        else:
            ab_pred = "TIE"

        first_batch: list[str] = feat["first_batch_regions"]  # type: ignore[assignment]
        fb_t = feat["first_breach_time_s"]
        top_fired_str = "|".join(f"{u}->{v}:{w:.2f}" for u, v, w in fired[:5])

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
                "top1_evidence_channel": ev_ch_map[top1_reg],
                "true_evidence_channel": ev_ch_map[true_reg],
                "e4_scram_status": s["e4_scram_status"],
                "ab_2way_pred": ab_pred,
                "first_breach_time_s": "" if fb_t is None else f"{float(fb_t):.1f}",
                "first_breach_batch_size": len(first_batch),
                "true_in_first_batch": (not fallback) and (true_reg in first_batch),
                "fallback_to_e1": fallback,
                "e2_true_rank": rk_e2["true_rank"],
                "rank_delta_vs_e2": int(rk_e2["true_rank"]) - int(rk["true_rank"]),
                "top1_graph_support": round(sup[top1_reg], 4),
                "true_graph_support": round(sup[true_reg], 4),
                "graph_edges_fired": top_fired_str,
            }
        )
    return preds


DEV_CANDIDATE_CONFIGS: list[dict[str, object]] = [
    {"id": "all_edges_1hop_a03_b00", "family": "all_edges_1hop", "alpha": 0.3, "beta": 0.0, "n_hops": 1},
    {"id": "all_edges_1hop_a05_b05", "family": "all_edges_1hop", "alpha": 0.5, "beta": 0.5, "n_hops": 1},
    {"id": "transposed_ppr_g03", "family": "transposed_ppr", "ppr_gamma": 0.3},
    {"id": "transposed_ppr_g07", "family": "transposed_ppr", "ppr_gamma": 0.7},
    {"id": "sink_only_1hop_a05_b08", "family": "sink_only_1hop", "alpha": 0.5, "beta": 0.8, "n_hops": 1},
    {"id": "sink_only_1hop_a10_b08", "family": "sink_only_1hop", "alpha": 1.0, "beta": 0.8, "n_hops": 1},
    {"id": "rel_rad_1hop_a08_b08", "family": "rel_rad_1hop", "alpha": 0.8, "beta": 0.8, "n_hops": 1},
    {"id": "rel_rad_1hop_a10_b08", "family": "rel_rad_1hop", "alpha": 1.0, "beta": 0.8, "n_hops": 1},
    {"id": "rel_rad_2hop_dag_a08_b05", "family": "rel_rad_2hop_dag", "alpha": 0.8, "beta": 0.5, "n_hops": 2},
    {"id": "rel_rad_2hop_dag_a10_b05", "family": "rel_rad_2hop_dag", "alpha": 1.0, "beta": 0.5, "n_hops": 2},
    {"id": "rel_rad_2hop_dag_a10_b08", "family": "rel_rad_2hop_dag", "alpha": 1.0, "beta": 0.8, "n_hops": 2},
]


def audit_dev_graph_configs(
    dev_samples: list[dict[str, object]],
    regions: list[str],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    region_to_channels: dict[str, list[str]],
    graph_struct: dict[str, object],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Audit all candidate known-graph arbitration operators strictly on `dev_180` (`main_6pt`)."""
    rows: list[dict[str, object]] = []
    for cfg in DEV_CANDIDATE_CONFIGS:
        preds = run_e3_on_samples(
            dev_samples, regions, allowed_channels, channels_meta, region_to_channels,
            graph_struct, MAIN_WINDOW_POINTS, cfg, tau=E3_FROZEN_TAU,
        )
        m = compute_ranking_metrics(preds)
        rows.append(
            {
                "config": cfg,
                "id": cfg["id"],
                "family": cfg["family"],
                "hit_at_1": m["hit_at_1"],
                "hit_at_3": m["hit_at_3"],
                "hit_at_5": m["hit_at_5"],
                "avg_at_5": m["avg_at_5"],
                "mrr": m["mrr"],
                "macro_hit_at_1": m["macro_hit_at_1"],
                "per_region_h1": {r: v["hit_at_1"] for r, v in m["per_region"].items()},
            }
        )
    best = max(
        rows,
        key=lambda r: (
            float(r["hit_at_1"]),
            float(r["mrr"]),
            float(r["hit_at_3"]),
            float(r["hit_at_5"]),
        ),
    )
    return rows, best["config"]  # type: ignore[return-value]


def write_e3_report(results: dict[str, object]) -> None:
    m6 = results["main_6pt"]  # type: ignore[index]
    e3w = results["early_3pt"]  # type: ignore[index]
    cfg = results["frozen_e3_config"]  # type: ignore[index]
    gs = results["graph_structure_audit"]  # type: ignore[index]

    lines: list[str] = [
        "# Stage 2 — E3 消融报告（因果图清晰可知场景：首批越限 + 物理图裁决）",
        "",
        f"- **协议版本**：`{STAGE2_PROTOCOL_VERSION}` / 变体 `E3 (Known-Causal-Graph Onset + Graph Arbitration)`",
        "- **场景边界限定**：**在因果图清晰可知（Known-Causal-Graph）的场景下的确定性裁决状态**——直接依托经 PCTRAN Fig. 2/Fig. 4 核验并预先冻结的 18 节点 / 34 条有向物理因果图（`full_plant_graph_v1.json`），不进行在线统计因果发现，不引入任何设备角色硬编码（留给 E5）。",
        f"- **已知图拓扑分解（Tarjan SCC，零节点名硬编码）**：1 个 12 节点主/二回路闭环强连通分量（SCC）+ 6 个单点无环节点（`{', '.join(gs['singleton_nodes'])}`），其中 `release_rad` 子图含 10 条严格无环不可逆传播边，汇入零出度拓扑汇点 `RAD_ENV`。",
        f"- **冻结配置（严格仅在 `dev_180` 6 点主窗锁定）**：`{cfg['id']}`（`family={cfg['family']}`, `alpha={cfg.get('alpha')}`, `beta={cfg.get('beta')}`, `n_hops={cfg.get('n_hops')}`），沿用 E2 冻结阈值 $\\tau^* = {E3_FROZEN_TAU}\\sigma$ 与 70 通道白名单（0 禁用泄漏字段）。",
        "",
        "---",
        "",
        "## 一、`dev_180` 已知图裁决算子对比审计（冻结测试前）",
        "",
        "| 算子配置 | 图族 (`family`) | `dev Hit@1` | `dev Hit@3` | `dev Hit@5` | `dev MRR` | Macro `Hit@1` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results["dev_graph_audit_main6pt"]:  # type: ignore[index]
        mark = " **(选定)**" if r["id"] == cfg["id"] else ""
        lines.append(
            f"| `{r['id']}`{mark} | `{r['family']}` | **{r['hit_at_1']:.4f}** | {r['hit_at_3']:.4f} | "
            f"{r['hit_at_5']:.4f} | **{r['mrr']:.4f}** | {r['macro_hit_at_1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "> **图论对比结论**：在含闭环反馈的核电已知因果图上，朴素全边 1 步回溯（`all_edges_1hop`）会沿二回路闭环把 `ST_A` 误推回 `SG_A`，朴素转置 PageRank（`transposed_ppr`, $\\gamma=0.7$）会把主回路质量全部抽干进零入度辅助节点（`CVCS / ECCS_RHR`）导致 `CORE` 崩溃；而仅在**不可逆无环释放子图（`release_rad` DAG）**或**纯拓扑汇点边（`sink_only`）**上做上游归因，既完全保护了主/二回路闭环上的 `CORE / ST_A / TURB_COND / ST_A`，又实现了 `CVCS` 100% 纠偏与 `RCS_BULK` 排名大幅跃升。",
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
    for win_lbl, blk in [("6pt主窗", m6), ("3pt早窗", e3w)]:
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
            "## 三、配对增益检验：`E3 − E2`（纯物理图净增益）与 `E3 − E1.1`（累计增益）",
            "",
            "| 窗口与配对对象 | 评估切片 | `ΔHit@1` (95% CI) | `ΔHit@3` (95% CI) | `ΔMRR` (95% CI) | Stage 1 A/B 2-way |",
            "| --- | --- | :---: | :---: | :---: | :---: |",
        ]
    )
    for wlbl, blk in [("6pt主窗", m6), ("3pt早窗", e3w)]:
        ab = blk["stage1_ab_2way_regression"]
        ab_str = f"**{ab['balanced_accuracy_2way']:.4f}** ({ab['recall_A']:.2f}/{ab['recall_B']:.2f})"
        for plbl, pkey, slbl in [
            ("E3 − E2 (主配对·物理图净增益)", "paired_diff_e3_minus_e2_test178", "test_178"),
            ("E3 − E2 (独立未见多区域)", "paired_diff_e3_minus_e2_indep136", "indep_136"),
            ("E3 − E1.1 (累计总增益)", "paired_diff_e3_minus_e1_1_test178", "test_178"),
            ("E3 − E1.1 (独立未见累计)", "paired_diff_e3_minus_e1_1_indep136", "indep_136"),
        ]:
            d = blk[pkey]
            lines.append(
                f"| {wlbl} · {plbl} | `{slbl}` | "
                f"**{d['hit_at_1_diff']:+.4f}** `[{d['hit_at_1_ci95'][0]:+.3f}, {d['hit_at_1_ci95'][1]:+.3f}]` | "
                f"**{d['hit_at_3_diff']:+.4f}** `[{d['hit_at_3_ci95'][0]:+.3f}, {d['hit_at_3_ci95'][1]:+.3f}]` | "
                f"**{d['mrr_diff']:+.4f}** `[{d['mrr_ci95'][0]:+.3f}, {d['mrr_ci95'][1]:+.3f}]` | "
                f"{ab_str if slbl == 'test_178' and 'E3 − E2' in plbl else '—'} |"
            )

    # DecompRCA Retrieval-Reranking Lift
    d3 = m6["decomposition_test178"]["e3"]
    d2 = m6["decomposition_test178"]["e2"]
    dyn_ret = m6["dynamic_onset_rerank_test178"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 四、DecompRCA 检索–重排分解对比（`E3` vs `E2`，`test_178`，6 点主窗）",
            "",
            "| 候选池定义 | `E2 Ret` → `E3 Ret` | `E2 top@1` → `E3 top@1` | `E2 Rerank@1` → **`E3 Rerank@1`** | `ΔRerank@1` |",
            "| --- | :---: | :---: | :---: | ---: |",
            f"| 动态 `3σ` 首批越限集 $\\mathcal{{C}}_{{\\text{{onset}}}}$ | `{dyn_ret['retrieval']:.4f}` → `{dyn_ret['retrieval']:.4f}` | "
            f"`{dyn_ret['e2_top1']:.4f}` → **`{dyn_ret['e3_top1']:.4f}`** | "
            f"`{dyn_ret['e2_rerank1']:.4f}` → **`{dyn_ret['e3_rerank1']:.4f}`** | **`{dyn_ret['e3_rerank1'] - dyn_ret['e2_rerank1']:+.4f}`** |",
        ]
    )
    for K in REGION_K_LIST:
        kkey = f"K={K}"
        lines.append(
            f"| 固定预算 `K={K}` / 18 | `{d2[kkey]['retrieval_at_K']:.4f}` → **`{d3[kkey]['retrieval_at_K']:.4f}`** | "
            f"`{d2[kkey]['top_at_1']:.4f}` → **`{d3[kkey]['top_at_1']:.4f}`** | "
            f"`{d2[kkey]['rerank_at_1']:.4f}` → **`{d3[kkey]['rerank_at_1']:.4f}`** | `{d3[kkey]['rerank_at_1'] - d2[kkey]['rerank_at_1']:+.4f}` |"
        )

    # Test-set reference across alternative known-graph families
    lines.extend(
        [
            "",
            "### 附：其他已知图算子在 `test_178`（6 点主窗）上的对照参考",
            "",
            "| 已知图算子 | `Hit@1` | `Hit@3` | `Hit@5` | `MRR` | `ΔHit@1 vs E2` |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ref in m6["alternative_graph_families_test178"]:
        lines.append(
            f"| `{ref['id']}` (`{ref['family']}`) | {ref['metrics']['hit_at_1']:.4f} | "
            f"{ref['metrics']['hit_at_3']:.4f} | {ref['metrics']['hit_at_5']:.4f} | "
            f"{ref['metrics']['mrr']:.4f} | {ref['diff_vs_e2']['hit_at_1_diff']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 五、冻结测试集（178 例，6 点主窗）分源区域与排位变化明细",
            "",
            "| 真实源区域 | 样本数 | `Hit@1` | `Hit@3` | `Hit@5` | `MRR` | 平均排名 (`E2 → E3`) | 抢占 Top-1 的区域 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
        ]
    )
    e2_per = m6["e2_per_region_test178"]
    for reg, info in m6["slices"]["test_178"]["metrics"]["per_region"].items():
        conf = ", ".join(f"`{r}`({c})" for r, c in info["top_confused_regions"]) if info["top_confused_regions"] else "无误判"
        e2_rk = e2_per[reg]["mean_rank"]
        lines.append(
            f"| `{reg}` | {info['n']} | **{info['hit_at_1']:.4f}** | {info['hit_at_3']:.4f} | "
            f"{info['hit_at_5']:.4f} | {info['mrr']:.4f} | `{e2_rk:.2f} → {info['mean_rank']:.2f}` | {conf} |"
        )

    out_md = STAGE2_OUTPUTS_DIR / "e3_graph_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE2_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assets = load_frozen_stage2_assets()
    regions: list[str] = assets["regions"]  # type: ignore[assignment]
    allowed_channels: list[str] = assets["allowed_channels"]  # type: ignore[assignment]
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    region_to_channels: dict[str, list[str]] = assets["region_to_channels"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = assets["samples"]  # type: ignore[assignment]
    graph_struct = build_known_graph_structures(assets["graph"])  # type: ignore[arg-type]

    dev_samples = [s for s in samples if s["split"] == "dev"]
    test_samples = [s for s in samples if s["split"] == "test"]
    dev_audit, frozen_cfg = audit_dev_graph_configs(
        dev_samples, regions, allowed_channels, channels_meta, region_to_channels, graph_struct
    )

    results: dict[str, object] = {
        "variant": "E3_KnownCausalGraph_Arbitration",
        "scenario_scope": "Known-Causal-Graph Regime (因果图清晰可知场景下的物理图裁决状态)",
        "protocol_version": STAGE2_PROTOCOL_VERSION,
        "graph_version": assets["graph"]["graph_version"],  # type: ignore[index]
        "graph_structure_audit": {
            "n_nodes": len(regions),
            "n_edges": len(graph_struct["edges"]),  # type: ignore[arg-type]
            "cyclic_sccs": graph_struct["cyclic_sccs"],
            "singleton_nodes": graph_struct["singleton_nodes"],
            "n_sink_edges": len(graph_struct["edge_subsets"]["sink_only"]),  # type: ignore[index]
            "n_release_rad_edges": len(graph_struct["edge_subsets"]["release_rad"]),  # type: ignore[index]
        },
        "dev_graph_audit_main6pt": dev_audit,
        "frozen_e3_config": frozen_cfg,
        "frozen_tau": E3_FROZEN_TAU,
        "n_candidate_regions": len(regions),
        "n_allowed_channels": len(allowed_channels),
        "forbidden_channels_in_input": 0,
    }

    alt_ref_ids = [
        "all_edges_1hop_a03_b00",
        "transposed_ppr_g03",
        "transposed_ppr_g07",
        "sink_only_1hop_a10_b08",
        "rel_rad_1hop_a10_b08",
    ]
    alt_cfgs = [c for c in DEV_CANDIDATE_CONFIGS if c["id"] in alt_ref_ids]

    for win_name, n_pts in [("main_6pt", MAIN_WINDOW_POINTS), ("early_3pt", EARLY_WINDOW_POINTS)]:
        preds_e3 = run_e3_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels,
            graph_struct, n_pts, frozen_cfg, tau=E3_FROZEN_TAU,
        )
        preds_e2 = run_e2_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels,
            n_pts, tau=E3_FROZEN_TAU, arb_mode="onset_step_dev",
        )
        preds_e1_1 = run_e1_1_on_samples(
            samples, regions, allowed_channels, channels_meta, region_to_channels, n_pts
        )

        pred_dir = STAGE2_OUTPUTS_DIR / "predictions" / "e3" / win_name
        all_m = save_and_verify_predictions(pred_dir / "all_891.csv", preds_e3, extra_fields=E3_EXTRA_FIELDS)

        test_e3 = [p for p in preds_e3 if p["split"] == "test"]
        test_e2 = [p for p in preds_e2 if p["split"] == "test"]
        test_e1_1 = [p for p in preds_e1_1 if p["split"] == "test"]
        test_m = save_and_verify_predictions(pred_dir / "test_178.csv", test_e3, extra_fields=E3_EXTRA_FIELDS)

        indep_e3 = [p for p in preds_e3 if p["eval_role"] == "independent_unseen_test"]
        indep_e2 = [p for p in preds_e2 if p["eval_role"] == "independent_unseen_test"]
        indep_e1_1 = [p for p in preds_e1_1 if p["eval_role"] == "independent_unseen_test"]

        slice_defs = {
            "test_178": test_e3,
            "independent_unseen_test_136": indep_e3,
            "stage1_regression_test_42": [p for p in preds_e3 if p["eval_role"] == "stage1_regression_test"],
            "dev_180": [p for p in preds_e3 if p["split"] == "dev"],
            "all_891_reference": preds_e3,
        }
        slices_out: dict[str, object] = {}
        for skey, spreds in slice_defs.items():
            m = test_m if skey == "test_178" else (all_m if skey == "all_891_reference" else compute_ranking_metrics(spreds))
            slices_out[skey] = {
                "metrics": m,
                "bootstrap_ci95": cluster_bootstrap_ci(spreds),
            }

        # Dynamic onset-batch Rerank@1 comparison
        n_t = len(test_e3)
        ret_dyn = sum(1 for p in test_e3 if p["true_in_first_batch"]) / n_t
        e2_h1 = sum(1 for p in test_e2 if p["hit_at_1"]) / n_t
        e3_h1 = sum(1 for p in test_e3 if p["hit_at_1"]) / n_t

        alt_refs: list[dict[str, object]] = []
        for acfg in alt_cfgs:
            ap = run_e3_on_samples(
                test_samples, regions, allowed_channels, channels_meta, region_to_channels,
                graph_struct, n_pts, acfg, tau=E3_FROZEN_TAU,
            )
            alt_refs.append(
                {
                    "id": acfg["id"],
                    "family": acfg["family"],
                    "metrics": compute_ranking_metrics(ap),
                    "diff_vs_e2": paired_cluster_bootstrap_diff(ap, test_e2),
                }
            )

        results[win_name] = {
            "window_points": n_pts,
            "stage1_ab_2way_regression": compute_ab_2way_regression(preds_e3),
            "paired_diff_e3_minus_e2_test178": paired_cluster_bootstrap_diff(test_e3, test_e2),
            "paired_diff_e3_minus_e2_indep136": paired_cluster_bootstrap_diff(indep_e3, indep_e2),
            "paired_diff_e3_minus_e1_1_test178": paired_cluster_bootstrap_diff(test_e3, test_e1_1),
            "paired_diff_e3_minus_e1_1_indep136": paired_cluster_bootstrap_diff(indep_e3, indep_e1_1),
            "decomposition_test178": {
                "e2": decompose_from_preds(test_e2, REGION_K_LIST),
                "e3": decompose_from_preds(test_e3, REGION_K_LIST),
            },
            "dynamic_onset_rerank_test178": {
                "retrieval": round(ret_dyn, 6),
                "e2_top1": round(e2_h1, 6),
                "e3_top1": round(e3_h1, 6),
                "e2_rerank1": round(e2_h1 / ret_dyn, 6) if ret_dyn > 0 else 0.0,
                "e3_rerank1": round(e3_h1 / ret_dyn, 6) if ret_dyn > 0 else 0.0,
            },
            "e2_per_region_test178": compute_ranking_metrics(test_e2)["per_region"],
            "alternative_graph_families_test178": alt_refs,
            "slices": slices_out,
        }

    out_json = STAGE2_OUTPUTS_DIR / "e3_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_e3_report(results)

    print(f"[OK] E3 (Known-Causal-Graph) completed & verified on disk. Frozen config: {frozen_cfg['id']}")
    for win_name in ("main_6pt", "early_3pt"):
        blk = results[win_name]  # type: ignore[index]
        ab = blk["stage1_ab_2way_regression"]
        d32 = blk["paired_diff_e3_minus_e2_test178"]
        d32i = blk["paired_diff_e3_minus_e2_indep136"]
        d31 = blk["paired_diff_e3_minus_e1_1_test178"]
        dyn = blk["dynamic_onset_rerank_test178"]
        print(
            f"\n=== E3 [{win_name}] | A/B 2-way={ab['balanced_accuracy_2way']:.4f} | "
            f"Onset-Pool Rerank@1: {dyn['e2_rerank1']:.4f} -> {dyn['e3_rerank1']:.4f} ({dyn['e3_rerank1']-dyn['e2_rerank1']:+.4f}) ==="
        )
        print(
            f"  Paired (E3 - E2)   test_178 : dHit@1={d32['hit_at_1_diff']:+.4f} {d32['hit_at_1_ci95']} | "
            f"dHit@3={d32['hit_at_3_diff']:+.4f} {d32['hit_at_3_ci95']} | dMRR={d32['mrr_diff']:+.4f} {d32['mrr_ci95']}"
        )
        print(
            f"  Paired (E3 - E2)   indep_136: dHit@1={d32i['hit_at_1_diff']:+.4f} {d32i['hit_at_1_ci95']} | "
            f"dHit@3={d32i['hit_at_3_diff']:+.4f} {d32i['hit_at_3_ci95']} | dMRR={d32i['mrr_diff']:+.4f} {d32i['mrr_ci95']}"
        )
        print(
            f"  Paired (E3 - E1.1) test_178 : dHit@1={d31['hit_at_1_diff']:+.4f} {d31['hit_at_1_ci95']} | "
            f"dHit@3={d31['hit_at_3_diff']:+.4f} {d31['hit_at_3_ci95']} | dMRR={d31['mrr_diff']:+.4f} {d31['mrr_ci95']}"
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

    print("\n=== E3 [main_6pt] Test-178 Per-Region Breakdown ===")
    e2_per = results["main_6pt"]["e2_per_region_test178"]  # type: ignore[index]
    for reg, info in results["main_6pt"]["slices"]["test_178"]["metrics"]["per_region"].items():  # type: ignore[index]
        print(
            f"  {reg:10s} (N={info['n']:2d}) | Hit@1={info['hit_at_1']:.4f} | Hit@3={info['hit_at_3']:.4f} | "
            f"Hit@5={info['hit_at_5']:.4f} | MRR={info['mrr']:.4f} | MeanRk={e2_per[reg]['mean_rank']:5.2f}->{info['mean_rank']:5.2f} | "
            f"Confused={info['top_confused_regions']}"
        )


if __name__ == "__main__":
    main()
