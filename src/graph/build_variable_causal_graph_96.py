"""Option 2: Build the Pure 96x96 Variable-Level Causal/Physical & Train-Only
Empirical Graph (pctran-3loop-var96-causal-v1.0).

Exports:
  - `data/processed/variable_causal_graph_96_v1.json`
  - `outputs/graph_96/graph_96_audit.json`
  - `outputs/graph_96/graph_96_report.md`

Edge layers in the 96-variable graph:
  1. Intra-region physical equation / control-loop edges (`intra_region_mechanism`)
  2. Cross-region physical transport projections (`cross_region_transport`)
  3. Symmetrical A/B variable pairs (`symmetric_ab_pair`)
  4. Strictly train-only empirical statistical coupling (`empirical_train_sgtr_main_window`)
     computed exclusively on Stage 1 `train` split trajectories (zero val/test leakage,
     direct-leak variables strictly masked out).

Zero third-party dependencies (runs via Python 3.12 stdlib).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import deque
from pathlib import Path

GRAPH_DIR = Path(__file__).resolve().parent
if str(GRAPH_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_DIR))

from build_full_plant_graph import RAW_NPPAD_DIR, UPSTREAM_COMMIT  # noqa: E402
from build_hetero_graph_96 import build_heterogeneous_graph  # noqa: E402
from schema_96 import (  # noqa: E402
    CROSS_REGION_EDGES,
    INTRA_REGION_EDGES,
    OUTPUT_GRAPH96_DIR,
    PROCESSED_DIR,
    STAGE1_PROCESSED_DIR,
    SYMMETRIC_AB_PAIRS,
    build_variable_nodes_catalog,
)

GRAPH_VERSION = "pctran-3loop-var96-causal-v1.1"
MAIN_WINDOW_TIMES = (110.0, 120.0, 130.0, 140.0, 150.0, 160.0)
EMPIRICAL_CORR_THRESHOLD = 0.70


def connected_components_count(adj: list[list[int]], active_indices: list[int]) -> tuple[int, int]:
    """Return (num_components, num_isolated_nodes) over active_indices on undirected adj."""
    active_set = set(active_indices)
    visited: set[int] = set()
    n_comp = 0
    n_isolated = 0
    for start in active_indices:
        deg = sum(adj[start][nbr] for nbr in active_indices if nbr != start)
        if deg == 0:
            n_isolated += 1
        if start in visited:
            continue
        n_comp += 1
        q = deque([start])
        visited.add(start)
        while q:
            u = q.popleft()
            for v in active_indices:
                if v not in visited and v in active_set and adj[u][v] > 0:
                    visited.add(v)
                    q.append(v)
    return n_comp, n_isolated


def compute_train_only_empirical_edges(
    var_nodes: list[dict[str, object]],
    var_idx_map: dict[str, int],
) -> dict[str, object]:
    """Compute zero-lag Pearson r and within-trajectory lag-1 cross-correlation
    strictly on Stage 1 `train` split trajectories over the 6-point main window.

    Strictly forbids `val`/`test` trajectories and `direct_leak` variables.
    """
    manifest_path = STAGE1_PROCESSED_DIR / "sample_manifest.csv"
    split_path = STAGE1_PROCESSED_DIR / "split_manifest_v1.json"
    split_info = json.loads(split_path.read_text(encoding="utf-8"))
    train_groups = set(split_info["counts"]["train"]["groups"])
    val_groups = set(split_info["counts"]["val"]["groups"])
    test_groups = set(split_info["counts"]["test"]["groups"])
    assert not (train_groups & val_groups) and not (train_groups & test_groups)

    train_rows: list[dict[str, str]] = []
    excluded_non_train = 0
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["included"] != "True":
                continue
            if row["split"] == "train":
                assert row["group_id"] in train_groups
                assert row["group_id"] not in val_groups and row["group_id"] not in test_groups
                train_rows.append(row)
            else:
                excluded_non_train += 1

    n_vars = len(var_nodes)
    var_names = [str(v["id"]) for v in var_nodes]
    safe_mask = [bool(v["safe_non_leak"]) for v in var_nodes]
    target_times = set(MAIN_WINDOW_TIMES)

    # Collect trajectories: list of [6 x 96] matrices
    traj_windows: list[list[list[float]]] = []
    for row in train_rows:
        csv_path = RAW_NPPAD_DIR / row["csv_relpath"]
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            hdr = next(reader)
            idx_t = hdr.index("TIME")
            col_indices = [hdr.index(vn) for vn in var_names]
            win_rows: list[tuple[float, list[float]]] = []
            for r in reader:
                if not r:
                    continue
                t = float(r[idx_t])
                if t in target_times:
                    vals = [float(r[ci]) if safe_mask[k] else 0.0 for k, ci in enumerate(col_indices)]
                    win_rows.append((t, vals))
            win_rows.sort(key=lambda x: x[0])
            assert len(win_rows) == len(MAIN_WINDOW_TIMES), f"Incomplete window in {csv_path}"
            traj_windows.append([vals for _, vals in win_rows])

    n_traj = len(traj_windows)
    n_pts = len(MAIN_WINDOW_TIMES)
    n_obs = n_traj * n_pts

    # Flatten pooled observations [n_obs x n_vars] for mean/std & zero-lag Pearson
    flat: list[list[float]] = [vals for w in traj_windows for vals in w]
    means = [sum(flat[i][j] for i in range(n_obs)) / n_obs for j in range(n_vars)]
    stds = []
    for j in range(n_vars):
        var_val = sum((flat[i][j] - means[j]) ** 2 for i in range(n_obs)) / n_obs
        stds.append(math.sqrt(var_val))

    active_safe_indices = [j for j in range(n_vars) if safe_mask[j] and stds[j] > 1e-12]

    # Standardized pooled series for fast exact zero-lag Pearson
    z_flat: list[list[float]] = [[0.0] * n_vars for _ in range(n_obs)]
    for j in active_safe_indices:
        mu, sd = means[j], stds[j]
        for i in range(n_obs):
            z_flat[i][j] = (flat[i][j] - mu) / sd

    pearson_matrix = [[0.0] * n_vars for _ in range(n_vars)]
    for a_pos, i in enumerate(active_safe_indices):
        pearson_matrix[i][i] = 1.0
        for j in active_safe_indices[a_pos + 1 :]:
            r = sum(z_flat[k][i] * z_flat[k][j] for k in range(n_obs)) / n_obs
            r = max(-1.0, min(1.0, r))
            pearson_matrix[i][j] = r
            pearson_matrix[j][i] = r

    # Within-trajectory lag-1 correlation r(x_i(t), x_j(t+dt)) using train global standardization
    # Pairs: (t=0..4) -> (t+1=1..5) inside each trajectory (total 126 * 5 = 630 pairs)
    n_lag_pairs = n_traj * (n_pts - 1)
    lag_src: list[list[float]] = []
    lag_dst: list[list[float]] = []
    for w in traj_windows:
        for t_idx in range(n_pts - 1):
            lag_src.append([(w[t_idx][j] - means[j]) / stds[j] if j in active_safe_indices else 0.0 for j in range(n_vars)])
            lag_dst.append([(w[t_idx + 1][j] - means[j]) / stds[j] if j in active_safe_indices else 0.0 for j in range(n_vars)])

    # Normalize lag slices for exact correlation on the (t) and (t+1) subsets
    lag1_matrix = [[0.0] * n_vars for _ in range(n_vars)]
    src_stats: dict[int, tuple[float, float]] = {}
    dst_stats: dict[int, tuple[float, float]] = {}
    for j in active_safe_indices:
        m_s = sum(lag_src[k][j] for k in range(n_lag_pairs)) / n_lag_pairs
        s_s = math.sqrt(sum((lag_src[k][j] - m_s) ** 2 for k in range(n_lag_pairs)) / n_lag_pairs)
        m_d = sum(lag_dst[k][j] for k in range(n_lag_pairs)) / n_lag_pairs
        s_d = math.sqrt(sum((lag_dst[k][j] - m_d) ** 2 for k in range(n_lag_pairs)) / n_lag_pairs)
        src_stats[j] = (m_s, s_s)
        dst_stats[j] = (m_d, s_d)

    for i in active_safe_indices:
        ms, ss = src_stats[i]
        if ss <= 1e-12:
            continue
        for j in active_safe_indices:
            if i == j:
                continue
            md, sd = dst_stats[j]
            if sd <= 1e-12:
                continue
            cov = sum((lag_src[k][i] - ms) * (lag_dst[k][j] - md) for k in range(n_lag_pairs)) / n_lag_pairs
            r_l1 = max(-1.0, min(1.0, cov / (ss * sd)))
            lag1_matrix[i][j] = r_l1

    # Extract strong undirected zero-lag pairs & directed lag-1 asymmetry edges
    empirical_edges: list[dict[str, object]] = []
    for a_pos, i in enumerate(active_safe_indices):
        for j in active_safe_indices[a_pos + 1 :]:
            r0 = pearson_matrix[i][j]
            r_ij = lag1_matrix[i][j]
            r_ji = lag1_matrix[j][i]
            if abs(r0) >= EMPIRICAL_CORR_THRESHOLD or max(abs(r_ij), abs(r_ji)) >= EMPIRICAL_CORR_THRESHOLD:
                # Orient by stronger lag-1 cross-correlation if asymmetric, else bidirectional
                if abs(r_ij) > abs(r_ji) + 1e-3:
                    src, dst = var_names[i], var_names[j]
                    s_idx, d_idx = i, j
                    lag_lead = r_ij
                    lag_rev = r_ji
                elif abs(r_ji) > abs(r_ij) + 1e-3:
                    src, dst = var_names[j], var_names[i]
                    s_idx, d_idx = j, i
                    lag_lead = r_ji
                    lag_rev = r_ij
                else:
                    src, dst = var_names[i], var_names[j]
                    s_idx, d_idx = i, j
                    lag_lead = r_ij
                    lag_rev = r_ji
                empirical_edges.append(
                    {
                        "source": src,
                        "target": dst,
                        "source_idx": s_idx,
                        "target_idx": d_idx,
                        "pearson_r": round(r0, 6),
                        "abs_pearson_r": round(abs(r0), 6),
                        "lag1_r_forward": round(lag_lead, 6),
                        "lag1_r_reverse": round(lag_rev, 6),
                        "same_region": var_nodes[s_idx]["parent_region"] == var_nodes[d_idx]["parent_region"],
                        "safe_non_leak": True,
                    }
                )

    empirical_edges.sort(key=lambda e: (-float(e["abs_pearson_r"]), str(e["source"]), str(e["target"])))

    return {
        "split_scope": "stage1_train_only",
        "n_train_trajectories": n_traj,
        "n_excluded_val_test_trajectories": excluded_non_train,
        "window_times_s": list(MAIN_WINDOW_TIMES),
        "n_pooled_observations": n_obs,
        "n_lag1_within_traj_pairs": n_lag_pairs,
        "corr_threshold": EMPIRICAL_CORR_THRESHOLD,
        "n_active_safe_variables": len(active_safe_indices),
        "active_safe_variables": [var_names[i] for i in active_safe_indices],
        "edges": empirical_edges,
        "pearson_matrix": pearson_matrix,
        "lag1_matrix": lag1_matrix,
    }


def build_variable_causal_graph() -> tuple[dict[str, object], dict[str, object]]:
    var_nodes = build_variable_nodes_catalog()
    var_idx_map = {str(v["id"]): int(v["var_index"]) for v in var_nodes}
    n_vars = len(var_nodes)

    emp = compute_train_only_empirical_edges(var_nodes, var_idx_map)
    pearson_mat: list[list[float]] = emp.pop("pearson_matrix")  # type: ignore[assignment]
    lag1_mat: list[list[float]] = emp.pop("lag1_matrix")  # type: ignore[assignment]

    intra_edges: list[dict[str, object]] = []
    cross_edges: list[dict[str, object]] = []
    sym_edges: list[dict[str, object]] = []

    adj_phys_dir = [[0] * n_vars for _ in range(n_vars)]
    adj_phys_undir = [[0] * n_vars for _ in range(n_vars)]
    adj_safe_dir = [[0] * n_vars for _ in range(n_vars)]
    adj_safe_undir = [[0] * n_vars for _ in range(n_vars)]
    adj_sym = [[0] * n_vars for _ in range(n_vars)]
    adj_hybrid_train = [[0.0] * n_vars for _ in range(n_vars)]

    seen_phys_dir: set[tuple[int, int]] = set()

    for src, dst, mtype, desc in INTRA_REGION_EDGES:
        si, ti = var_idx_map[src], var_idx_map[dst]
        assert si != ti, f"Self-loop not allowed in intra edge: {src}"
        assert var_nodes[si]["parent_region"] == var_nodes[ti]["parent_region"], (
            f"Intra edge {src}->{dst} crosses regions!"
        )
        assert (si, ti) not in seen_phys_dir, f"Duplicate physical edge {src}->{dst}"
        seen_phys_dir.add((si, ti))

        safe_edge = bool(var_nodes[si]["safe_non_leak"] and var_nodes[ti]["safe_non_leak"])
        adj_phys_dir[si][ti] = 1
        adj_phys_undir[si][ti] = 1
        adj_phys_undir[ti][si] = 1
        if safe_edge:
            adj_safe_dir[si][ti] = 1
            adj_safe_undir[si][ti] = 1
            adj_safe_undir[ti][si] = 1
            adj_hybrid_train[si][ti] = round(max(0.25, abs(pearson_mat[si][ti])), 6)

        intra_edges.append(
            {
                "source": src,
                "target": dst,
                "source_idx": si,
                "target_idx": ti,
                "region": var_nodes[si]["parent_region"],
                "layer": "intra_region_mechanism",
                "mechanism_type": mtype,
                "description": desc,
                "safe_non_leak": safe_edge,
                "train_sgtr_pearson_r": round(pearson_mat[si][ti], 6) if safe_edge else None,
                "train_sgtr_lag1_r": round(lag1_mat[si][ti], 6) if safe_edge else None,
            }
        )

    for src, dst, reg_edge, mtype, desc in CROSS_REGION_EDGES:
        si, ti = var_idx_map[src], var_idx_map[dst]
        assert si != ti, f"Self-loop not allowed in cross edge: {src}"
        assert var_nodes[si]["parent_region"] != var_nodes[ti]["parent_region"], (
            f"Cross edge {src}->{dst} is inside same region!"
        )
        assert (si, ti) not in seen_phys_dir, f"Duplicate physical edge {src}->{dst}"
        seen_phys_dir.add((si, ti))

        safe_edge = bool(var_nodes[si]["safe_non_leak"] and var_nodes[ti]["safe_non_leak"])
        adj_phys_dir[si][ti] = 1
        adj_phys_undir[si][ti] = 1
        adj_phys_undir[ti][si] = 1
        if safe_edge:
            adj_safe_dir[si][ti] = 1
            adj_safe_undir[si][ti] = 1
            adj_safe_undir[ti][si] = 1
            adj_hybrid_train[si][ti] = round(max(0.25, abs(pearson_mat[si][ti])), 6)

        cross_edges.append(
            {
                "source": src,
                "target": dst,
                "source_idx": si,
                "target_idx": ti,
                "source_region": var_nodes[si]["parent_region"],
                "target_region": var_nodes[ti]["parent_region"],
                "parent_region_edge": reg_edge,
                "layer": "cross_region_transport",
                "mechanism_type": mtype,
                "description": desc,
                "safe_non_leak": safe_edge,
                "train_sgtr_pearson_r": round(pearson_mat[si][ti], 6) if safe_edge else None,
                "train_sgtr_lag1_r": round(lag1_mat[si][ti], 6) if safe_edge else None,
            }
        )

    for va, vb, na, nb, slot, sa, sb, skind in SYMMETRIC_AB_PAIRS:
        ia, ib = var_idx_map[va], var_idx_map[vb]
        safe_edge = bool(var_nodes[ia]["safe_non_leak"] and var_nodes[ib]["safe_non_leak"])
        adj_sym[ia][ib] = 1
        adj_sym[ib][ia] = 1
        for s_name, t_name, s_i, t_i, s_reg, t_reg, s_sc, t_sc in (
            (va, vb, ia, ib, na, nb, sa, sb),
            (vb, va, ib, ia, nb, na, sb, sa),
        ):
            sym_edges.append(
                {
                    "source": s_name,
                    "target": t_name,
                    "source_idx": s_i,
                    "target_idx": t_i,
                    "source_region": s_reg,
                    "target_region": t_reg,
                    "slot": slot,
                    "scale_source": s_sc,
                    "scale_target": t_sc,
                    "symmetry_kind": skind,
                    "layer": "symmetric_ab_pair",
                    "safe_non_leak": safe_edge,
                    "train_sgtr_pearson_r": round(pearson_mat[s_i][t_i], 6) if safe_edge else None,
                }
            )

    # Augment hybrid adjacency with train-only empirical edges (safe non-leak only)
    for e in emp["edges"]:  # type: ignore[attr-defined]
        si = int(e["source_idx"])
        ti = int(e["target_idx"])
        w = round(float(e["abs_pearson_r"]), 6)
        if w > adj_hybrid_train[si][ti]:
            adj_hybrid_train[si][ti] = w
        if w > adj_hybrid_train[ti][si] and abs(float(e["lag1_r_forward"]) - float(e["lag1_r_reverse"])) <= 1e-3:
            adj_hybrid_train[ti][si] = w

    # Connectivity & degree audits
    all_idx = list(range(n_vars))
    safe_idx = [i for i, v in enumerate(var_nodes) if bool(v["safe_non_leak"])]
    n_comp_full, n_iso_full = connected_components_count(adj_phys_undir, all_idx)
    n_comp_safe, n_iso_safe = connected_components_count(adj_safe_undir, safe_idx)

    assert n_iso_full == 0, f"Found {n_iso_full} isolated variables in full 96-variable physical graph!"
    assert n_iso_safe == 0, f"Found {n_iso_safe} isolated variables in safe 89-variable physical graph!"
    assert n_comp_full == 1, f"Expected 1 connected component in full 96-var graph, got {n_comp_full}"
    assert n_comp_safe == 1, f"Expected 1 connected component in safe 89-var graph, got {n_comp_safe}"

    # Degree stats
    deg_rows = []
    for i, v in enumerate(var_nodes):
        in_d = sum(adj_phys_dir[u][i] for u in range(n_vars))
        out_d = sum(adj_phys_dir[i][w] for w in range(n_vars))
        tot_d = sum(adj_phys_undir[i])
        deg_rows.append((tot_d, in_d, out_d, str(v["id"]), str(v["parent_region"]), bool(v["safe_non_leak"])))
    deg_rows.sort(key=lambda x: (-x[0], x[3]))

    # Enrich variable nodes with physical degree
    for i, v in enumerate(var_nodes):
        v["physical_in_degree"] = sum(adj_phys_dir[u][i] for u in range(n_vars))
        v["physical_out_degree"] = sum(adj_phys_dir[i][w] for w in range(n_vars))
        v["physical_total_degree"] = sum(adj_phys_undir[i])

    n_safe_intra = sum(1 for e in intra_edges if e["safe_non_leak"])
    n_safe_cross = sum(1 for e in cross_edges if e["safe_non_leak"])
    n_safe_sym = sum(1 for e in sym_edges if e["safe_non_leak"])

    summary = {
        "n_variables": n_vars,
        "n_safe_non_leak_variables": len(safe_idx),
        "n_direct_leak_variables": n_vars - len(safe_idx),
        "n_intra_region_edges": len(intra_edges),
        "n_cross_region_edges": len(cross_edges),
        "n_physical_mechanism_edges_total": len(intra_edges) + len(cross_edges),
        "n_safe_intra_region_edges": n_safe_intra,
        "n_safe_cross_region_edges": n_safe_cross,
        "n_safe_physical_mechanism_edges": n_safe_intra + n_safe_cross,
        "n_symmetric_ab_directed_edges": len(sym_edges),
        "n_safe_symmetric_ab_directed_edges": n_safe_sym,
        "n_empirical_train_edges": len(emp["edges"]),  # type: ignore[arg-type]
        "full_physical_connected_components": n_comp_full,
        "full_physical_isolated_nodes": n_iso_full,
        "safe_physical_connected_components": n_comp_safe,
        "safe_physical_isolated_nodes": n_iso_safe,
        "top_10_degree_hubs": [
            {"id": vid, "region": reg, "total_degree": td, "in_degree": ind, "out_degree": outd, "safe_non_leak": snl}
            for td, ind, outd, vid, reg, snl in deg_rows[:10]
        ],
    }

    graph_out = {
        "graph_version": GRAPH_VERSION,
        "graph_paradigm": "variable_level_96x96_causal_physical_and_train_empirical",
        "upstream_commit": UPSTREAM_COMMIT,
        "provenance": "Qi et al. (2022) Scientific Data 9:766 + NPPAD 97-col schema + Stage 1 train-split empirical audit",
        "summary": summary,
        "nodes": var_nodes,
        "edge_layers": {
            "intra_region_mechanism": intra_edges,
            "cross_region_transport": cross_edges,
            "symmetric_ab_pair": sym_edges,
            "empirical_train_sgtr_main_window": emp,
        },
        "adjacency_96x96": {
            "variable_order": [str(v["id"]) for v in var_nodes],
            "physical_directed": adj_phys_dir,
            "physical_undirected": adj_phys_undir,
            "physical_safe_non_leak_directed": adj_safe_dir,
            "physical_safe_non_leak_undirected": adj_safe_undir,
            "symmetric_ab_pair": adj_sym,
            "hybrid_physical_plus_train_empirical": adj_hybrid_train,
        },
    }

    # Build combined audit comparing Option 1 & Option 2
    hetero = build_heterogeneous_graph()
    audit_out = {
        "option1_heterogeneous_graph": hetero["summary"],
        "option2_variable_causal_graph": summary,
        "train_empirical_audit": {
            "split_scope": emp["split_scope"],
            "n_train_trajectories": emp["n_train_trajectories"],
            "n_excluded_val_test_trajectories": emp["n_excluded_val_test_trajectories"],
            "n_active_safe_variables": emp["n_active_safe_variables"],
            "n_empirical_edges_ge_threshold": len(emp["edges"]),  # type: ignore[arg-type]
            "top_10_empirical_edges": emp["edges"][:10],  # type: ignore[index]
        },
    }
    return graph_out, audit_out


def write_markdown_report(audit: dict[str, object], out_md: Path) -> None:
    o1 = audit["option1_heterogeneous_graph"]  # type: ignore[assignment]
    o2 = audit["option2_variable_causal_graph"]  # type: ignore[assignment]
    ea = audit["train_empirical_audit"]  # type: ignore[assignment]

    lines = [
        "# 96 粒度双形态图谱构建与核验报告",
        "",
        "- **Option 1（分层异构图）**：`data/processed/hetero_graph_96_v1.json` (`pctran-3loop-hetero-96-v1.1`)",
        "- **Option 2（纯 96×96 变量因果/物理图）**：`data/processed/variable_causal_graph_96_v1.json` (`pctran-3loop-var96-causal-v1.1`)",
        "",
        "## 一、Option 1：18 物理节点 + 96 变量节点分层异构图",
        "",
        "| 统计项 | 数值 | 说明 |",
        "| --- | ---: | --- |",
        f"| 物理区域节点 (`physical_region`) | {o1['n_physical_regions']} | 与 `full_plant_graph_v1.json` 18 节点完全一致（已拆分 `CVCS`/`ECCS_RHR`、`CONT`/`RAD_ENV`，归位 `RC87/RC131` 与 `RM2/RM3`） |",
        f"| 运行变量节点 (`operational_variable`) | {o1['n_operational_variables']} | 覆盖除 `TIME` 外全部 96 个运行变量 |",
        f"| 总节点数 | {o1['n_total_nodes']} | 双层异构图节点总数 |",
        f"| 物理传输边 (`physical_transfer`) | {o1['n_physical_transfer_edges']} | 18 节点间的 {o1['n_physical_transfer_edges']} 条质量/热量/压力/辐射边 |",
        f"| 隶属边 (`belongs_to` / `has_variable`) | {o1['n_belongs_to_edges']} × 2 | 96×18 精确一对一归属（每变量恰好归属 1 个节点） |",
        f"| 对称配对边 (`symmetric_pair`) | {o1['n_symmetric_ab_pairs']} 对（{o1['n_symmetric_pair_directed_edges']} 条有向边） | 1x A 侧 vs 2x 集总 B 侧的对称通道（含 `scale` 标注） |",
        f"| 安全非泄漏变量 (`safe_non_leak`) | {o1['n_safe_non_leak_variables']} | 排除 7 个直接破口泄漏真值变量 |",
        f"| Stage 1 白名单变量 | {o1['n_stage1_allowed_variables']} | 与 `stage1/variable_audit.csv` 严格一致 |",
        "",
        "## 二、Option 2：96×96 纯变量级因果/物理 + 训练集经验图",
        "",
        "| 统计项 | 全量 96 变量 | 剔除直接泄漏（89 安全变量） |",
        "| --- | ---: | ---: |",
        f"| 区域内机理/方程边 (`intra_region_mechanism`) | {o2['n_intra_region_edges']} | {o2['n_safe_intra_region_edges']} |",
        f"| 跨区域物理传输边 (`cross_region_transport`) | {o2['n_cross_region_edges']} | {o2['n_safe_cross_region_edges']} |",
        f"| 物理机理边合计 | **{o2['n_physical_mechanism_edges_total']}** | **{o2['n_safe_physical_mechanism_edges']}** |",
        f"| 连通分量数（无向物理投影） | {o2['full_physical_connected_components']} | {o2['safe_physical_connected_components']} |",
        f"| 孤立节点数 | **{o2['full_physical_isolated_nodes']}** | **{o2['safe_physical_isolated_nodes']}** |",
        "",
        "### 训练集经验关联边审计（严格防泄漏）",
        f"- **数据范围**：仅使用 Stage 1 `train` 切分的 **{ea['n_train_trajectories']}** 条轨迹（`110–160 s` 主窗，共排除 val/test {ea['n_excluded_val_test_trajectories']} 条）。",
        f"- **活跃非泄漏变量数**：{ea['n_active_safe_variables']} / 89（其余在 SGTR 主窗内恒定）。",
        f"- **经验强相关边（$|r| \\ge {EMPIRICAL_CORR_THRESHOLD}$）**：{ea['n_empirical_edges_ge_threshold']} 条。",
        "",
        "### 物理度数最高的 Top-10 核心枢纽变量",
        "",
        "| 变量 | 所属区域 | 总度数 | 入度 | 出度 | 是否非泄漏安全 |",
        "| --- | --- | ---: | ---: | ---: | :---: |",
    ]
    for h in o2["top_10_degree_hubs"]:
        lines.append(
            f"| `{h['id']}` | `{h['region']}` | {h['total_degree']} | {h['in_degree']} | {h['out_degree']} | {h['safe_non_leak']} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_GRAPH96_DIR.mkdir(parents=True, exist_ok=True)

    graph_out, audit_out = build_variable_causal_graph()

    out_json = PROCESSED_DIR / "variable_causal_graph_96_v1.json"
    out_json.write_text(json.dumps(graph_out, indent=2, ensure_ascii=False), encoding="utf-8")

    audit_json = OUTPUT_GRAPH96_DIR / "graph_96_audit.json"
    audit_json.write_text(json.dumps(audit_out, indent=2, ensure_ascii=False), encoding="utf-8")

    report_md = OUTPUT_GRAPH96_DIR / "graph_96_report.md"
    write_markdown_report(audit_out, report_md)

    s = graph_out["summary"]
    print(f"[OK] Option 2 Variable Causal Graph written to {out_json}")
    print(
        f"     96 vars | Physical mechanism edges: {s['n_intra_region_edges']} intra + {s['n_cross_region_edges']} cross = "
        f"{s['n_physical_mechanism_edges_total']} (safe non-leak: {s['n_safe_physical_mechanism_edges']})"
    )
    print(
        f"     Connectivity: {s['full_physical_connected_components']} component(s), {s['full_physical_isolated_nodes']} isolated (full); "
        f"{s['safe_physical_connected_components']} component(s), {s['safe_physical_isolated_nodes']} isolated (safe 89)"
    )
    print(
        f"     Train-only empirical edges (|r| >= {EMPIRICAL_CORR_THRESHOLD}): {s['n_empirical_train_edges']} "
        f"(over {audit_out['train_empirical_audit']['n_train_trajectories']} Stage 1 train trajectories)"
    )


if __name__ == "__main__":
    main()
