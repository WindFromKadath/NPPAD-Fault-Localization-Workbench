"""Option 1: Build the 18-Physical-Node + 96-Variable-Node Hierarchical
Heterogeneous Graph (pctran-3loop-hetero-96-v1.1).

Exports `data/processed/hetero_graph_96_v1.json` containing:
  - Node types: `physical_region` (18) and `operational_variable` (96)
  - Edge types:
      1. (physical_region, physical_transfer, physical_region): 34 physical edges
      2. (operational_variable, belongs_to, physical_region): 96 membership edges
      3. (physical_region, has_variable, operational_variable): 96 inverse edges
      4. (operational_variable, symmetric_pair, operational_variable): 26 (13x2) A/B loop symmetry edges
  - Ready-to-use masks (`safe_non_leak`, `stage1_allowed`, `sgtr_active_main_window`)
    and incidence/adjacency matrices.

Zero third-party dependencies (runs via Python 3.12 stdlib).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

GRAPH_DIR = Path(__file__).resolve().parent
if str(GRAPH_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_DIR))

from build_full_plant_graph import EDGES as REGION_EDGES, NODES as REGION_NODES, UPSTREAM_COMMIT  # noqa: E402
from schema_96 import (  # noqa: E402
    OUTPUT_GRAPH96_DIR,
    PROCESSED_DIR,
    SYMMETRIC_AB_PAIRS,
    build_variable_nodes_catalog,
)

GRAPH_VERSION = "pctran-3loop-hetero-96-v1.1"


def build_heterogeneous_graph() -> dict[str, object]:
    var_nodes = build_variable_nodes_catalog()
    var_idx_map = {str(v["id"]): int(v["var_index"]) for v in var_nodes}

    region_nodes: list[dict[str, object]] = []
    region_idx_map: dict[str, int] = {}
    region_vars: dict[str, list[str]] = {str(n["id"]): [] for n in REGION_NODES}
    for v in var_nodes:
        region_vars[str(v["parent_region"])].append(str(v["id"]))

    for r_idx, n in enumerate(REGION_NODES):
        rid = str(n["id"])
        region_idx_map[rid] = r_idx
        v_list = region_vars[rid]
        n_leak = sum(1 for vid in v_list if not bool(var_nodes[var_idx_map[vid]]["safe_non_leak"]))
        region_nodes.append(
            {
                "id": rid,
                "region_index": r_idx,
                "label": n["label"],
                "label_en": n["label_en"],
                "subsystem": n["subsystem"],
                "side": n["side"],
                "lump_factor": n["lump_factor"],
                "x": n["x"],
                "y": n["y"],
                "desc": n["desc"],
                "variables": v_list,
                "n_variables": len(v_list),
                "n_safe_non_leak_variables": len(v_list) - n_leak,
                "n_direct_leak_variables": n_leak,
            }
        )

    # 1. Region -> Region physical transfer edges (27)
    physical_transfer_edges: list[dict[str, object]] = []
    reg_adj_dir = [[0] * len(region_nodes) for _ in range(len(region_nodes))]
    reg_adj_undir = [[0] * len(region_nodes) for _ in range(len(region_nodes))]
    for e in REGION_EDGES:
        s, t = e["source"], e["target"]
        si, ti = region_idx_map[s], region_idx_map[t]
        reg_adj_dir[si][ti] = 1
        reg_adj_undir[si][ti] = 1
        reg_adj_undir[ti][si] = 1
        physical_transfer_edges.append(
            {
                "source": s,
                "target": t,
                "source_idx": si,
                "target_idx": ti,
                "physical_type": e["type"],
                "label": e["label"],
            }
        )

    # 2 & 3. Variable <-> Region bipartite membership edges (96 each direction)
    belongs_to_edges: list[dict[str, object]] = []
    has_variable_edges: list[dict[str, object]] = []
    var_to_region_incidence = [[0] * len(region_nodes) for _ in range(len(var_nodes))]
    for v in var_nodes:
        vi = int(v["var_index"])
        vid = str(v["id"])
        rid = str(v["parent_region"])
        ri = region_idx_map[rid]
        var_to_region_incidence[vi][ri] = 1
        belongs_to_edges.append(
            {
                "source": vid,
                "target": rid,
                "source_idx": vi,
                "target_idx": ri,
                "slot": v["slot"],
                "safe_non_leak": v["safe_non_leak"],
            }
        )
        has_variable_edges.append(
            {
                "source": rid,
                "target": vid,
                "source_idx": ri,
                "target_idx": vi,
                "slot": v["slot"],
                "safe_non_leak": v["safe_non_leak"],
            }
        )

    # 4. Variable <-> Variable symmetric A/B pair edges (13 pairs -> 26 directed edges)
    symmetric_pair_edges: list[dict[str, object]] = []
    sym_adj_96 = [[0] * len(var_nodes) for _ in range(len(var_nodes))]
    for va, vb, na, nb, slot, sa, sb, skind in SYMMETRIC_AB_PAIRS:
        ia, ib = var_idx_map[va], var_idx_map[vb]
        safe_edge = bool(var_nodes[ia]["safe_non_leak"] and var_nodes[ib]["safe_non_leak"])
        sym_adj_96[ia][ib] = 1
        sym_adj_96[ib][ia] = 1
        symmetric_pair_edges.append(
            {
                "source": va,
                "target": vb,
                "source_idx": ia,
                "target_idx": ib,
                "source_region": na,
                "target_region": nb,
                "slot": slot,
                "scale_source": sa,
                "scale_target": sb,
                "symmetry_kind": skind,
                "safe_non_leak": safe_edge,
            }
        )
        symmetric_pair_edges.append(
            {
                "source": vb,
                "target": va,
                "source_idx": ib,
                "target_idx": ia,
                "source_region": nb,
                "target_region": na,
                "slot": slot,
                "scale_source": sb,
                "scale_target": sa,
                "symmetry_kind": skind,
                "safe_non_leak": safe_edge,
            }
        )

    safe_non_leak_mask = [bool(v["safe_non_leak"]) for v in var_nodes]
    stage1_allowed_mask = [bool(v["allowed_in_stage1_model"]) for v in var_nodes]
    sgtr_active_mask = [bool(v["varies_in_sgtr_main_window"]) for v in var_nodes]

    # Integrity assertions
    assert len(region_nodes) == len(REGION_NODES) == 18
    assert len(var_nodes) == 96
    assert len(physical_transfer_edges) == len(REGION_EDGES) == 34
    assert len(belongs_to_edges) == 96
    assert len(has_variable_edges) == 96
    assert len(symmetric_pair_edges) == 26
    assert all(sum(row) == 1 for row in var_to_region_incidence), "Each variable must belong to exactly 1 region"
    assert sum(safe_non_leak_mask) == 89, f"Expected 89 safe non-leak vars, got {sum(safe_non_leak_mask)}"
    assert sum(stage1_allowed_mask) == 23, f"Expected 23 Stage 1 vars, got {sum(stage1_allowed_mask)}"

    return {
        "graph_version": GRAPH_VERSION,
        "graph_paradigm": "hierarchical_heterogeneous_graph",
        "upstream_commit": UPSTREAM_COMMIT,
        "provenance": "Qi et al. (2022) Scientific Data 9:766 Figs. 1, 2, 4 + NPPAD 97-column CSV schema",
        "summary": {
            "n_physical_regions": len(region_nodes),
            "n_operational_variables": len(var_nodes),
            "n_total_nodes": len(region_nodes) + len(var_nodes),
            "n_physical_transfer_edges": len(physical_transfer_edges),
            "n_belongs_to_edges": len(belongs_to_edges),
            "n_has_variable_edges": len(has_variable_edges),
            "n_symmetric_pair_directed_edges": len(symmetric_pair_edges),
            "n_symmetric_ab_pairs": len(SYMMETRIC_AB_PAIRS),
            "n_total_directed_edges": (
                len(physical_transfer_edges)
                + len(belongs_to_edges)
                + len(has_variable_edges)
                + len(symmetric_pair_edges)
            ),
            "n_safe_non_leak_variables": sum(safe_non_leak_mask),
            "n_direct_leak_variables": len(var_nodes) - sum(safe_non_leak_mask),
            "n_stage1_allowed_variables": sum(stage1_allowed_mask),
            "n_sgtr_active_main_window_variables": sum(sgtr_active_mask),
        },
        "node_types": {
            "physical_region": region_nodes,
            "operational_variable": var_nodes,
        },
        "edge_types": {
            "physical_region__physical_transfer__physical_region": physical_transfer_edges,
            "operational_variable__belongs_to__physical_region": belongs_to_edges,
            "physical_region__has_variable__operational_variable": has_variable_edges,
            "operational_variable__symmetric_pair__operational_variable": symmetric_pair_edges,
        },
        "masks": {
            "safe_non_leak_variable_mask": safe_non_leak_mask,
            "stage1_allowed_variable_mask": stage1_allowed_mask,
            "sgtr_active_main_window_mask": sgtr_active_mask,
        },
        "adjacency_blocks": {
            "region_order": [str(r["id"]) for r in region_nodes],
            "variable_order": [str(v["id"]) for v in var_nodes],
            "region_to_region_directed": reg_adj_dir,
            "region_to_region_undirected": reg_adj_undir,
            "variable_to_region_incidence": var_to_region_incidence,
            "symmetric_pair_96x96": sym_adj_96,
        },
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_GRAPH96_DIR.mkdir(parents=True, exist_ok=True)
    graph = build_heterogeneous_graph()
    out_path = PROCESSED_DIR / "hetero_graph_96_v1.json"
    out_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    s = graph["summary"]
    print(f"[OK] Option 1 Heterogeneous Graph written to {out_path}")
    print(
        f"     Nodes: {s['n_physical_regions']} physical_region + {s['n_operational_variables']} operational_variable = {s['n_total_nodes']}"
    )
    print(
        f"     Edges: {s['n_physical_transfer_edges']} physical_transfer + {s['n_belongs_to_edges']} belongs_to + "
        f"{s['n_has_variable_edges']} has_variable + {s['n_symmetric_pair_directed_edges']} symmetric_pair = {s['n_total_directed_edges']}"
    )


if __name__ == "__main__":
    main()
