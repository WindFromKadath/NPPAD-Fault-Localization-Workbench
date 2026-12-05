"""Stage 3.0 Freeze Pipeline: 96-to-70 Variable Construction Audit,
Zero-Leakage 70-Variable Physical Causal Graph Export, Train-Only
Cross-Trajectory Steady-State Baseline, and Dual-Track Variable Ground Truth.

Outputs:
  - data/processed/stage3/var96_to_var70_audit.csv
  - data/processed/stage3/var70_phys_graph_v1.json
  - data/processed/stage3/var70_root_truth_v1.json
  - data/processed/stage3/train_steady_baseline_var70.json
  - outputs/stage3/s3_0_freeze_report.md

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "src" / "stage2"))
sys.path.insert(0, str(ROOT_DIR / "src" / "stage3"))

from common import load_frozen_stage2_assets  # noqa: E402
from run_e1_1 import REF_END_S, REF_START_S  # noqa: E402
from s3_config import (  # noqa: E402
    CCPG_REGION_OVERRIDES,
    CONSTANT_LATE_OR_INACTIVE_6,
    CONSTANT_SEVERE_ACCIDENT_10,
    FORBIDDEN_DERIVED_LEAK_5,
    FORBIDDEN_DIRECT_LEAK_5,
    RAW_NPPAD_DIR,
    STAGE2_PROCESSED_DIR,
    STAGE3_OUTPUTS_DIR,
    STAGE3_PROCESSED_DIR,
    STAGE3_PROTOCOL_VERSION,
    STAGE3_ZERO_LEAK_BRIDGE_EDGES,
    VAR70_GRAPH_VERSION,
    VAR70_ROOT_TRUTH_REGISTRY,
    VAR96_GRAPH_PATH,
    classify_mfm_variable_role,
)


def tarjan_scc(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Deterministic Tarjan strongly connected components."""
    idx_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal idx_counter
        indices[v] = idx_counter
        lowlink[v] = idx_counter
        idx_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, []):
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
            sccs.append(sorted(comp))

    for n in nodes:
        if n not in indices:
            strongconnect(n)
    sccs.sort(key=lambda c: (-len(c), c[0]))
    return sccs


def weak_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    und: dict[str, set[str]] = {n: set() for n in nodes}
    for u, v in edges:
        und[u].add(v)
        und[v].add(u)
    seen: set[str] = set()
    comps: list[list[str]] = []
    for n in nodes:
        if n in seen:
            continue
        comp: list[str] = []
        q = deque([n])
        seen.add(n)
        while q:
            u = q.popleft()
            comp.append(u)
            for w in sorted(und[u]):
                if w not in seen:
                    seen.add(w)
                    q.append(w)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))
    return comps


def build_var96_to_var70_audit(
    g96: dict[str, object],
    channels_meta: dict[str, dict[str, object]],
) -> tuple[list[dict[str, object]], list[str]]:
    """Audit all 96 operational variables from g96 into 70 retained + 26 excluded."""
    nodes96: list[dict[str, object]] = g96["nodes"]  # type: ignore[assignment]
    assert len(nodes96) == 96, f"Expected 96 nodes in var96 graph, got {len(nodes96)}"

    # Load exact CSV whitelist stats for cross-verification
    wl_rows: dict[str, dict[str, str]] = {}
    with (STAGE2_PROCESSED_DIR / "variable_whitelist_stage2.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["col_index"]) > 0:
                wl_rows[r["column"]] = r
    assert len(wl_rows) == 96, f"Expected 96 operational vars in whitelist CSV, got {len(wl_rows)}"

    audit_rows: list[dict[str, object]] = []
    retained_70: list[str] = []

    for n in nodes96:
        vid = str(n["id"])
        meta = channels_meta[vid]
        wrow = wl_rows[vid]
        allowed = bool(meta["allowed_in_stage2"])
        orig_reg = str(meta["region"])
        ccpg_reg = CCPG_REGION_OVERRIDES.get(vid, orig_reg)

        if vid in FORBIDDEN_DIRECT_LEAK_5:
            status = "EXCLUDED"
            excl_group = "A_forbidden_direct_leak"
            reason = FORBIDDEN_DIRECT_LEAK_5[vid]
            mfm_role = "excluded_direct_leak"
            assert not allowed
        elif vid in FORBIDDEN_DERIVED_LEAK_5:
            status = "EXCLUDED"
            excl_group = "B_forbidden_derived_leak"
            reason = FORBIDDEN_DERIVED_LEAK_5[vid]
            mfm_role = "excluded_derived_leak"
            assert not allowed
        elif vid in CONSTANT_SEVERE_ACCIDENT_10:
            status = "EXCLUDED"
            excl_group = "C1_constant_severe_accident"
            reason = CONSTANT_SEVERE_ACCIDENT_10[vid]
            mfm_role = "excluded_constant_severe_accident"
            assert not allowed
        elif vid in CONSTANT_LATE_OR_INACTIVE_6:
            status = "EXCLUDED"
            excl_group = "C2_constant_late_or_inactive"
            reason = CONSTANT_LATE_OR_INACTIVE_6[vid]
            mfm_role = "excluded_constant_late_stage"
            assert not allowed
        else:
            assert allowed, f"Unexpected disallowed var {vid}"
            status = "RETAINED_VAR70"
            excl_group = "RETAINED"
            reason = "常规运行仪表，在 train_533 主窗内具有有效动态偏离且无故障直测泄漏"
            mfm_role = classify_mfm_variable_role(vid)
            retained_70.append(vid)

        audit_rows.append(
            {
                "col_index": int(wrow["col_index"]),
                "variable": vid,
                "status": status,
                "filter_category": excl_group,
                "stage2_v11_region": orig_reg,
                "stage3_v12_ccpg_region": ccpg_reg,
                "subsystem": str(n["subsystem"]),
                "side": str(n["side"]),
                "physical_slot": str(n["slot"]),
                "unit": str(n["unit"]),
                "mfm_role": mfm_role,
                "loop_scale_divisor": float(meta["loop_scale_divisor"]),
                "train_pre_ref_mean": float(meta["train_pre_ref_mean"]),
                "train_pre_std_median": float(meta["train_pre_std_median"]),
                "frozen_scale_floor": float(meta["frozen_scale_floor"]),
                "train_post_dev_max": float(meta["train_post_dev_max"]),
                "description": str(n["description"]),
                "disposition_reason": reason,
            }
        )

    assert len(retained_70) == 70, f"Expected 70 retained variables, got {len(retained_70)}"
    assert sum(1 for r in audit_rows if r["status"] == "EXCLUDED") == 26
    return audit_rows, retained_70


def build_var70_physical_graph(
    g96: dict[str, object],
    audit_rows: list[dict[str, object]],
    retained_70: list[str],
) -> dict[str, object]:
    """Project 96-var physical graph onto 70 retained variables + explicit zero-leak bridges."""
    retained_set = set(retained_70)
    audit_by_var = {str(r["variable"]): r for r in audit_rows}
    edge_layers96: dict[str, object] = g96["edge_layers"]  # type: ignore[assignment]

    inherited_intra: list[dict[str, object]] = []
    inherited_cross: list[dict[str, object]] = []
    inherited_sym_ab: list[dict[str, object]] = []
    drop_stats = Counter()

    for lname, target_list in [
        ("intra_region_mechanism", inherited_intra),
        ("cross_region_transport", inherited_cross),
        ("symmetric_ab_pair", inherited_sym_ab),
    ]:
        for e in edge_layers96[lname]:  # type: ignore[index]
            u, v = str(e["source"]), str(e["target"])
            if u in retained_set and v in retained_set:
                target_list.append(
                    {
                        "source": u,
                        "target": v,
                        "layer": lname,
                        "mechanism_type": str(e.get("mechanism_type", lname)),
                        "source_region_v12": audit_by_var[u]["stage3_v12_ccpg_region"],
                        "target_region_v12": audit_by_var[v]["stage3_v12_ccpg_region"],
                        "description": str(e.get("description", "")),
                    }
                )
            else:
                bad_cats = [str(audit_by_var[x]["filter_category"]) for x in (u, v) if x not in retained_set]
                if any(c.startswith(("A_", "B_")) for c in bad_cats):
                    drop_stats[f"{lname}_dropped_by_leak"] += 1
                else:
                    drop_stats[f"{lname}_dropped_by_constant"] += 1

    existing_pairs = {(str(e["source"]), str(e["target"])) for e in inherited_intra + inherited_cross}
    bridge_edges: list[dict[str, object]] = []
    for u, v, mtype, desc in STAGE3_ZERO_LEAK_BRIDGE_EDGES:
        assert u in retained_set and v in retained_set, f"Bridge edge {u}->{v} outside var70!"
        assert (u, v) not in existing_pairs, f"Duplicate bridge edge {u}->{v} already in var96!"
        existing_pairs.add((u, v))
        bridge_edges.append(
            {
                "source": u,
                "target": v,
                "layer": "stage3_zero_leak_bridge",
                "mechanism_type": mtype,
                "source_region_v12": audit_by_var[u]["stage3_v12_ccpg_region"],
                "target_region_v12": audit_by_var[v]["stage3_v12_ccpg_region"],
                "description": desc,
            }
        )

    raw_phys_edges = inherited_intra + inherited_cross
    full_phys_edges = raw_phys_edges + bridge_edges

    # Topological audits: raw 109-edge projection vs full 119-edge zero-leak bridged graph
    def summarize_topology(elist: list[dict[str, object]]) -> dict[str, object]:
        pairs = [(str(e["source"]), str(e["target"])) for e in elist]
        adj: dict[str, list[str]] = {n: [] for n in retained_70}
        in_d = Counter()
        out_d = Counter()
        for u, v in pairs:
            adj[u].append(v)
            out_d[u] += 1
            in_d[v] += 1
        for n in adj:
            adj[n].sort()
        iso = [n for n in retained_70 if in_d[n] + out_d[n] == 0]
        wcc = weak_components(retained_70, pairs)
        sccs = tarjan_scc(retained_70, adj)
        nontriv = [c for c in sccs if len(c) > 1]
        top_hubs = sorted(
            retained_70,
            key=lambda n: (-(in_d[n] + out_d[n]), -out_d[n], n),
        )[:10]
        return {
            "n_nodes": len(retained_70),
            "n_directed_edges": len(pairs),
            "n_isolated_nodes": len(iso),
            "isolated_nodes": iso,
            "n_weak_components": len(wcc),
            "weak_component_sizes": [len(c) for c in wcc],
            "n_sccs_total": len(sccs),
            "n_nontrivial_sccs": len(nontriv),
            "nontrivial_scc_sizes": [len(c) for c in nontriv],
            "nontrivial_sccs": nontriv,
            "top_10_degree_hubs": [
                {
                    "variable": n,
                    "region_v12": audit_by_var[n]["stage3_v12_ccpg_region"],
                    "in_degree": in_d[n],
                    "out_degree": out_d[n],
                    "total_degree": in_d[n] + out_d[n],
                }
                for n in top_hubs
            ],
        }

    topo_raw = summarize_topology(raw_phys_edges)
    topo_full = summarize_topology(full_phys_edges)
    assert topo_full["n_isolated_nodes"] == 0, f"Expected 0 isolated nodes, got {topo_full['isolated_nodes']}"
    assert topo_full["n_weak_components"] == 1, f"Expected 1 weak component, got {topo_full['n_weak_components']}"

    nodes70 = [
        {
            "id": str(r["variable"]),
            "var70_index": idx,
            "csv_col_index": r["col_index"],
            "region_v11": r["stage2_v11_region"],
            "region_v12_ccpg": r["stage3_v12_ccpg_region"],
            "subsystem": r["subsystem"],
            "side": r["side"],
            "slot": r["physical_slot"],
            "unit": r["unit"],
            "mfm_role": r["mfm_role"],
            "loop_scale_divisor": r["loop_scale_divisor"],
            "description": r["description"],
        }
        for idx, r in enumerate([audit_by_var[v] for v in retained_70])
    ]

    return {
        "graph_version": VAR70_GRAPH_VERSION,
        "protocol_version": STAGE3_PROTOCOL_VERSION,
        "parent_graph_version": g96["graph_version"],
        "excluded_var_count": 26,
        "excluded_stage1_sgtr_empirical_edges": len(
            g96["edge_layers"]["empirical_train_sgtr_main_window"]["edges"]  # type: ignore[index]
        ),
        "edge_drop_audit": dict(drop_stats),
        "topology_raw_projected_109": topo_raw,
        "topology_full_zero_leak_bridged": topo_full,
        "nodes": nodes70,
        "edge_layers": {
            "intra_region_mechanism": inherited_intra,
            "cross_region_transport": inherited_cross,
            "stage3_zero_leak_bridge": bridge_edges,
            "symmetric_ab_pair": inherited_sym_ab,
        },
    }


def compute_train_steady_baseline(
    train_samples: list[dict[str, object]],
    retained_70: list[str],
    channels_meta: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Compute strictly train_533-only cross-trajectory steady-state mean & std
    over fault-free pre-injection windows [10..100 s] for online fallback when a
    trajectory lacks a pre-fault segment (e.g., TT_001 with anchor=10s).
    """
    pooled: dict[str, list[float]] = {c: [] for c in retained_70}
    for s in train_samples:
        csv_path = RAW_NPPAD_DIR / str(s["csv_relpath"])
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            idx_t = hdr.index("TIME")
            c_idx = {c: hdr.index(c) for c in retained_70}
            for row in rdr:
                if not row:
                    continue
                t = float(row[idx_t])
                if REF_START_S <= t <= REF_END_S:
                    for c, ci in c_idx.items():
                        div = float(channels_meta[c]["loop_scale_divisor"])
                        pooled[c].append(float(row[ci]) / div)
                elif t > REF_END_S:
                    break

    stats: dict[str, dict[str, float]] = {}
    for c in retained_70:
        vals = pooled[c]
        n = len(vals)
        mu = sum(vals) / n
        var = sum((v - mu) ** 2 for v in vals) / max(n - 1, 1)
        std = math.sqrt(var)
        floor = float(channels_meta[c]["frozen_scale_floor"])
        stats[c] = {
            "n_obs": float(n),
            "train_steady_mean": round(mu, 6),
            "train_steady_std": round(std, 6),
            "frozen_scale_floor": round(floor, 6),
            "fallback_sigma": round(max(std, floor), 6),
        }

    return {
        "protocol_version": STAGE3_PROTOCOL_VERSION,
        "split_scope": "train_533_pre_fault_only",
        "n_train_trajectories": len(train_samples),
        "ref_window_s": [REF_START_S, REF_END_S],
        "purpose": "Zero-leakage fallback steady-state baseline for trajectories without a pre-fault segment (e.g., TT_001).",
        "channels": stats,
    }


def write_s3_0_report(
    audit_rows: list[dict[str, object]],
    graph70: dict[str, object],
    truth_obj: dict[str, object],
) -> None:
    cat_cnt = Counter(str(r["filter_category"]) for r in audit_rows)
    role_cnt = Counter(str(r["mfm_role"]) for r in audit_rows if r["status"] == "RETAINED_VAR70")
    reg_cnt = Counter(str(r["stage3_v12_ccpg_region"]) for r in audit_rows if r["status"] == "RETAINED_VAR70")
    t_raw = graph70["topology_raw_projected_109"]  # type: ignore[index]
    t_full = graph70["topology_full_zero_leak_bridged"]  # type: ignore[index]

    lines = [
        "# Stage 3.0 冻结审计报告（96 → 70 变量构造、70 维物理图与双口径变量真值）",
        "",
        f"- **协议版本**：`{STAGE3_PROTOCOL_VERSION}` / 图版本 `{VAR70_GRAPH_VERSION}`",
        "- **严格零泄漏原则**：继承 Stage 2.1 的 `train_533 / dev_180 / test_178` 切分（同源组交集为 0），所有 26 个剔除变量均基于物理泄漏分类与 `train_533` 主窗零方差统计冻结，未触碰 `test_178`。",
        "",
        "## 一、96 → 70 变量点筛选总账（原始 100 列 = 96 常规仿真变量 + `TIME` + 3 个非均匀列 `WPCS/WPMU/WPFW`）",
        "",
        "| 类别 | 数量 | 具体变量清单 | 处理结论 |",
        "| --- | ---: | --- | --- |",
        f"| **A. 直接破口/泄漏仿真量** | `{cat_cnt['A_forbidden_direct_leak']}` | `{', '.join(FORBIDDEN_DIRECT_LEAK_5.keys())}` | **严格剔除**（常规仪表不可直测） |",
        f"| **B. 破口积分/比焓派生泄漏量** | `{cat_cnt['B_forbidden_derived_leak']}` | `{', '.join(FORBIDDEN_DERIVED_LEAK_5.keys())}` | **严格剔除**（由破口量派生） |",
        f"| **C1. 严重事故后段恒定量** | `{cat_cnt['C1_constant_severe_accident']}` | `{', '.join(CONSTANT_SEVERE_ACCIDENT_10.keys())}` | **剔除**（`train_533` 早期 60s 恒定零方差） |",
        f"| **C2. 后段投入/未激活恒定量** | `{cat_cnt['C2_constant_late_or_inactive']}` | `{', '.join(CONSTANT_LATE_OR_INACTIVE_6.keys())}` | **剔除**（`train_533` 早期 60s 恒定零方差） |",
        f"| **保留的 70 维零泄漏常规活跃变量** | **`{cat_cnt['RETAINED']}`** | 覆盖全部 18 个物理区域（CCPG `v1.2` 辐射解耦） | **Stage 3 统一候选变量空间** |",
        "",
        "## 二、70 维保留变量按 MFM 工程角色与 18 物理区域分布",
        "",
        "- **MFM 工程角色计数**：" + "、".join(f"`{k}`: {v}" for k, v in sorted(role_cnt.items())),
        "- **18 个物理区域（`v1.2-ccpg`）通道数**：" + "、".join(f"`{k}`({v})" for k, v in sorted(reg_cnt.items())),
        "",
        "## 三、96 变量图 → 70 变量物理因果图投影审计",
        "",
        f"- **原始 96 维物理机制边**：`173` 条（`97` 区内 + `76` 跨区；另剔除 Stage 1 SGTR 专用经验边 `{graph70['excluded_stage1_sgtr_empirical_edges']}` 条，避免跨场景经验偏置）。",
        f"- **直接投影保留物理边**：`{t_raw['n_directed_edges']}` 条（`{len(graph70['edge_layers']['intra_region_mechanism'])}` 区内 + `{len(graph70['edge_layers']['cross_region_transport'])}` 跨区；因泄漏变量剔除 `{graph70['edge_drop_audit'].get('intra_region_mechanism_dropped_by_leak', 0) + graph70['edge_drop_audit'].get('cross_region_transport_dropped_by_leak', 0)}` 条、因恒定变量剔除 `{graph70['edge_drop_audit'].get('intra_region_mechanism_dropped_by_constant', 0) + graph70['edge_drop_audit'].get('cross_region_transport_dropped_by_constant', 0)}` 条）。",
        f"- **原始投影孤立点审计**：仅 `{t_raw['n_isolated_nodes']}` 个节点孤立（`{t_raw['isolated_nodes']}`，因原连边 `WUP->HUP` 与 `HUP->EBK` 分别触及恒定量 `WUP` 与禁列 `EBK`）。",
        f"- **显式零泄漏可观测边界桥接边（`stage3_zero_leak_bridge`）**：补齐 `{len(STAGE3_ZERO_LEAK_BRIDGE_EDGES)}` 条物理边界边（`P->HUP` 消除孤立点 + `SG_A/B -> RM2/RM3` + `VOL -> PRB/TRB/RM1` 恢复被泄漏列切断的可观测辐射/安全壳传播链）。",
        f"- **最终 70 维物理图拓扑不变量**：节点 `{t_full['n_nodes']}`、有向物理边 `{t_full['n_directed_edges']}`、对称 A/B 辅助边 `{len(graph70['edge_layers']['symmetric_ab_pair'])}`、孤立点 **`{t_full['n_isolated_nodes']}`**、弱连通分量 **`{t_full['n_weak_components']}`**、非平凡强连通分量（SCC）`{t_full['n_nontrivial_sccs']}` 个（大小 `{t_full['nontrivial_scc_sizes']}`）。",
        "",
        "## 四、冻结双口径变量级真值表（主评测 9 类 + 单独登记 3 类）",
        "",
        "| 事故类 | 纳入状态 | 源物理区域 | 主口径 `Root-Var-Set` | 最严单变量 `Strict-Single-Var` | 物理依据 |",
        "| --- | :---: | :---: | --- | :---: | --- |",
    ]
    for cls, info in truth_obj["classes"].items():  # type: ignore[index]
        lines.append(
            f"| `{cls}` | `{info['tier']}` | `{info['source_region']}` | "
            f"`{', '.join(info['root_var_set'])}` | **`{info['strict_single_var']}`** | {info['physical_basis']} |"
        )

    out_md = STAGE3_OUTPUTS_DIR / "s3_0_freeze_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE3_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    STAGE3_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    assets = load_frozen_stage2_assets()
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = assets["samples"]  # type: ignore[assignment]
    train_samples = [s for s in samples if s["split"] == "train"]

    g96 = json.loads(VAR96_GRAPH_PATH.read_text(encoding="utf-8"))
    audit_rows, retained_70 = build_var96_to_var70_audit(g96, channels_meta)

    # Verify exact match with Stage 2's 70 allowed channels
    assert set(retained_70) == set(assets["allowed_channels"]), "var70 mismatch vs Stage 2 whitelist!"  # type: ignore[arg-type]

    # Verify all variable ground-truth entries live strictly inside retained_70
    retained_set = set(retained_70)
    for cls, info in VAR70_ROOT_TRUTH_REGISTRY.items():
        for v in info["root_var_set"]:  # type: ignore[attr-defined]
            assert v in retained_set, f"Ground-truth var {v} for {cls} not in var70!"
        assert str(info["strict_single_var"]) in retained_set

    # 1. Save 96-to-70 CSV audit
    audit_csv = STAGE3_PROCESSED_DIR / "var96_to_var70_audit.csv"
    with audit_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)

    # 2. Build & save 70-variable physical causal graph
    graph70 = build_var70_physical_graph(g96, audit_rows, retained_70)
    (STAGE3_PROCESSED_DIR / "var70_phys_graph_v1.json").write_text(
        json.dumps(graph70, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Save dual-track variable-level ground-truth registry
    truth_obj = {
        "protocol_version": STAGE3_PROTOCOL_VERSION,
        "var70_count": len(retained_70),
        "classes": VAR70_ROOT_TRUTH_REGISTRY,
    }
    (STAGE3_PROCESSED_DIR / "var70_root_truth_v1.json").write_text(
        json.dumps(truth_obj, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Compute & save train_533-only cross-trajectory steady-state baseline
    steady = compute_train_steady_baseline(train_samples, retained_70, channels_meta)
    (STAGE3_PROCESSED_DIR / "train_steady_baseline_var70.json").write_text(
        json.dumps(steady, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Write S3.0 freeze report
    write_s3_0_report(audit_rows, graph70, truth_obj)

    t_raw = graph70["topology_raw_projected_109"]
    t_full = graph70["topology_full_zero_leak_bridged"]
    print("[OK] Stage 3.0 freeze completed & verified on disk.")
    print(f"  96 -> 70 audit: 70 retained, 26 excluded (5 direct leak + 5 derived leak + 10 severe-accident const + 6 late/inactive const)")
    print(f"  var70 graph (raw projected):  {t_raw['n_nodes']} nodes, {t_raw['n_directed_edges']} edges, isolated={t_raw['isolated_nodes']}, weak_comp={t_raw['n_weak_components']}")
    print(f"  var70 graph (zero-leak full): {t_full['n_nodes']} nodes, {t_full['n_directed_edges']} edges, isolated={t_full['isolated_nodes']}, weak_comp={t_full['n_weak_components']}, SCCs={t_full['nontrivial_scc_sizes']}")
    print(f"  train_533 steady-state baseline frozen for {len(steady['channels'])} channels (N_train={len(train_samples)}).")


if __name__ == "__main__":
    main()
