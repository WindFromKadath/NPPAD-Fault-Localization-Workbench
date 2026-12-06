"""Stage 4.2: Homologous-group bootstrap stability selection, prudent orientation,
structural pruning comparison on `dev_180` (ZERO `test_178` access!), frozen sparse
directed / undirected graph export, and standalone unit-checked value-equivalence
matching control.

Strictly follows `docs/stage4/README.md` §3 (S4.2):
  - All bootstrap resampling, stability estimation, orientation, and value-equivalence
    matching run strictly on `train_533` ONLY (`B = 200` group-cluster resamples)
  - Coarse sweep over stability threshold {0.70, 0.80, 0.90}, minimum active groups
    {5, 15, 30}, and transparent pruning modes {P0_raw_stable, P1_scc_acyclic,
    P2_sink_acyclic} runs strictly on `dev_180` ONLY
  - `test_178` is NEVER loaded or touched in S4.2 (reserved for S4.3 regression)
  - Exports frozen sparse directed graphs, undirected edge tables, full edge evidence
    tables, and standalone value-equivalence candidate links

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
    LATE_SAFETY_6,
    RAW_NPPAD_DIR,
    SEVERE_ACCIDENT_10,
    STAGE4_OUTPUTS_DIR,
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

BOOTSTRAP_B = 200
BOOTSTRAP_SEED = 20261206
STABILITY_GRID = (0.70, 0.80, 0.90)
MIN_GROUP_GRID = (5, 15, 30)
MIN_COOC_F1 = 0.10
SAME_FRAME_THR = 0.80
DIR_DOM_THR = 0.60

UNIDIR_ENGINEERING_CONSTRAINTS = frozenset(
    {"directed_forward", "forward_monitoring", "hypothesis_forward_verify_by_data", "severe_forward_verify_by_data"}
)


def load_s4_0_metadata() -> tuple[dict[str, dict[str, str]], dict[tuple[str, str], dict[str, str]]]:
    reg_map: dict[str, dict[str, str]] = {}
    with (STAGE4_PROCESSED_DIR / "measurement_registry.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["in_stage4_pool_86"] == "True":
                reg_map[r["variable"]] = r
    assert len(reg_map) == 86

    audit_map: dict[tuple[str, str], dict[str, str]] = {}
    with (STAGE4_PROCESSED_DIR / "candidate_edge_audit.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            audit_map[(r["source_var"], r["target_var"])] = r
    assert len(audit_map) == 86 * 85
    return reg_map, audit_map


def tarjan_scc(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, int]:
    """Compute Tarjan strongly connected components; returns node -> scc_id."""
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for u, v in edges:
        if u in adj and v in adj:
            adj[u].append(v)

    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    scc_map: dict[str, int] = {}
    scc_id = 0

    def strongconnect(v: str) -> None:
        nonlocal index, scc_id
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc_map[w] = scc_id
                if w == v:
                    break
            scc_id += 1

    for n in nodes:
        if n not in indices:
            strongconnect(n)
    return scc_map


def run_group_bootstrap_on_train533(
    train_cache: list[dict[str, object]],
    var86: list[str],
    window_label: str,
) -> dict[tuple[str, str], dict[str, object]]:
    """Cluster-bootstrap by homologous group_id on train_533 (B=200 replicates).

    Pre-aggregates per-group sufficient statistics (counts of u-breach, v-breach,
    co-active, fwd_all, fwd_strict, rev_all, same_frame) so B=200 resamples across
    all active pairs run in <1.5 seconds in pure Python stdlib!
    """
    n_vars = len(var86)
    group_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(train_cache):
        gid = str(item["sample"]["group_id"])  # type: ignore[index]
        group_to_indices[gid].append(idx)

    groups = sorted(group_to_indices.keys())
    n_groups = len(groups)

    # Extract per-group variable breach counts
    # grp_var_cnt[g_idx][v_idx] = count of trajectories in group g where v breached
    grp_var_cnt: list[list[int]] = [[0] * n_vars for _ in range(n_groups)]
    var_total_cnt: list[int] = [0] * n_vars

    # Pre-store onset steps per group for fast pairwise aggregation
    grp_onsets: list[list[list[int]]] = []
    for gi, gid in enumerate(groups):
        g_rows: list[list[int]] = []
        for ti in group_to_indices[gid]:
            os_map: dict[str, int] = train_cache[ti]["onset_step"]  # type: ignore[assignment]
            arr = [os_map[v] if os_map[v] < NO_BREACH_STEP else -1 for v in var86]
            g_rows.append(arr)
            for vi, k in enumerate(arr):
                if k != -1:
                    grp_var_cnt[gi][vi] += 1
                    var_total_cnt[vi] += 1
        grp_onsets.append(g_rows)

    active_v = [vi for vi in range(n_vars) if var_total_cnt[vi] > 0]
    print(f"[S4.2] {window_label}: {n_groups} homologous train groups, {len(active_v)}/86 active vars; running B={BOOTSTRAP_B} cluster bootstrap...")

    # Pre-generate B group weight vectors (deterministic seed)
    rng = random.Random(BOOTSTRAP_SEED + (0 if window_label == "short_60s" else 1000))
    boot_weights: list[list[int]] = []
    boot_var_totals: list[list[int]] = []
    for _ in range(BOOTSTRAP_B):
        w = [0] * n_groups
        for _ in range(n_groups):
            w[rng.randrange(n_groups)] += 1
        boot_weights.append(w)
        vt = [0] * n_vars
        for gi, mult in enumerate(w):
            if mult:
                row = grp_var_cnt[gi]
                for vi in active_v:
                    if row[vi]:
                        vt[vi] += mult * row[vi]
        boot_var_totals.append(vt)

    # Evaluate every active ordered pair (ui, vi)
    pair_stats: dict[tuple[str, str], dict[str, object]] = {}

    for ui in active_v:
        u = var86[ui]
        for vi in active_v:
            if ui == vi:
                continue
            v = var86[vi]

            # Per-group sparse tuple list: (gi, co_t, fwd_all, fwd_strict, rev_all, same_f)
            g_tuples: list[tuple[int, int, int, int, int, int]] = []
            tot_co = tot_fwd = tot_fwds = tot_rev = tot_same = 0
            for gi in range(n_groups):
                if grp_var_cnt[gi][ui] == 0 or grp_var_cnt[gi][vi] == 0:
                    continue
                co = fa = fs = ra = sf = 0
                for arr in grp_onsets[gi]:
                    ku, kv = arr[ui], arr[vi]
                    if ku != -1 and kv != -1:
                        co += 1
                        if ku == kv:
                            sf += 1
                        elif kv > ku:
                            fa += 1
                            if kv - ku <= LAG_CAP_STEPS:
                                fs += 1
                        else:
                            ra += 1
                if co > 0:
                    g_tuples.append((gi, co, fa, fs, ra, sf))
                    tot_co += co
                    tot_fwd += fa
                    tot_fwds += fs
                    tot_rev += ra
                    tot_same += sf

            if not g_tuples:
                continue

            full_grps = len(g_tuples)
            full_f1 = 2.0 * tot_co / (var_total_cnt[ui] + var_total_cnt[vi])
            full_same_ratio = tot_same / tot_co
            full_nonsame = tot_fwd + tot_rev
            full_fwd_ratio = (tot_fwd / full_nonsame) if full_nonsame > 0 else 0.5

            # Bootstrap counts for each g_min in MIN_GROUP_GRID
            assoc_hits = {gm: 0 for gm in MIN_GROUP_GRID}
            dir_hits = {gm: 0 for gm in MIN_GROUP_GRID}

            for b in range(BOOTSTRAP_B):
                w = boot_weights[b]
                co_b = fa_b = fs_b = ra_b = sf_b = grp_slots_b = 0
                for gi, co, fa, fs, ra, sf in g_tuples:
                    mult = w[gi]
                    if mult:
                        grp_slots_b += mult
                        co_b += mult * co
                        fa_b += mult * fa
                        fs_b += mult * fs
                        ra_b += mult * ra
                        sf_b += mult * sf
                if co_b == 0:
                    continue
                denom_b = boot_var_totals[b][ui] + boot_var_totals[b][vi]
                f1_b = (2.0 * co_b / denom_b) if denom_b > 0 else 0.0
                if f1_b < MIN_COOC_F1:
                    continue

                sr_b = sf_b / co_b
                ns_b = fa_b + ra_b
                is_dir_b = (
                    (sr_b < SAME_FRAME_THR)
                    and (fs_b >= 3)
                    and (ns_b >= 3)
                    and (fa_b > ra_b)
                    and (fa_b / ns_b >= DIR_DOM_THR)
                )

                for gm in MIN_GROUP_GRID:
                    if grp_slots_b >= gm:
                        assoc_hits[gm] += 1
                        if is_dir_b:
                            dir_hits[gm] += 1

            pair_stats[(u, v)] = {
                "co_traj": tot_co,
                "co_groups": full_grps,
                "fwd_all": tot_fwd,
                "fwd_strict": tot_fwds,
                "rev_all": tot_rev,
                "same_frame": tot_same,
                "same_ratio": round(full_same_ratio, 4),
                "fwd_ratio": round(full_fwd_ratio, 4),
                "cooc_f1": round(full_f1, 4),
                "assoc_stab": {gm: round(assoc_hits[gm] / BOOTSTRAP_B, 4) for gm in MIN_GROUP_GRID},
                "dir_stab": {gm: round(dir_hits[gm] / BOOTSTRAP_B, 4) for gm in MIN_GROUP_GRID},
            }

    return pair_stats


def build_oriented_and_pruned_graph(
    pair_stats: dict[tuple[str, str], dict[str, object]],
    audit_map: dict[tuple[str, str], dict[str, str]],
    reg_map: dict[str, dict[str, str]],
    var86: list[str],
    space_key: str,
    tau_stab: float,
    g_min: int,
    pruning_mode: str,
) -> dict[str, object]:
    """Construct directed graph + undirected edge set from train_533 bootstrap evidence."""
    def allowed_in_space(u: str, v: str) -> bool:
        dec = audit_map[(u, v)]["decision"]
        if space_key == "full_unconstrained_86":
            return True
        if space_key == "not_explicit_forbidden":
            return dec != "exclude_explicit_forbidden"
        if space_key == "main_skeleton_only":
            return dec == "allow_main_skeleton"
        if space_key == "main_skeleton_plus_hyp":
            return dec in ("allow_main_skeleton", "allow_accident_hypothesis_control")
        raise ValueError(space_key)

    use_engineering_orient = space_key in ("main_skeleton_only", "main_skeleton_plus_hyp")

    directed_temporal: list[tuple[str, str]] = []
    directed_engineering: list[tuple[str, str]] = []
    undirected_pairs: set[tuple[str, str]] = set()
    edge_records: list[dict[str, object]] = []

    for (u, v), st in pair_stats.items():
        if not allowed_in_space(u, v):
            continue
        a_stab = float(st["assoc_stab"][g_min])  # type: ignore[index]
        d_stab = float(st["dir_stab"][g_min])    # type: ignore[index]
        if a_stab < tau_stab:
            continue

        aud = audit_map[(u, v)]
        dc = aud["direction_constraint"]
        rev_allowed = allowed_in_space(v, u)
        sr = float(st["same_ratio"])
        rev_all = int(st["rev_all"])

        if d_stab >= tau_stab:
            orient = "directed_by_temporal_bootstrap"
            directed_temporal.append((u, v))
        elif (
            use_engineering_orient
            and (dc in UNIDIR_ENGINEERING_CONSTRAINTS)
            and (not rev_allowed)
            and (sr >= SAME_FRAME_THR or rev_all == 0)
        ):
            orient = "directed_by_engineering_unidir"
            directed_engineering.append((u, v))
        else:
            orient = "undirected_co_response"
            undirected_pairs.add((min(u, v), max(u, v)))

        edge_records.append(
            {
                "u": u, "v": v,
                "u_region": reg_map[u]["region_id"],
                "v_region": reg_map[v]["region_id"],
                "skeleton_decision": aud["decision"],
                "direction_constraint": dc,
                "orientation_source": orient,
                "co_groups": st["co_groups"],
                "cooc_f1": st["cooc_f1"],
                "same_ratio": sr,
                "assoc_stab": a_stab,
                "dir_stab": d_stab,
                "dir_consistency": round(d_stab / max(a_stab, 1e-9), 4),
            }
        )

    raw_directed = directed_temporal + directed_engineering

    # Apply structural pruning mode
    if pruning_mode == "P0_raw_stable":
        final_edges = list(raw_directed)
    elif pruning_mode == "P1_scc_acyclic":
        scc = tarjan_scc(var86, raw_directed)
        final_edges = [(u, v) for (u, v) in raw_directed if scc[u] != scc[v]]
    elif pruning_mode == "P2_sink_acyclic":
        # Pure instrumentation/boundary sink role (known in S4.0 registry, ZERO accident labels!):
        # retain directed edges into passive RAD_ENV monitors/dose or CONT boundary states,
        # and ensure acyclicity via Tarjan SCC removal.
        sink_regions = {"RAD_ENV", "CONT"}
        sink_filtered = [(u, v) for (u, v) in raw_directed if reg_map[v]["region_id"] in sink_regions]
        scc = tarjan_scc(var86, sink_filtered)
        final_edges = [(u, v) for (u, v) in sink_filtered if scc[u] != scc[v]]
    else:
        raise ValueError(pruning_mode)

    final_set = set(final_edges)
    scc_final = tarjan_scc(var86, final_edges)
    scc_sizes = sorted([c for c in Counter(scc_final.values()).values() if c > 1], reverse=True)

    return {
        "directed_edges": sorted(final_set),
        "n_directed_raw": len(raw_directed),
        "n_directed_temporal": len(directed_temporal),
        "n_directed_engineering": len(directed_engineering),
        "n_directed_final": len(final_set),
        "n_undirected": len(undirected_pairs),
        "undirected_edges": sorted(undirected_pairs),
        "nontrivial_scc_sizes": scc_sizes,
        "edge_records": [r for r in edge_records if (r["u"], r["v"]) in final_set or r["orientation_source"] == "undirected_co_response"],
    }


def run_value_equivalence_control(
    train_samples: list[dict[str, object]],
    var86: list[str],
    reg_map: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    """Standalone Value-Equivalence Matching control (docs/stage4/README.md S4.2).

    Strictly limited to variable pairs with verified identical `unit` AND identical
    `physical_quantity` (after documented PCTRAN Fig. 2 loop_scale_divisor scaling).
    """
    # Group candidate pairs by (unit, physical_quantity)
    by_dim: dict[tuple[str, str], list[str]] = defaultdict(list)
    for v in var86:
        unit = reg_map[v]["unit"]
        pqty = reg_map[v]["physical_quantity"]
        if unit and pqty:
            by_dim[(unit, pqty)].append(v)

    compat_pairs: list[tuple[str, str, str, str]] = []
    for (unit, pqty), members in sorted(by_dim.items()):
        if len(members) < 2:
            continue
        ms = sorted(members)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                compat_pairs.append((ms[i], ms[j], unit, pqty))

    # Pool standardized-by-loop-divisor physical trajectories on train_533 (60 s main window)
    # Using every 5th trajectory (107 stratified trajectories across all 9 classes) or all 533
    # Pure Python over 533 trajectories x 6 points = 3,198 points per variable -> super fast!
    needed_vars = sorted({v for u, w, _, _ in compat_pairs for v in (u, w)})
    divs = {v: float(reg_map[v]["loop_scale_divisor"]) for v in needed_vars}
    series_all: dict[str, list[float]] = {v: [] for v in needed_vars}
    series_prev: dict[str, list[float]] = {v: [] for v in needed_vars}
    series_next: dict[str, list[float]] = {v: [] for v in needed_vars}

    for s in train_samples:
        csv_path = RAW_NPPAD_DIR / str(s["csv_relpath"])
        anchor = float(s["anchor_time_s"])
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if float(r["TIME"]) >= anchor - 1e-6][:6]
        for v in needed_vars:
            d = divs[v]
            vals = [float(r[v]) / d for r in rows]
            series_all[v].extend(vals)
            if len(vals) >= 2:
                series_prev[v].extend(vals[:-1])
                series_next[v].extend(vals[1:])

    out: list[dict[str, object]] = []
    for u, v, unit, pqty in compat_pairs:
        su, sv = series_all[u], series_all[v]
        mean_scale = max(1e-4, 0.5 * (sum(abs(x) for x in su) + sum(abs(x) for x in sv)) / len(su))
        mad0 = sum(abs(a - b) for a, b in zip(su, sv)) / len(su)
        rel_diff0 = mad0 / mean_scale

        # Lag-1 directional value equivalence: u(t) vs v(t+1) and v(t) vs u(t+1)
        mad_uv = sum(abs(a - b) for a, b in zip(series_prev[u], series_next[v])) / len(series_prev[u])
        mad_vu = sum(abs(a - b) for a, b in zip(series_prev[v], series_next[u])) / len(series_prev[v])
        rel_uv = mad_uv / mean_scale
        rel_vu = mad_vu / mean_scale

        # Pearson correlation
        mu_u = sum(su) / len(su)
        mu_v = sum(sv) / len(sv)
        du = [x - mu_u for x in su]
        dv = [x - mu_v for x in sv]
        nu = math.sqrt(sum(x * x for x in du))
        nv = math.sqrt(sum(x * x for x in dv))
        r0 = (sum(a * b for a, b in zip(du, dv)) / (nu * nv)) if (nu > 1e-12 and nv > 1e-12) else 0.0

        # Matched if both signals are genuinely dynamic (non-constant), relative physical difference <= 5% AND correlation >= 0.90
        matched = (nu > 1e-6 and nv > 1e-6) and (rel_diff0 <= 0.05) and (r0 >= 0.90)
        if matched:
            ru, rv = reg_map[u]["region_id"], reg_map[v]["region_id"]
            if ru == rv:
                relation_type = "same_region_redundant_sensor"
            elif reg_map[u]["side"] in ("A", "B") and reg_map[v]["side"] in ("A", "B") and reg_map[u]["side"] != reg_map[v]["side"]:
                relation_type = "symmetric_loop_mirror_AB"
            else:
                relation_type = "cross_region_conservation_link"
            out.append(
                {
                    "var_u": u, "var_v": v,
                    "region_u": ru, "region_v": rv,
                    "unit": unit, "physical_quantity": pqty,
                    "divisor_u": divs[u], "divisor_v": divs[v],
                    "rel_diff_lag0": round(rel_diff0, 5),
                    "rel_diff_u_to_v_lag1": round(rel_uv, 5),
                    "rel_diff_v_to_u_lag1": round(rel_vu, 5),
                    "corr_lag0": round(r0, 4),
                    "relation_type": relation_type,
                }
            )
    return sorted(out, key=lambda x: (float(x["rel_diff_lag0"]), -float(x["corr_lag0"])))


def main() -> None:
    STAGE4_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    STAGE4_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # STRICT ZERO-TEST-PEEKING: only train_533 and dev_180 are loaded in S4.2!
    var86, var70, scales, truth_classes = load_stage4_scales_and_truth()
    reg_map, audit_map = load_s4_0_metadata()
    train_samples = load_split_samples("train")
    dev_samples = load_split_samples("dev")
    assert len(train_samples) == 533 and len(dev_samples) == 180

    # Pre-extract train_533 (60s + 600s) and dev_180 (60s)
    train_cache_60 = preextract_window_cache(train_samples, var86, scales, 6)
    train_cache_600 = preextract_window_cache(train_samples, var86, scales, 50)
    dev_cache_60 = preextract_window_cache(dev_samples, var86, scales, 6)

    # Step 1: Homologous-group bootstrap stability on train_533 (60s & 600s)
    stats_60 = run_group_bootstrap_on_train533(train_cache_60, var86, "short_60s")
    stats_600 = run_group_bootstrap_on_train533(train_cache_600, var86, "long_600s")

    # No-graph V-E5-LagCap baseline on dev_180 (for selection reference)
    dev_nograph = summarize_preds(
        rank_with_ve5_lagcap(dev_cache_60, var86, truth_classes, [], use_graph=False, use_priors=True)
    )
    print(f"[S4.2] dev_180 No-Graph (with MFM priors) baseline: Strict Hit@1 = {dev_nograph['hit1_strict']:.4f}, MRR = {dev_nograph['mrr_strict']:.4f}")

    # Step 2: Coarse dev_180 sweep across spaces x stability thresholds x min_groups x pruning modes
    spaces = ("full_unconstrained_86", "not_explicit_forbidden", "main_skeleton_only", "main_skeleton_plus_hyp")
    pruning_modes = ("P0_raw_stable", "P1_scc_acyclic", "P2_sink_acyclic")

    sweep_rows: list[dict[str, object]] = []
    best_per_space_mode: dict[tuple[str, str], dict[str, object]] = {}

    for sp in spaces:
        for pm in pruning_modes:
            best_rec: dict[str, object] | None = None
            for tau_s in STABILITY_GRID:
                for gm in MIN_GROUP_GRID:
                    gobj = build_oriented_and_pruned_graph(stats_60, audit_map, reg_map, var86, sp, tau_s, gm, pm)
                    preds = rank_with_ve5_lagcap(
                        dev_cache_60, var86, truth_classes, gobj["directed_edges"], use_graph=True, use_priors=True
                    )
                    m = summarize_preds(preds)
                    rec = {
                        "space": sp,
                        "pruning_mode": pm,
                        "tau_stab": tau_s,
                        "g_min": gm,
                        "n_directed_raw": gobj["n_directed_raw"],
                        "n_directed_temporal": gobj["n_directed_temporal"],
                        "n_directed_engineering": gobj["n_directed_engineering"],
                        "n_directed_final": gobj["n_directed_final"],
                        "n_undirected": gobj["n_undirected"],
                        "nontrivial_scc": gobj["nontrivial_scc_sizes"],
                        "dev_hit1_strict": m["hit1_strict"],
                        "dev_hit1_set": m["hit1_set"],
                        "dev_hit3_set": m["hit3_set"],
                        "dev_mrr_strict": m["mrr_strict"],
                    }
                    sweep_rows.append(rec)
                    # Select best on dev_180: highest strict Hit@1, then highest MRR, then sparser graph
                    if best_rec is None or (
                        rec["dev_hit1_strict"], rec["dev_mrr_strict"], -rec["n_directed_final"]
                    ) > (
                        best_rec["dev_hit1_strict"], best_rec["dev_mrr_strict"], -best_rec["n_directed_final"]
                    ):
                        best_rec = rec
            assert best_rec is not None
            best_per_space_mode[(sp, pm)] = best_rec

    # Freeze one selected global (tau_stab, g_min) per space/mode from dev_180 and export frozen graphs!
    # Also export 600s long-window graphs under the EXACT same frozen (tau_stab, g_min) for long-vs-short audit.
    frozen_graphs_60s: dict[str, object] = {}
    frozen_graphs_600s: dict[str, object] = {}
    long_vs_short_diffs: dict[str, dict[str, object]] = {}

    for sp in spaces:
        for pm in pruning_modes:
            cfg = best_per_space_mode[(sp, pm)]
            key = f"{sp}__{pm}"
            g60 = build_oriented_and_pruned_graph(
                stats_60, audit_map, reg_map, var86, sp, float(cfg["tau_stab"]), int(cfg["g_min"]), pm
            )
            g600 = build_oriented_and_pruned_graph(
                stats_600, audit_map, reg_map, var86, sp, float(cfg["tau_stab"]), int(cfg["g_min"]), pm
            )
            e60 = set(g60["directed_edges"])
            e600 = set(g600["directed_edges"])
            added_600 = sorted(e600 - e60)
            dropped_600 = sorted(e60 - e600)
            frozen_graphs_60s[key] = {
                "selected_on_dev180": cfg,
                "directed_edges": g60["directed_edges"],
                "undirected_edges": g60["undirected_edges"],
                "n_directed_final": g60["n_directed_final"],
                "n_undirected": g60["n_undirected"],
                "nontrivial_scc_sizes": g60["nontrivial_scc_sizes"],
                "edge_records": g60["edge_records"],
            }
            frozen_graphs_600s[key] = {
                "selected_on_dev180": cfg,
                "directed_edges": g600["directed_edges"],
                "undirected_edges": g600["undirected_edges"],
                "n_directed_final": g600["n_directed_final"],
                "n_undirected": g600["n_undirected"],
                "nontrivial_scc_sizes": g600["nontrivial_scc_sizes"],
            }
            long_vs_short_diffs[key] = {
                "n_60s": len(e60),
                "n_600s": len(e600),
                "n_added_in_600s": len(added_600),
                "n_dropped_in_600s": len(dropped_600),
                "added_late_var_edges": [
                    f"{u}->{v}" for (u, v) in added_600
                    if (u in (LATE_SAFETY_6 | SEVERE_ACCIDENT_10)) or (v in (LATE_SAFETY_6 | SEVERE_ACCIDENT_10))
                ],
                "sample_added_600s": [f"{u}->{v}" for (u, v) in added_600[:15]],
            }

    # Pick the primary frozen Stage 4.2 graph on dev_180 for both `main_skeleton_only` and `main_skeleton_plus_hyp`
    # Export detailed CSV tables for the primary frozen `main_skeleton_plus_hyp__P2_sink_acyclic` and `main_skeleton_only__P2_sink_acyclic`
    for export_key in (
        "main_skeleton_only__P2_sink_acyclic",
        "main_skeleton_plus_hyp__P2_sink_acyclic",
        "full_unconstrained_86__P2_sink_acyclic",
    ):
        gobj = frozen_graphs_60s[export_key]
        recs = gobj["edge_records"]  # type: ignore[index]
        if recs:
            p = STAGE4_OUTPUTS_DIR / f"s4_2_edges_{export_key}.csv"
            with p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
                w.writeheader()
                w.writerows(recs)

    # Step 3: Standalone Value-Equivalence Matching Control (strictly on train_533)
    print("[S4.2] Running standalone unit-checked Value-Equivalence Matching control on train_533...")
    veq_rows = run_value_equivalence_control(train_samples, var86, reg_map)
    veq_path = STAGE4_OUTPUTS_DIR / "s4_2_value_equiv_candidates.csv"
    if veq_rows:
        with veq_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(veq_rows[0].keys()))
            w.writeheader()
            w.writerows(veq_rows)

    # Save frozen graphs bundle to data/processed/stage4/ for S4.3 (test_178 regression)
    frozen_bundle = {
        "protocol_version": STAGE4_PROTOCOL_VERSION,
        "bootstrap_B": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "train_only_graph_learning": True,
        "dev180_only_selection": True,
        "test178_touched": False,
        "dev180_nograph_with_priors": dev_nograph,
        "best_per_space_and_pruning_on_dev180": {
            f"{sp}__{pm}": rec for (sp, pm), rec in best_per_space_mode.items()
        },
        "frozen_graphs_60s": {
            k: {fk: fv for fk, fv in v.items() if fk != "edge_records"}
            for k, v in frozen_graphs_60s.items()
        },
        "frozen_graphs_600s": frozen_graphs_600s,
        "long_vs_short_diffs": long_vs_short_diffs,
        "value_equivalence_summary": {
            "n_matched_pairs": len(veq_rows),
            "by_relation_type": dict(Counter(r["relation_type"] for r in veq_rows)),
            "top_matches": veq_rows[:20],
        },
    }
    (STAGE4_PROCESSED_DIR / "s4_2_frozen_graphs.json").write_text(
        json.dumps(frozen_bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (STAGE4_OUTPUTS_DIR / "s4_2_dev_sweep.json").write_text(
        json.dumps({"dev_nograph": dev_nograph, "sweep": sweep_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Write human-readable S4.2 acceptance report
    lines = [
        "# Stage 4.2 验收报告 — 同源组自举稳定筛边、审慎定向、剪切对比与值等价对照",
        "",
        f"- **协议版本**：`{STAGE4_PROTOCOL_VERSION}` / 自举重采样次数 `B = {BOOTSTRAP_B}`（固定种子 `{BOOTSTRAP_SEED}`，按 `train_533` 同源严重度组整组有放回抽样）。",
        "- **零测试泄漏纪律**：全部边稳定性、定向与值等价匹配仅在 **`train_533`** 上计算；门槛粗扫（`τ_stab ∈ {0.70, 0.80, 0.90}`, `g_min ∈ {5, 15, 30}`）与剪切模式选择仅在 **`dev_180`** 上完成；**`test_178` 全程未加载**（留待 `S4.3` 一次性同口径回归）。",
        f"- **`dev_180` 无图对照（同 MFM 先验，86 维 6pt）**：`Strict Hit@1 = {dev_nograph['hit1_strict']:.4f}`、`MRR = {dev_nograph['mrr_strict']:.4f}`。",
        "",
        "---",
        "",
        "## 一、四空间 × 三种剪切模式在 `dev_180` 上的最优冻结配置总表（60 s 建图 → 6pt 排序）",
        "",
        "| 候选空间 | 剪切模式 | `dev` 选定 (`τ_stab`, `g_min`) | 有向边数（时序 / 工程 → 终态） | 未定向边数 | 终态非平凡 SCC | `dev_180 Strict Hit@1` | `dev_180 Hit@3 / MRR` |",
        "| --- | --- | :---: | :---: | ---: | :---: | ---: | :---: |",
    ]
    for sp in spaces:
        for pm in pruning_modes:
            r = best_per_space_mode[(sp, pm)]
            scc_txt = str(r["nontrivial_scc"]) if r["nontrivial_scc"] else "DAG (0 环)"
            lines.append(
                f"| `{sp}` | `{pm}` | `({r['tau_stab']:.2f}, {r['g_min']})` | "
                f"`{r['n_directed_temporal']} + {r['n_directed_engineering']} →` **{r['n_directed_final']}** | "
                f"`{r['n_undirected']}` | `{scc_txt}` | **`{r['dev_hit1_strict']:.4f}`** | "
                f"`{r['dev_hit3_set']:.4f} / {r['dev_mrr_strict']:.4f}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、60 s 短窗 vs 600 s 长窗冻结边集差异核对（采用相同 `dev_180` 冻结门槛）",
            "",
            "| 空间 × 剪切模式 | `60 s` 边数 | `600 s` 边数 | 长窗新增 / 减少 | 长窗新增晚期测点边 |",
            "| --- | ---: | ---: | :---: | --- |",
        ]
    )
    for sp in spaces:
        for pm in ("P1_scc_acyclic", "P2_sink_acyclic"):
            k = f"{sp}__{pm}"
            d = long_vs_short_diffs[k]
            late_txt = ", ".join(d["added_late_var_edges"]) if d["added_late_var_edges"] else "无"
            lines.append(
                f"| `{k}` | `{d['n_60s']}` | `{d['n_600s']}` | `+{d['n_added_in_600s']} / -{d['n_dropped_in_600s']}` | `{late_txt}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、独立对照：同量纲/同倍率值等价匹配（对标川大第 10 页，仅限 `train_533`）",
            "",
            f"- 经严格同单位（`unit`）+ 同物理量（`physical_quantity`）+ 已知环路倍率（`1x / 2x / 3x`）核对后，共检出 **`{len(veq_rows)}`** 对满足相对差 `≤ 5%` 且 `r ≥ 0.90` 的值等价候选连线，按关系类型分布：`{dict(Counter(r['relation_type'] for r in veq_rows))}`。",
            "",
            "| 信号对 (`u ↔ v`) | 区域对 | 物理量 (`单位`) | 倍率 (`u / v`) | 相对差 (`lag0`) | `r (lag0)` | 关系性质 |",
            "| --- | --- | --- | :---: | ---: | ---: | --- |",
        ]
    )
    for r in veq_rows[:15]:
        lines.append(
            f"| `{r['var_u']} ↔ {r['var_v']}` | `{r['region_u']} ↔ {r['region_v']}` | "
            f"`{r['physical_quantity']}` (`{r['unit']}`) | `{r['divisor_u']:.0f}x / {r['divisor_v']:.0f}x` | "
            f"`{r['rel_diff_lag0']:.4f}` | `{r['corr_lag0']:.4f}` | `{r['relation_type']}` |"
        )

    rep_path = STAGE4_OUTPUTS_DIR / "s4_2_stability_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[OK] Stage 4.2 completed (train_533 bootstrap + dev_180 sweep ONLY; test_178 untouched).")
    print("\n=== dev_180 Best Frozen Results per Space x Pruning Mode ===")
    for sp in spaces:
        for pm in pruning_modes:
            r = best_per_space_mode[(sp, pm)]
            print(
                f"  {sp:24s} | {pm:16s} | thr=({r['tau_stab']:.2f},{r['g_min']:2d}) | "
                f"E={r['n_directed_final']:3d} (undir={r['n_undirected']:3d}) | "
                f"dev Strict H@1={r['dev_hit1_strict']:.4f} MRR={r['dev_mrr_strict']:.4f}"
            )
    print(f"\n=== Value-Equivalence Control: {len(veq_rows)} pairs -> {dict(Counter(r['relation_type'] for r in veq_rows))} ===")


if __name__ == "__main__":
    main()
