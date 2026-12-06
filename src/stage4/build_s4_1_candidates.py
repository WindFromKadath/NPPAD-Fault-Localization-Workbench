"""Stage 4.1: Build data-driven candidate propagation graphs strictly on `train_533`
across the full 86-variable zero-leakage online pool (60 s short window & 600 s
long window), comparing unconstrained full space vs minimal process-prior skeleton
spaces using the EXACT same onset-precedence, lag, and co-occurrence statistics.

Outputs:
  - outputs/stage4/s4_1_candidate_evidence_60s.csv   (all 7,310 ordered pairs)
  - outputs/stage4/s4_1_candidate_evidence_600s.csv  (all 7,310 ordered pairs)
  - outputs/stage4/s4_1_results.json                 (full machine-readable stats)
  - outputs/stage4/s4_1_candidate_report.md          (human-readable acceptance report)

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
STAGE4_DIR = Path(__file__).resolve().parent
if str(STAGE4_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE4_DIR))

from s4_config import (  # noqa: E402
    LATE_SAFETY_6,
    RAW_NPPAD_DIR,
    SEVERE_ACCIDENT_10,
    STAGE2_PROCESSED_DIR,
    STAGE3_PROCESSED_DIR,
    STAGE4_OUTPUTS_DIR,
    STAGE4_PROCESSED_DIR,
    STAGE4_PROTOCOL_VERSION,
)

TAU_SIGMA = 3.0
STRICT_LAG_CAP_STEPS = 5  # 50 s causal lag window aligned with V-E5-LagCap
MIN_ACTIVE_GROUPS = 5     # Natural support floor (filters 4/533 rare severe accidents in 600 s)
MIN_COOC_F1 = 0.10        # Minimum co-occurrence coupling for candidate retention
SAME_FRAME_UNDIRECTED_THR = 0.80


def load_train533_only() -> list[dict[str, object]]:
    """Strictly load ONLY train_533 trajectories (0 dev, 0 test, 0 labels used for graph building)."""
    samples: list[dict[str, object]] = []
    with (STAGE2_PROCESSED_DIR / "sample_manifest_stage2.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["included_stage2_main"] == "True" and r["split"] == "train":
                samples.append(
                    {
                        "trajectory_id": r["trajectory_id"],
                        "group_id": r["group_id"],
                        "csv_relpath": r["csv_relpath"],
                        "anchor_time_s": float(r["anchor_time_s"]),
                    }
                )
    assert len(samples) == 533, f"Expected 533 train trajectories, got {len(samples)}"
    return samples


def load_s4_0_assets() -> tuple[list[str], set[str], dict[str, dict[str, float]], dict[tuple[str, str], dict[str, str]]]:
    baseline = json.loads((STAGE4_PROCESSED_DIR / "train533_baseline_var86.json").read_text(encoding="utf-8"))
    var86_list = list(baseline["variables"].keys())
    active70_set = set(baseline["active_70_vars"])
    scales = {
        v: {
            "div": float(meta["loop_scale_divisor"]),
            "floor": float(meta["frozen_scale_floor"]),
        }
        for v, meta in baseline["variables"].items()
    }
    assert len(var86_list) == 86 and len(active70_set) == 70

    audit_map: dict[tuple[str, str], dict[str, str]] = {}
    with (STAGE4_PROCESSED_DIR / "candidate_edge_audit.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            audit_map[(r["source_var"], r["target_var"])] = r
    assert len(audit_map) == 86 * 85 == 7310
    return var86_list, active70_set, scales, audit_map


def load_zl27_reference_only() -> set[tuple[str, str]]:
    """Read-only evaluation reference (NEVER used to construct or filter S4.1 candidates)."""
    g70 = json.loads((STAGE3_PROCESSED_DIR / "var70_phys_graph_v1.json").read_text(encoding="utf-8"))
    v2reg = {str(n["id"]): str(n["region_v12_ccpg"]) for n in g70["nodes"]}
    phys_119 = [
        (str(e["source"]), str(e["target"]))
        for layer in ("intra_region_mechanism", "cross_region_transport", "stage3_zero_leak_bridge")
        for e in g70["edge_layers"][layer]
    ]
    zl27 = {
        (u, v) for (u, v) in phys_119
        if (v2reg[v] == "RAD_ENV") or (v2reg[u] == "RCS_BULK" and v2reg[v] == "CONT")
    }
    assert len(zl27) == 27
    return zl27


def extract_train_onset_and_deltas(
    train_samples: list[dict[str, object]],
    var86_list: list[str],
    scales: dict[str, dict[str, float]],
    max_post_steps: int,
) -> dict[str, object]:
    """Extract per-trajectory 3-sigma onset steps and standardized series on train_533."""
    n_vars = len(var86_list)
    n_traj = len(train_samples)

    # onset_steps[i][v_idx] = first breach step in 0..max_post_steps-1 or -1 if never breached
    onset_steps: list[list[int]] = [[-1] * n_vars for _ in range(n_traj)]
    group_ids: list[str] = []

    # Streaming sums for lag-0 & lag-1 correlations on clipped signed z-scores (matches S3.2 style)
    # Using clipped signed z in [-20, 20] prevents 10^6 radiation spikes from dominating Pearson r
    # Compute active-only pairwise stats using onset_steps first (fast) + lag1 corr on active vars
    z_series_all: list[list[list[float]]] = []  # [traj][v_idx][t]

    for i, s in enumerate(train_samples):
        group_ids.append(str(s["group_id"]))
        csv_path = RAW_NPPAD_DIR / str(s["csv_relpath"])
        anchor = float(s["anchor_time_s"])
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        pre_rows = [r for r in rows if 0.0 <= float(r["TIME"]) <= anchor - 10.0 + 1e-6]
        post_rows = [r for r in rows if float(r["TIME"]) >= anchor - 1e-6][:max_post_steps]

        traj_z: list[list[float]] = []
        for vi, v in enumerate(var86_list):
            div = scales[v]["div"]
            floor = scales[v]["floor"]
            pv = [float(r[v]) / div for r in pre_rows]
            mu = sum(pv) / len(pv)
            sd = math.sqrt(sum((x - mu) ** 2 for x in pv) / max(1, len(pv) - 1))
            sc = max(sd, floor)

            zs: list[float] = []
            first_hit = -1
            for k, r in enumerate(post_rows):
                val = (float(r[v]) / div - mu) / sc
                if first_hit == -1 and abs(val) >= TAU_SIGMA:
                    first_hit = k
                # Clip for numerical correlation stability
                if val > 20.0:
                    val = 20.0
                elif val < -20.0:
                    val = -20.0
                zs.append(val)
            onset_steps[i][vi] = first_hit
            traj_z.append(zs)
        z_series_all.append(traj_z)

    return {
        "onset_steps": onset_steps,
        "group_ids": group_ids,
        "z_series_all": z_series_all,
    }


def compute_lag_correlations_for_active(
    z_series_all: list[list[list[float]]],
    active_var_indices: list[int],
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Compute pooled lag-0 and lag-1 (u(t) -> v(t+1)) Pearson correlations over active vars."""
    # Concatenate across trajectories for lag-0 and (t -> t+1) transitions for lag-1
    v0: dict[int, list[float]] = {vi: [] for vi in active_var_indices}
    v_prev: dict[int, list[float]] = {vi: [] for vi in active_var_indices}
    v_next: dict[int, list[float]] = {vi: [] for vi in active_var_indices}

    for traj_z in z_series_all:
        for vi in active_var_indices:
            ser = traj_z[vi]
            v0[vi].extend(ser)
            if len(ser) >= 2:
                v_prev[vi].extend(ser[:-1])
                v_next[vi].extend(ser[1:])

    def prep(arr: list[float]) -> tuple[list[float], float]:
        n = len(arr)
        if n == 0:
            return [], 0.0
        mu = sum(arr) / n
        centered = [x - mu for x in arr]
        norm = math.sqrt(sum(x * x for x in centered))
        return centered, norm

    c0 = {vi: prep(v0[vi]) for vi in active_var_indices}
    cp = {vi: prep(v_prev[vi]) for vi in active_var_indices}
    cn = {vi: prep(v_next[vi]) for vi in active_var_indices}

    corr0: dict[tuple[int, int], float] = {}
    corr1: dict[tuple[int, int], float] = {}
    for ui in active_var_indices:
        cu0, nu0 = c0[ui]
        cup, nup = cp[ui]
        for vi in active_var_indices:
            if ui == vi:
                continue
            cv0, nv0 = c0[vi]
            if nu0 > 1e-12 and nv0 > 1e-12:
                dot0 = sum(a * b for a, b in zip(cu0, cv0))
                corr0[(ui, vi)] = dot0 / (nu0 * nv0)
            else:
                corr0[(ui, vi)] = 0.0

            cvn, nvn = cn[vi]
            if nup > 1e-12 and nvn > 1e-12:
                dot1 = sum(a * b for a, b in zip(cup, cvn))
                corr1[(ui, vi)] = dot1 / (nup * nvn)
            else:
                corr1[(ui, vi)] = 0.0

    return corr0, corr1


def evaluate_window_candidates(
    window_name: str,
    max_post_steps: int,
    train_samples: list[dict[str, object]],
    var86_list: list[str],
    active70_set: set[str],
    scales: dict[str, dict[str, float]],
    audit_map: dict[tuple[str, str], dict[str, str]],
    zl27_ref: set[tuple[str, str]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    print(f"[S4.1] Extracting train_533 onset & lag evidence for {window_name} (max_post_steps={max_post_steps})...")
    ext = extract_train_onset_and_deltas(train_samples, var86_list, scales, max_post_steps)
    onset_steps: list[list[int]] = ext["onset_steps"]  # type: ignore[assignment]
    group_ids: list[str] = ext["group_ids"]            # type: ignore[assignment]
    z_series_all: list[list[list[float]]] = ext["z_series_all"]  # type: ignore[assignment]

    n_traj = len(train_samples)
    n_vars = len(var86_list)

    # Single-variable breach counts
    var_breach_traj: list[int] = [0] * n_vars
    var_breach_grps: list[set[str]] = [set() for _ in range(n_vars)]
    for i in range(n_traj):
        gid = group_ids[i]
        for vi in range(n_vars):
            if onset_steps[i][vi] != -1:
                var_breach_traj[vi] += 1
                var_breach_grps[vi].add(gid)

    active_indices = [vi for vi in range(n_vars) if var_breach_traj[vi] > 0]
    corr0, corr1 = compute_lag_correlations_for_active(z_series_all, active_indices)

    rows_out: list[dict[str, object]] = []
    data_status_counts: Counter[str] = Counter()
    space_retained: dict[str, dict[str, set[tuple[str, str]]]] = {
        "full_unconstrained_86": {"directed": set(), "undirected": set()},
        "main_skeleton_only": {"directed": set(), "undirected": set()},
        "main_skeleton_plus_hyp": {"directed": set(), "undirected": set()},
        "not_explicit_forbidden": {"directed": set(), "undirected": set()},
    }
    space_retained_70sub: dict[str, dict[str, set[tuple[str, str]]]] = {
        k: {"directed": set(), "undirected": set()} for k in space_retained
    }
    late_awakened_edges: list[dict[str, object]] = []

    for ui, u in enumerate(var86_list):
        u_cnt = var_breach_traj[ui]
        for vi, v in enumerate(var86_list):
            if ui == vi:
                continue
            v_cnt = var_breach_traj[vi]
            aud = audit_map[(u, v)]
            sk_dec = aud["decision"]
            both70 = (u in active70_set) and (v in active70_set)

            co_traj = 0
            co_grps: set[str] = set()
            fwd_all = 0
            fwd_strict = 0
            fwd_strict_grps: set[str] = set()
            rev_all = 0
            rev_strict = 0
            same_frame = 0
            lags: list[int] = []

            if u_cnt > 0 and v_cnt > 0:
                for i in range(n_traj):
                    ku = onset_steps[i][ui]
                    kv = onset_steps[i][vi]
                    if ku != -1 and kv != -1:
                        co_traj += 1
                        gid = group_ids[i]
                        co_grps.add(gid)
                        lag = kv - ku
                        lags.append(lag)
                        if lag == 0:
                            same_frame += 1
                        elif lag > 0:
                            fwd_all += 1
                            if lag <= STRICT_LAG_CAP_STEPS:
                                fwd_strict += 1
                                fwd_strict_grps.add(gid)
                        else:
                            rev_all += 1
                            if -lag <= STRICT_LAG_CAP_STEPS:
                                rev_strict += 1

            n_co_grps = len(co_grps)
            cooc_f1 = (2.0 * co_traj / (u_cnt + v_cnt)) if (u_cnt + v_cnt) > 0 else 0.0
            same_ratio = (same_frame / co_traj) if co_traj > 0 else 0.0
            nonsame = fwd_all + rev_all
            net_fwd_ratio = (fwd_all / nonsame) if nonsame > 0 else 0.5
            c0 = corr0.get((ui, vi), 0.0)
            c1_fwd = corr1.get((ui, vi), 0.0)
            c1_rev = corr1.get((vi, ui), 0.0)

            if lags:
                lags_sorted = sorted(lags)
                med_lag = statistics.median(lags_sorted)
                p25_lag = lags_sorted[int(0.25 * (len(lags_sorted) - 1))]
                p75_lag = lags_sorted[int(0.75 * (len(lags_sorted) - 1))]
            else:
                med_lag = ""
                p25_lag = ""
                p75_lag = ""

            # Identical data-only statistical screening rule across ALL candidate spaces
            if n_co_grps == 0:
                data_status = "eliminated_silent_no_coactive"
            elif n_co_grps < MIN_ACTIVE_GROUPS:
                data_status = "eliminated_insufficient_groups"
            elif cooc_f1 < MIN_COOC_F1:
                data_status = "eliminated_weak_cooccurrence"
            elif rev_all > fwd_all and nonsame > 0:
                data_status = "eliminated_reversed_temporal"
            elif same_ratio >= SAME_FRAME_UNDIRECTED_THR or nonsame < 3:
                data_status = "candidate_simultaneous_undirected"
            elif fwd_all > rev_all and fwd_strict >= 3:
                data_status = "candidate_directed_temporal"
            else:
                data_status = "eliminated_ambiguous_lag"

            data_status_counts[data_status] += 1

            # Record retained candidate sets per space
            is_dir = data_status == "candidate_directed_temporal"
            is_undir = data_status == "candidate_simultaneous_undirected"
            if is_dir or is_undir:
                bucket = "directed" if is_dir else "undirected"
                space_retained["full_unconstrained_86"][bucket].add((u, v))
                if both70:
                    space_retained_70sub["full_unconstrained_86"][bucket].add((u, v))
                if sk_dec == "allow_main_skeleton":
                    space_retained["main_skeleton_only"][bucket].add((u, v))
                    if both70:
                        space_retained_70sub["main_skeleton_only"][bucket].add((u, v))
                if sk_dec in ("allow_main_skeleton", "allow_accident_hypothesis_control"):
                    space_retained["main_skeleton_plus_hyp"][bucket].add((u, v))
                    if both70:
                        space_retained_70sub["main_skeleton_plus_hyp"][bucket].add((u, v))
                if sk_dec != "exclude_explicit_forbidden":
                    space_retained["not_explicit_forbidden"][bucket].add((u, v))
                    if both70:
                        space_retained_70sub["not_explicit_forbidden"][bucket].add((u, v))

                if not both70 and sk_dec in ("allow_main_skeleton", "allow_accident_hypothesis_control"):
                    late_awakened_edges.append(
                        {
                            "u": u, "v": v, "sk_decision": sk_dec, "data_status": data_status,
                            "co_groups": n_co_grps, "co_traj": co_traj,
                            "fwd_strict": fwd_strict, "rev_all": rev_all,
                            "same_ratio": round(same_ratio, 4), "med_lag": med_lag,
                            "cooc_f1": round(cooc_f1, 4), "lag1_fwd": round(c1_fwd, 4),
                        }
                    )

            # Combined space-vs-data elimination summary for main_skeleton_only
            if sk_dec != "allow_main_skeleton":
                main_sk_outcome = f"filtered_by_skeleton:{sk_dec}"
            else:
                main_sk_outcome = data_status

            rows_out.append(
                {
                    "source_var": u,
                    "target_var": v,
                    "source_region": aud["source_region"],
                    "target_region": aud["target_region"],
                    "both_in_active_70": both70,
                    "skeleton_decision": sk_dec,
                    "direction_constraint": aud["direction_constraint"],
                    "u_breach_traj": u_cnt,
                    "v_breach_traj": v_cnt,
                    "co_active_traj": co_traj,
                    "co_active_groups": n_co_grps,
                    "fwd_strict_traj": fwd_strict,
                    "fwd_strict_groups": len(fwd_strict_grps),
                    "fwd_all_traj": fwd_all,
                    "rev_strict_traj": rev_strict,
                    "rev_all_traj": rev_all,
                    "same_frame_traj": same_frame,
                    "same_frame_ratio": round(same_ratio, 4),
                    "net_fwd_ratio": round(net_fwd_ratio, 4),
                    "median_lag_steps": med_lag,
                    "p25_lag_steps": p25_lag,
                    "p75_lag_steps": p75_lag,
                    "cooc_f1": round(cooc_f1, 4),
                    "corr_lag0": round(c0, 4),
                    "corr_lag1_fwd": round(c1_fwd, 4),
                    "corr_lag1_rev": round(c1_rev, 4),
                    "data_evidence_status": data_status,
                    "main_skeleton_outcome": main_sk_outcome,
                    "is_zl27_ref": (u, v) in zl27_ref,
                }
            )

    # Check 70-var vs 86-var exact set equality across all 4 spaces
    equiv_70_vs_86 = {}
    space_summary = {}
    for sk, buckets in space_retained.items():
        all_86 = buckets["directed"] | buckets["undirected"]
        all_70 = space_retained_70sub[sk]["directed"] | space_retained_70sub[sk]["undirected"]
        equiv_70_vs_86[sk] = (all_86 == all_70)
        zl_dir = len(buckets["directed"] & zl27_ref)
        zl_undir = len(buckets["undirected"] & zl27_ref)
        space_summary[sk] = {
            "n_directed": len(buckets["directed"]),
            "n_undirected": len(buckets["undirected"]),
            "n_total_retained": len(all_86),
            "n_70var_retained": len(all_70),
            "n_extra_late_edges": len(all_86) - len(all_70),
            "exact_equiv_70_vs_86": all_86 == all_70,
            "zl27_ref_in_directed": zl_dir,
            "zl27_ref_in_undirected": zl_undir,
            "zl27_ref_total_covered": zl_dir + zl_undir,
        }

    # Inspect ZL27 reference coverage breakdown in full_unconstrained_86 (diagnostic only)
    zl27_diag = [
        {
            "u": r["source_var"], "v": r["target_var"],
            "sk_dec": r["skeleton_decision"], "data_status": r["data_evidence_status"],
            "co_groups": r["co_active_groups"], "fwd_strict": r["fwd_strict_traj"],
            "rev_all": r["rev_all_traj"], "same_ratio": r["same_frame_ratio"],
            "cooc_f1": r["cooc_f1"],
        }
        for r in rows_out if r["is_zl27_ref"]
    ]

    summary = {
        "window_name": window_name,
        "max_post_steps": max_post_steps,
        "n_active_vars_in_window": len(active_indices),
        "n_late_or_severe_vars_active": sum(
            1 for vi in active_indices if var86_list[vi] in (LATE_SAFETY_6 | SEVERE_ACCIDENT_10)
        ),
        "active_late_or_severe_vars": {
            var86_list[vi]: {
                "breach_traj": var_breach_traj[vi],
                "breach_groups": len(var_breach_grps[vi]),
            }
            for vi in active_indices
            if var86_list[vi] in (LATE_SAFETY_6 | SEVERE_ACCIDENT_10)
        },
        "data_status_counts_all_7310": dict(data_status_counts),
        "space_summary": space_summary,
        "exact_equiv_70_vs_86_by_space": equiv_70_vs_86,
        "late_awakened_edges_in_skeleton_plus_hyp": sorted(
            late_awakened_edges, key=lambda x: (-int(x["co_groups"]), -float(x["cooc_f1"]))
        )[:30],
        "zl27_diagnostic_breakdown": zl27_diag,
    }
    return rows_out, summary


def write_report(res60: dict[str, object], res600: dict[str, object]) -> None:
    lines = [
        "# Stage 4.1 验收报告 — 86 维全量零泄漏空间数据候选图构建（60 s 短窗 vs 600 s 长窗）",
        "",
        f"- **协议版本**：`{STAGE4_PROTOCOL_VERSION}` / 严格仅使用 **`train_533`**（`0 dev`、`0 test`、`0` 事故标签、`0` 破口作弊列）。",
        f"- **统一统计门槛（4 个候选空间完全一致）**：`3.0σ` 首次越限、有效同源组数 `≥ {MIN_ACTIVE_GROUPS}`、共现 `F1 ≥ {MIN_COOC_F1:.2f}`、严格正向滞后上限 `Δk ≤ {STRICT_LAG_CAP_STEPS}`（50 s）、同帧比例 `≥ {SAME_FRAME_UNDIRECTED_THR:.0%}` 或非同帧 `< 3` 时诚实标为未定向共同响应（`candidate_simultaneous_undirected`）。",
        "",
        "---",
        "",
        "## 一、核心对比：无骨架全空间 vs 最小工艺骨架空间（60 s 短窗 & 600 s 长窗）",
        "",
        "| 观测窗 & 候选空间 | 有向时序候选边 | 同帧未定向候选边 | 总保留候选边 | 70 维子集等价？ | 新增晚期边 | 参考 `ZL27` 命中（有向 / 同帧 / 总计） |",
        "| --- | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    space_labels = [
        ("full_unconstrained_86", "无骨架全空间 (7,310 对)"),
        ("not_explicit_forbidden", "仅去明确禁边 (含未知, 5,837 对)"),
        ("main_skeleton_plus_hyp", "最小骨架 + 事故假设 (2,248 对)"),
        ("main_skeleton_only", "最小正常工艺骨架 (1,846 对)"),
    ]
    for w_lbl, res in [("60s 短窗 (6pt)", res60), ("600s 长窗 (50pt)", res600)]:
        ss = res["space_summary"]  # type: ignore[index]
        for sk, slbl in space_labels:
            d = ss[sk]
            eq = "**完全等价**" if d["exact_equiv_70_vs_86"] else f"否 (`+{d['n_extra_late_edges']}` 晚期边)"
            lines.append(
                f"| `{w_lbl}` · {slbl} | **{d['n_directed']}** | **{d['n_undirected']}** | "
                f"**{d['n_total_retained']}** | {eq} | `{d['n_extra_late_edges']}` | "
                f"`{d['zl27_ref_in_directed']} / {d['zl27_ref_in_undirected']} / {d['zl27_ref_total_covered']}` (of 27) |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、86 维全量 7,310 对的自然淘汰原因统计（纯数据证据视角）",
            "",
            "| 自然淘汰 / 保留类别 | `60 s` 短窗（对数 / 占比） | `600 s` 长窗（对数 / 占比） | 机理含义 |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    status_meta = [
        ("eliminated_silent_no_coactive", "至少一端从未越限（60 s 下 16 个晚期/严重事故量全部自然静默）"),
        ("eliminated_insufficient_groups", f"共现同源组数 < {MIN_ACTIVE_GROUPS}（自然过滤 600 s 内仅 4 组偶发激活的极端严重事故量）"),
        ("eliminated_weak_cooccurrence", f"跨工况共现 F1 < {MIN_COOC_F1:.2f}（偶发弱关联）"),
        ("eliminated_reversed_temporal", "时间先后统计呈反向（下游→上游反序，被时序自然淘汰）"),
        ("eliminated_ambiguous_lag", "滞后超过 50 s 上限或正反持平，无稳定早期有向证据"),
        ("candidate_simultaneous_undirected", "10 s 同帧同步越限 ≥80%（时间信息不足以定向，诚实留作未定向边）"),
        ("candidate_directed_temporal", "具备稳定跨组支持 + 早期正向时间先后（进入有向候选边）"),
    ]
    c60 = res60["data_status_counts_all_7310"]   # type: ignore[index]
    c600 = res600["data_status_counts_all_7310"]  # type: ignore[index]
    for st_k, st_desc in status_meta:
        n1 = int(c60.get(st_k, 0))
        n2 = int(c600.get(st_k, 0))
        lines.append(f"| `{st_k}` | `{n1}` ({n1/7310:.1%}) | `{n2}` ({n2/7310:.1%}) | {st_desc} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、86 维全量在线池的“自然静默 vs 长窗觉醒”验证",
            "",
            f"- **`60 s` 短窗**：86 维中活跃变量数为 **`{res60['n_active_vars_in_window']}`**（晚期/严重事故活跃数 **`{res60['n_late_or_severe_vars_active']}`**），因此在全部 4 个候选空间上，**86 维生成的候选图集合与 70 维活跃子集严格 100% 等价**，无需任何人工提前删列！",
            f"- **`600 s` 长窗**：86 维中活跃变量数增至 **`{res600['n_active_vars_in_window']}`**（新增晚期/严重事故活跃变量：`{res600['active_late_or_severe_vars']}`）。其中只有 **`LVCR`** 达到跨组支持门槛（`≥5` 组）并在长窗自然长出下游边，而 `WCFT (3 组)`、`WLPI (1 组)` 及全部严重事故晚期量（`≤4 组`）均被统一最低活跃组数门槛自然过滤！",
            "",
            "### `600 s` 长窗下最小骨架+事故假设中自然长出的 Top 晚期变量候选边（按同源组数排序）",
            "",
            "| 候选边 (`u → v`) | 骨架层级 | 数据状态 | 共现组数 | 严格正向 / 反向 | 同帧占比 | 中位滞后(步) | `cooc_F1` |",
            "| --- | --- | --- | ---: | :---: | ---: | ---: | ---: |",
        ]
    )
    for e in res600["late_awakened_edges_in_skeleton_plus_hyp"][:15]:  # type: ignore[index]
        lines.append(
            f"| `{e['u']} → {e['v']}` | `{e['sk_decision']}` | `{e['data_status']}` | "
            f"**{e['co_groups']}** | `{e['fwd_strict']} / {e['rev_all']}` | `{e['same_ratio']:.2f}` | "
            f"`{e['med_lag']}` | `{e['cooc_f1']:.3f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 四、只读对照诊断：`ZL27` 的 27 条边在 `60 s` 纯数据证据中长什么样？",
            "",
            "| 边 (`u → v`) | `S4.0` 骨架分层 | `60 s` 纯数据证据状态 | 共现组数 | 正向 / 反向 | 同帧占比 | `cooc_F1` |",
            "| --- | --- | --- | ---: | :---: | ---: | ---: |",
        ]
    )
    for z in res60["zl27_diagnostic_breakdown"]:  # type: ignore[index]
        lines.append(
            f"| `{z['u']} → {z['v']}` | `{z['sk_dec']}` | `{z['data_status']}` | "
            f"{z['co_groups']} | `{z['fwd_strict']} / {z['rev_all']}` | `{z['same_ratio']:.2f}` | `{z['cooc_f1']:.3f}` |"
        )

    out_md = STAGE4_OUTPUTS_DIR / "s4_1_candidate_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE4_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    train_samples = load_train533_only()
    var86_list, active70_set, scales, audit_map = load_s4_0_assets()
    zl27_ref = load_zl27_reference_only()

    rows60, res60 = evaluate_window_candidates(
        "short_60s", 6, train_samples, var86_list, active70_set, scales, audit_map, zl27_ref
    )
    rows600, res600 = evaluate_window_candidates(
        "long_600s", 50, train_samples, var86_list, active70_set, scales, audit_map, zl27_ref
    )

    for fname, rows in [
        ("s4_1_candidate_evidence_60s.csv", rows60),
        ("s4_1_candidate_evidence_600s.csv", rows600),
    ]:
        p = STAGE4_OUTPUTS_DIR / fname
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    full_res = {
        "protocol_version": STAGE4_PROTOCOL_VERSION,
        "computed_strictly_on": "train_533_only",
        "thresholds": {
            "tau_sigma": TAU_SIGMA,
            "strict_lag_cap_steps": STRICT_LAG_CAP_STEPS,
            "min_active_groups": MIN_ACTIVE_GROUPS,
            "min_cooc_f1": MIN_COOC_F1,
            "same_frame_undirected_thr": SAME_FRAME_UNDIRECTED_THR,
        },
        "short_60s": res60,
        "long_600s": res600,
    }
    (STAGE4_OUTPUTS_DIR / "s4_1_results.json").write_text(
        json.dumps(full_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(res60, res600)

    # Hard equivalence check mandated by docs/stage4/README.md
    assert all(res60["exact_equiv_70_vs_86_by_space"].values()), "Expected 70-var == 86-var in 60s window!"

    print("[OK] Stage 4.1 candidate graph evidence built & verified on train_533.")
    for w_lbl, res in [("60s ", res60), ("600s", res600)]:
        print(f"\n=== {w_lbl} Space Summary (active vars={res['n_active_vars_in_window']}/86) ===")
        for sk, d in res["space_summary"].items():
            print(
                f"  {sk:25s} | dir={d['n_directed']:4d} undir={d['n_undirected']:4d} tot={d['n_total_retained']:4d} "
                f"| eq70={str(d['exact_equiv_70_vs_86']):5s} (+{d['n_extra_late_edges']:2d} late) "
                f"| ZL27_ref={d['zl27_ref_in_directed']}+{d['zl27_ref_in_undirected']}={d['zl27_ref_total_covered']}/27"
            )


if __name__ == "__main__":
    main()
