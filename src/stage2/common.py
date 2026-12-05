"""Shared Stage 2 execution core for E1-E5 ordered ablations.

Provides:
  - Frozen manifest, split, graph, and train-only channel scale loading
  - Strict runtime anti-leakage guard (asserts 0 forbidden fields in inputs)
  - Cached post-anchor window & pre-fault reference extraction
  - Deterministic 18-region ranking with conservative tie handling
  - Hit@1, Hit@3, MRR (micro + 7-region macro + per-region + per-class)
  - Homologous-group cluster bootstrap 95% CI & disk round-trip verification

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from config import (
    FORBIDDEN_DIRECT_LEAK_AND_DERIVED,
    FORBIDDEN_META_AND_NONUNIFORM,
    FULL_PLANT_GRAPH_PATH,
    PRE_FAULT_OFFSET_S,
    RANDOM_SEED,
    RAW_NPPAD_DIR,
    SAMPLING_DT_S,
    STAGE2_PROCESSED_DIR,
)

BOOTSTRAP_ITERS = 10000
FORBIDDEN_ALL = frozenset(FORBIDDEN_DIRECT_LEAK_AND_DERIVED.keys()) | frozenset(
    FORBIDDEN_META_AND_NONUNIFORM.keys()
)


def load_frozen_stage2_assets() -> dict[str, object]:
    """Load all frozen Stage 2.1 manifests and verify anti-leakage invariants."""
    graph_data = json.loads(FULL_PLANT_GRAPH_PATH.read_text(encoding="utf-8"))
    regions = [str(n["id"]) for n in graph_data["nodes"]]
    assert len(regions) == 18

    split_manifest = json.loads(
        (STAGE2_PROCESSED_DIR / "split_manifest_stage2_v1.json").read_text(encoding="utf-8")
    )
    assert all(v == 0 for v in split_manifest["overlap_audit"].values()), "Split overlap detected!"

    scales_data = json.loads(
        (STAGE2_PROCESSED_DIR / "channel_scales_stage2_v1.json").read_text(encoding="utf-8")
    )
    channels_meta: dict[str, dict[str, object]] = scales_data["channels"]

    allowed_channels: list[str] = []
    region_to_channels: dict[str, list[str]] = {r: [] for r in regions}
    for ch, info in channels_meta.items():
        if info["allowed_in_stage2"]:
            assert ch not in FORBIDDEN_ALL, f"ANTI-LEAKAGE VIOLATION: {ch} allowed!"
            allowed_channels.append(ch)
            region_to_channels[str(info["region"])].append(ch)

    assert len(allowed_channels) == 70, f"Expected 70 allowed channels, got {len(allowed_channels)}"
    assert all(len(region_to_channels[r]) > 0 for r in regions), "Every region must have >=1 channel"

    samples: list[dict[str, object]] = []
    with (STAGE2_PROCESSED_DIR / "sample_manifest_stage2.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["included_stage2_main"] != "True":
                continue
            samples.append(
                {
                    "trajectory_id": r["trajectory_id"],
                    "accident_class": r["accident_class"],
                    "source_region": r["source_region"],
                    "severity_pct": int(r["severity_pct"]),
                    "group_family": r["group_family"],
                    "group_id": r["group_id"],
                    "csv_relpath": r["csv_relpath"],
                    "anchor_time_s": float(r["anchor_time_s"]),
                    "pre_fault_ref_time_s": float(r["pre_fault_ref_time_s"]),
                    "report_scram_time_s": float(r["report_scram_time_s"]) if r["report_scram_time_s"] else None,
                    "e4_scram_status": r["e4_scram_status"],
                    "e4_pre_scram_points": int(r["e4_pre_scram_points"]) if r["e4_pre_scram_points"] != "" else None,
                    "e4_window_truncated": r["e4_window_truncated"] == "True",
                    "split": r["split"],
                    "eval_role": r["eval_role"],
                }
            )

    return {
        "graph": graph_data,
        "regions": regions,
        "split_manifest": split_manifest,
        "scales_data": scales_data,
        "channels_meta": channels_meta,
        "allowed_channels": allowed_channels,
        "region_to_channels": region_to_channels,
        "samples": samples,
    }


_TRAJ_Z_CACHE: dict[tuple[str, int], dict[str, list[float]]] = {}
_TRAJ_NSIGMA_CACHE: dict[tuple[str, int, float, float], dict[str, list[float]]] = {}


def load_nsigma_deviations(
    sample: dict[str, object],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    n_points: int,
    ref_start_s: float = 10.0,
    ref_end_s: float = 100.0,
) -> dict[str, list[float]]:
    """CIRCA-aligned NSigma score series (Li et al., KDD '22, Appendix C.1):

        a_c(t) = |(x_c(t)/div - mu_c_ref) / max(sigma_c_ref, frozen_scale_floor_c)|

    where mu_c_ref and sigma_c_ref are computed strictly from the fault-free
    pre-injection reference window [ref_start_s, ref_end_s] of the same trajectory,
    guarded by the train-only frozen_scale_floor to prevent zero-division on flat
    steady-state channels. Zero forbidden fields allowed.
    """
    bad = set(allowed_channels) & FORBIDDEN_ALL
    assert not bad, f"ANTI-LEAKAGE VIOLATION: forbidden channels requested: {bad}"

    tid = str(sample["trajectory_id"])
    ckey = (tid, n_points, ref_start_s, ref_end_s)
    if ckey in _TRAJ_NSIGMA_CACHE:
        return _TRAJ_NSIGMA_CACHE[ckey]

    anchor = float(sample["anchor_time_s"])
    assert ref_end_s < anchor, f"Reference window end {ref_end_s} must precede anchor {anchor}"
    t_end = anchor + (n_points - 1) * SAMPLING_DT_S
    csv_path = RAW_NPPAD_DIR / str(sample["csv_relpath"])

    ref_vals: dict[str, list[float]] = {c: [] for c in allowed_channels}
    win_vals: dict[str, list[float]] = {c: [] for c in allowed_channels}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        hdr = next(reader)
        idx_t = hdr.index("TIME")
        col_idx = {c: hdr.index(c) for c in allowed_channels}
        for row in reader:
            if not row:
                continue
            t = float(row[idx_t])
            if ref_start_s <= t <= ref_end_s:
                for c, ci in col_idx.items():
                    ref_vals[c].append(float(row[ci]))
            elif anchor <= t <= t_end:
                for c, ci in col_idx.items():
                    win_vals[c].append(float(row[ci]))
            elif t > t_end:
                break

    z_series: dict[str, list[float]] = {}
    for c in allowed_channels:
        rvals_raw = ref_vals[c]
        wvals_raw = win_vals[c]
        assert len(rvals_raw) >= 2, f"Expected >=2 ref pts for {c} in {tid}, got {len(rvals_raw)}"
        assert len(wvals_raw) == n_points, f"Expected {n_points} pts for {c} in {tid}, got {len(wvals_raw)}"
        div = float(channels_meta[c]["loop_scale_divisor"])
        floor = float(channels_meta[c]["frozen_scale_floor"])
        rvals = [v / div for v in rvals_raw]
        mu = sum(rvals) / len(rvals)
        # Sample std (ddof=1) on pre-fault reference window, guarded by train-only floor
        var = sum((v - mu) ** 2 for v in rvals) / max(len(rvals) - 1, 1)
        sigma = max(math.sqrt(var), floor)
        z_series[c] = [abs((v / div) - mu) / sigma for v in wvals_raw]

    _TRAJ_NSIGMA_CACHE[ckey] = z_series
    return z_series


def load_standardized_abs_deviations(
    sample: dict[str, object],
    allowed_channels: list[str],
    channels_meta: dict[str, dict[str, object]],
    n_points: int,
) -> dict[str, list[float]]:
    """Compute standardized absolute deviations z_c(t) for t in [anchor, anchor+(n_points-1)*dt].

    z_c(t) = |(x_c(t) - x_c(t_pre)) / loop_scale_divisor| / frozen_scale_floor
    Enforces strict anti-leakage assertion on allowed_channels.
    """
    bad = set(allowed_channels) & FORBIDDEN_ALL
    assert not bad, f"ANTI-LEAKAGE VIOLATION: forbidden channels requested: {bad}"

    tid = str(sample["trajectory_id"])
    ckey = (tid, n_points)
    if ckey in _TRAJ_Z_CACHE:
        return _TRAJ_Z_CACHE[ckey]

    anchor = float(sample["anchor_time_s"])
    t_pre = float(sample["pre_fault_ref_time_s"])
    t_end = anchor + (n_points - 1) * SAMPLING_DT_S
    csv_path = RAW_NPPAD_DIR / str(sample["csv_relpath"])

    ref_vals: dict[str, float] | None = None
    win_vals: dict[str, list[float]] = {c: [] for c in allowed_channels}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        hdr = next(reader)
        idx_t = hdr.index("TIME")
        col_idx = {c: hdr.index(c) for c in allowed_channels}
        for row in reader:
            if not row:
                continue
            t = float(row[idx_t])
            if abs(t - t_pre) < 1e-6:
                ref_vals = {c: float(row[ci]) for c, ci in col_idx.items()}
            elif anchor <= t <= t_end:
                for c, ci in col_idx.items():
                    win_vals[c].append(float(row[ci]))
            elif t > t_end:
                break

    assert ref_vals is not None, f"Missing t_pre={t_pre} in {csv_path}"
    z_series: dict[str, list[float]] = {}
    for c in allowed_channels:
        vals = win_vals[c]
        assert len(vals) == n_points, f"Expected {n_points} pts for {c} in {tid}, got {len(vals)}"
        div = float(channels_meta[c]["loop_scale_divisor"])
        floor = float(channels_meta[c]["frozen_scale_floor"])
        rv = ref_vals[c] / div
        z_series[c] = [abs(v / div - rv) / floor for v in vals]

    _TRAJ_Z_CACHE[ckey] = z_series
    return z_series


def rank_regions_conservative(
    region_scores: dict[str, float],
    regions_order: list[str],
    true_region: str,
    tie_tol: float = 1e-12,
) -> dict[str, object]:
    """Rank all candidate regions descending by score with conservative tie handling.

    - Deterministic display order: descending score, then fixed graph `regions_order`.
    - Conservative rank for true_region: if k regions tie with true_region at the exact
      same score (within `tie_tol`), assign the PESSIMISTIC rank = (count strictly higher) + k
      so ties can NEVER artificially inflate Hit@1, Hit@3, or MRR.
    """
    sorted_regs = sorted(
        regions_order,
        key=lambda r: (-region_scores[r], regions_order.index(r)),
    )
    true_score = region_scores[true_region]
    n_strictly_better = sum(1 for r in regions_order if region_scores[r] > true_score + tie_tol)
    n_tied_with_true = sum(1 for r in regions_order if abs(region_scores[r] - true_score) <= tie_tol)
    pessimistic_rank = n_strictly_better + n_tied_with_true
    is_top1_tie = (
        len(sorted_regs) >= 2
        and abs(region_scores[sorted_regs[0]] - region_scores[sorted_regs[1]]) <= tie_tol
    )
    is_true_tied = n_tied_with_true > 1

    return {
        "ranked_regions": sorted_regs,
        "top1_region": sorted_regs[0],
        "top3_regions": sorted_regs[:3],
        "top1_score": region_scores[sorted_regs[0]],
        "true_score": true_score,
        "true_rank": pessimistic_rank,
        "hit_at_1": pessimistic_rank <= 1,
        "hit_at_3": pessimistic_rank <= 3,
        "reciprocal_rank": 1.0 / pessimistic_rank,
        "is_top1_tie": is_top1_tie,
        "is_true_tied": is_true_tied,
    }


def rank_regions_lexicographic_conservative(
    primary_rank_key: dict[str, int],
    secondary_scores: dict[str, float],
    regions_order: list[str],
    true_region: str,
    tie_tol: float = 1e-12,
) -> dict[str, object]:
    """Rank regions lexicographically by ascending `primary_rank_key` (e.g. onset step index,
    smaller is earlier/better), then descending `secondary_scores` (larger is stronger),
    with conservative (pessimistic) rank on ties.
    """
    sorted_regs = sorted(
        regions_order,
        key=lambda r: (primary_rank_key[r], -secondary_scores[r], regions_order.index(r)),
    )
    tk = primary_rank_key[true_region]
    ts = secondary_scores[true_region]

    n_strictly_better = sum(
        1
        for r in regions_order
        if (primary_rank_key[r] < tk)
        or (primary_rank_key[r] == tk and secondary_scores[r] > ts + tie_tol)
    )
    n_tied_with_true = sum(
        1
        for r in regions_order
        if primary_rank_key[r] == tk and abs(secondary_scores[r] - ts) <= tie_tol
    )
    pessimistic_rank = n_strictly_better + n_tied_with_true
    is_top1_tie = (
        len(sorted_regs) >= 2
        and primary_rank_key[sorted_regs[0]] == primary_rank_key[sorted_regs[1]]
        and abs(secondary_scores[sorted_regs[0]] - secondary_scores[sorted_regs[1]]) <= tie_tol
    )
    is_true_tied = n_tied_with_true > 1

    return {
        "ranked_regions": sorted_regs,
        "top1_region": sorted_regs[0],
        "top3_regions": sorted_regs[:3],
        "top1_score": secondary_scores[sorted_regs[0]],
        "true_score": ts,
        "true_rank": pessimistic_rank,
        "hit_at_1": pessimistic_rank <= 1,
        "hit_at_3": pessimistic_rank <= 3,
        "reciprocal_rank": 1.0 / pessimistic_rank,
        "is_top1_tie": is_top1_tie,
        "is_true_tied": is_true_tied,
    }


def compute_ranking_metrics(preds: list[dict[str, object]]) -> dict[str, object]:
    """Compute Hit@1 (AC@1), Hit@3 (AC@3), Hit@5 (AC@5), Avg@5, and MRR."""
    n = len(preds)
    if n == 0:
        return {"n_trajectories": 0, "hit_at_1": 0.0, "hit_at_3": 0.0, "hit_at_5": 0.0, "avg_at_5": 0.0, "mrr": 0.0}

    hit1 = sum(1 for p in preds if int(p["true_rank"]) <= 1) / n
    hit2 = sum(1 for p in preds if int(p["true_rank"]) <= 2) / n
    hit3 = sum(1 for p in preds if int(p["true_rank"]) <= 3) / n
    hit4 = sum(1 for p in preds if int(p["true_rank"]) <= 4) / n
    hit5 = sum(1 for p in preds if int(p["true_rank"]) <= 5) / n
    avg5 = (hit1 + hit2 + hit3 + hit4 + hit5) / 5.0
    mrr = sum(float(p["reciprocal_rank"]) for p in preds) / n
    mean_rank = sum(int(p["true_rank"]) for p in preds) / n
    n_ties_top1 = sum(1 for p in preds if p["is_top1_tie"])
    n_ties_true = sum(1 for p in preds if p["is_true_tied"])
    n_zero_signal = sum(1 for p in preds if float(p["top1_score"]) <= 1e-12)

    by_reg: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_cls: dict[str, list[dict[str, object]]] = defaultdict(list)
    for p in preds:
        by_reg[str(p["true_region"])].append(p)
        by_cls[str(p["accident_class"])].append(p)

    per_region: dict[str, dict[str, object]] = {}
    for reg in sorted(by_reg.keys()):
        items = by_reg[reg]
        m = len(items)
        wrong_top1 = Counter(str(p["top1_region"]) for p in items if not p["hit_at_1"])
        per_region[reg] = {
            "n": m,
            "hit_at_1": round(sum(1 for p in items if int(p["true_rank"]) <= 1) / m, 6),
            "hit_at_3": round(sum(1 for p in items if int(p["true_rank"]) <= 3) / m, 6),
            "hit_at_5": round(sum(1 for p in items if int(p["true_rank"]) <= 5) / m, 6),
            "mrr": round(sum(float(p["reciprocal_rank"]) for p in items) / m, 6),
            "mean_rank": round(sum(int(p["true_rank"]) for p in items) / m, 3),
            "top_confused_regions": wrong_top1.most_common(3),
        }

    per_class: dict[str, dict[str, object]] = {}
    for cls in sorted(by_cls.keys()):
        items = by_cls[cls]
        m = len(items)
        wrong_top1 = Counter(str(p["top1_region"]) for p in items if not p["hit_at_1"])
        per_class[cls] = {
            "source_region": str(items[0]["true_region"]),
            "n": m,
            "hit_at_1": round(sum(1 for p in items if int(p["true_rank"]) <= 1) / m, 6),
            "hit_at_3": round(sum(1 for p in items if int(p["true_rank"]) <= 3) / m, 6),
            "hit_at_5": round(sum(1 for p in items if int(p["true_rank"]) <= 5) / m, 6),
            "mrr": round(sum(float(p["reciprocal_rank"]) for p in items) / m, 6),
            "mean_rank": round(sum(int(p["true_rank"]) for p in items) / m, 3),
            "top_confused_regions": wrong_top1.most_common(3),
        }

    n_regs = len(per_region)
    macro_hit1 = sum(float(v["hit_at_1"]) for v in per_region.values()) / n_regs
    macro_hit3 = sum(float(v["hit_at_3"]) for v in per_region.values()) / n_regs
    macro_hit5 = sum(float(v["hit_at_5"]) for v in per_region.values()) / n_regs
    macro_mrr = sum(float(v["mrr"]) for v in per_region.values()) / n_regs

    return {
        "n_trajectories": n,
        "n_source_regions": n_regs,
        "hit_at_1": round(hit1, 6),
        "hit_at_3": round(hit3, 6),
        "hit_at_5": round(hit5, 6),
        "avg_at_5": round(avg5, 6),
        "mrr": round(mrr, 6),
        "mean_rank": round(mean_rank, 3),
        "macro_hit_at_1": round(macro_hit1, 6),
        "macro_hit_at_3": round(macro_hit3, 6),
        "macro_hit_at_5": round(macro_hit5, 6),
        "macro_mrr": round(macro_mrr, 6),
        "n_top1_ties": n_ties_top1,
        "n_true_ties": n_ties_true,
        "n_zero_signal": n_zero_signal,
        "per_region": per_region,
        "per_class": per_class,
    }


def paired_cluster_bootstrap_diff(
    preds_a: list[dict[str, object]],
    preds_b: list[dict[str, object]],
    n_iters: int = BOOTSTRAP_ITERS,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Paired homologous-group cluster bootstrap for (preds_a - preds_b) on Hit@1, Hit@3, MRR."""
    assert [p["trajectory_id"] for p in preds_a] == [p["trajectory_id"] for p in preds_b]
    by_ga: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_gb: dict[str, list[dict[str, object]]] = defaultdict(list)
    for pa, pb in zip(preds_a, preds_b):
        by_ga[str(pa["group_id"])].append(pa)
        by_gb[str(pb["group_id"])].append(pb)
    gids = sorted(by_ga.keys())
    n_g = len(gids)

    def summarize_g(by_g: dict[str, list[dict[str, object]]]) -> list[tuple[int, int, int, float]]:
        return [
            (
                len(by_g[g]),
                sum(1 for p in by_g[g] if int(p["true_rank"]) <= 1),
                sum(1 for p in by_g[g] if int(p["true_rank"]) <= 3),
                sum(float(p["reciprocal_rank"]) for p in by_g[g]),
            )
            for g in gids
        ]

    ga = summarize_g(by_ga)
    gb = summarize_g(by_gb)
    rng = random.Random(seed)
    dh1: list[float] = []
    dh3: list[float] = []
    dmrr: list[float] = []
    for _ in range(n_iters):
        cnt = a1 = a3 = b1 = b3 = 0
        arr = brr = 0.0
        for _ in range(n_g):
            idx = rng.randrange(n_g)
            c, x1, x3, xrr = ga[idx]
            _, y1, y3, yrr = gb[idx]
            cnt += c
            a1 += x1
            a3 += x3
            arr += xrr
            b1 += y1
            b3 += y3
            brr += yrr
        dh1.append((a1 - b1) / cnt)
        dh3.append((a3 - b3) / cnt)
        dmrr.append((arr - brr) / cnt)

    def pct(vals: list[float]) -> list[float]:
        vals.sort()
        return [round(vals[int(0.025 * len(vals))], 6), round(vals[min(int(0.975 * len(vals)), len(vals) - 1)], 6)]

    ma = compute_ranking_metrics(preds_a)
    mb = compute_ranking_metrics(preds_b)
    return {
        "n_groups": n_g,
        "n_iters": n_iters,
        "seed": seed,
        "hit_at_1_diff": round(float(ma["hit_at_1"]) - float(mb["hit_at_1"]), 6),
        "hit_at_1_ci95": pct(dh1),
        "hit_at_3_diff": round(float(ma["hit_at_3"]) - float(mb["hit_at_3"]), 6),
        "hit_at_3_ci95": pct(dh3),
        "mrr_diff": round(float(ma["mrr"]) - float(mb["mrr"]), 6),
        "mrr_ci95": pct(dmrr),
    }


def cluster_bootstrap_ci(
    preds: list[dict[str, object]],
    n_iters: int = BOOTSTRAP_ITERS,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Homologous-group cluster bootstrap 95% CI for Hit@1, Hit@3, and MRR."""
    by_g: dict[str, list[dict[str, object]]] = defaultdict(list)
    for p in preds:
        by_g[str(p["group_id"])].append(p)
    gids = sorted(by_g.keys())
    n_g = len(gids)
    # Pre-aggregate (count, hit1_sum, hit3_sum, rr_sum) per group
    g_stats = [
        (
            len(by_g[g]),
            sum(1 for p in by_g[g] if p["hit_at_1"]),
            sum(1 for p in by_g[g] if p["hit_at_3"]),
            sum(float(p["reciprocal_rank"]) for p in by_g[g]),
        )
        for g in gids
    ]

    rng = random.Random(seed)
    h1_dist: list[float] = []
    h3_dist: list[float] = []
    mrr_dist: list[float] = []
    for _ in range(n_iters):
        cnt = s1 = s3 = 0
        srr = 0.0
        for _ in range(n_g):
            c, a1, a3, arr = g_stats[rng.randrange(n_g)]
            cnt += c
            s1 += a1
            s3 += a3
            srr += arr
        h1_dist.append(s1 / cnt)
        h3_dist.append(s3 / cnt)
        mrr_dist.append(srr / cnt)

    def pct_ci(vals: list[float]) -> tuple[float, float]:
        vals.sort()
        return round(vals[int(0.025 * len(vals))], 6), round(vals[min(int(0.975 * len(vals)), len(vals) - 1)], 6)

    h1_lo, h1_hi = pct_ci(h1_dist)
    h3_lo, h3_hi = pct_ci(h3_dist)
    mrr_lo, mrr_hi = pct_ci(mrr_dist)
    return {
        "n_groups": n_g,
        "n_iters": n_iters,
        "seed": seed,
        "hit_at_1_ci95": [h1_lo, h1_hi],
        "hit_at_3_ci95": [h3_lo, h3_hi],
        "mrr_ci95": [mrr_lo, mrr_hi],
    }


def save_and_verify_predictions(
    path: Path,
    preds: list[dict[str, object]],
    extra_fields: list[str] | None = None,
) -> dict[str, object]:
    """Persist per-trajectory predictions to CSV, reload, and verify exact metric recomputation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "trajectory_id",
        "accident_class",
        "group_id",
        "severity_pct",
        "split",
        "eval_role",
        "true_region",
        "top1_region",
        "top3_regions",
        "top1_score",
        "true_score",
        "true_rank",
        "hit_at_1",
        "hit_at_3",
        "reciprocal_rank",
        "is_top1_tie",
        "is_true_tied",
        "top1_evidence_channel",
        "true_evidence_channel",
        "e4_scram_status",
    ]
    if extra_fields:
        for ef in extra_fields:
            if ef not in fieldnames:
                fieldnames.append(ef)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for p in preds:
            row = {k: p[k] for k in fieldnames}
            row["top3_regions"] = "|".join(p["top3_regions"])  # type: ignore[arg-type]
            w.writerow(row)

    # Round-trip reload verification
    reloaded: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            reloaded.append(
                {
                    "trajectory_id": r["trajectory_id"],
                    "accident_class": r["accident_class"],
                    "group_id": r["group_id"],
                    "severity_pct": int(r["severity_pct"]),
                    "split": r["split"],
                    "eval_role": r["eval_role"],
                    "true_region": r["true_region"],
                    "top1_region": r["top1_region"],
                    "top3_regions": r["top3_regions"].split("|"),
                    "top1_score": float(r["top1_score"]),
                    "true_score": float(r["true_score"]),
                    "true_rank": int(r["true_rank"]),
                    "hit_at_1": r["hit_at_1"] == "True",
                    "hit_at_3": r["hit_at_3"] == "True",
                    "reciprocal_rank": float(r["reciprocal_rank"]),
                    "is_top1_tie": r["is_top1_tie"] == "True",
                    "is_true_tied": r["is_true_tied"] == "True",
                }
            )
    m_mem = compute_ranking_metrics(preds)
    m_disk = compute_ranking_metrics(reloaded)
    assert m_mem["hit_at_1"] == m_disk["hit_at_1"]
    assert m_mem["hit_at_3"] == m_disk["hit_at_3"]
    assert m_mem["mrr"] == m_disk["mrr"]
    return m_disk
