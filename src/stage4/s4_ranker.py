"""Frozen 86-variable V-E5-LagCap root-cause ranker shared across Stage 4.2–4.4.

Strictly matches Stage 3's frozen `V-E5-LagCap` (3.0-sigma onset, 2-round upstream
credit transfer with lag cap `0 <= pk[v] - pk[u] <= 5`, MFM R1 actuator discount,
signed R2 pressurizer adjuster transfer, and R3 relief-valve guard), operating over
the full 86-variable zero-leakage online pool (or any subset such as active_70).

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
STAGE3_DIR = ROOT_DIR / "src" / "stage3"
STAGE4_DIR = Path(__file__).resolve().parent
if str(STAGE3_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_DIR))
if str(STAGE4_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE4_DIR))

from s3_config import (  # noqa: E402
    MFM_ADJUSTER_PROCESS_VARS,
    MFM_COMPENSATORY_ACTUATORS,
    MFM_RADIATION_MONITORS,
    MFM_RELIEF_VALVE_GUARDS,
)
from s4_config import (  # noqa: E402
    RAW_NPPAD_DIR,
    STAGE2_PROCESSED_DIR,
    STAGE3_PROCESSED_DIR,
    STAGE4_PROCESSED_DIR,
)

TAU_SIGMA = 3.0
NO_BREACH_STEP = 10**6
LAG_CAP_STEPS = 5


def load_stage4_scales_and_truth() -> tuple[list[str], list[str], dict[str, dict[str, float]], dict[str, dict[str, object]]]:
    baseline = json.loads((STAGE4_PROCESSED_DIR / "train533_baseline_var86.json").read_text(encoding="utf-8"))
    s2_scales = json.loads((STAGE2_PROCESSED_DIR / "channel_scales_stage2_v1.json").read_text(encoding="utf-8"))["channels"]
    var86 = list(baseline["variables"].keys())
    var70 = list(baseline["active_70_vars"])
    scales: dict[str, dict[str, float]] = {}
    for v, m in baseline["variables"].items():
        # Match Stage 2/3 frozen scale floor bit-for-bit on all active_70 channels
        if v in s2_scales and s2_scales[v].get("allowed_in_stage2"):
            scales[v] = {
                "div": float(s2_scales[v]["loop_scale_divisor"]),
                "floor": float(s2_scales[v]["frozen_scale_floor"]),
            }
        else:
            scales[v] = {"div": float(m["loop_scale_divisor"]), "floor": float(m["frozen_scale_floor"])}
    truth = json.loads((STAGE3_PROCESSED_DIR / "var70_root_truth_v1.json").read_text(encoding="utf-8"))["classes"]
    return var86, var70, scales, truth


def load_split_samples(split_name: str) -> list[dict[str, object]]:
    """Load strictly one split (`train`, `dev`, or `test`) from frozen Stage 2 manifest."""
    out: list[dict[str, object]] = []
    with (STAGE2_PROCESSED_DIR / "sample_manifest_stage2.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["included_stage2_main"] == "True" and r["split"] == split_name:
                out.append(
                    {
                        "trajectory_id": r["trajectory_id"],
                        "accident_class": r["accident_class"],
                        "source_region": r["source_region"],
                        "group_id": r["group_id"],
                        "severity_pct": int(r["severity_pct"]),
                        "csv_relpath": r["csv_relpath"],
                        "anchor_time_s": float(r["anchor_time_s"]),
                    }
                )
    return out


def preextract_window_cache(
    samples: list[dict[str, object]],
    vars_list: list[str],
    scales: dict[str, dict[str, float]],
    n_points: int,
    tau: float = TAU_SIGMA,
) -> list[dict[str, object]]:
    """Pre-extract 3-sigma onset steps & signed/abs deviations once per split for fast evaluation."""
    cache: list[dict[str, object]] = []
    for s in samples:
        csv_path = RAW_NPPAD_DIR / str(s["csv_relpath"])
        anchor = float(s["anchor_time_s"])
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        # Exact Stage 2/3 pre-fault steady reference window [10.0, 100.0] s (excludes t=0.0 s init tick)
        pre_rows = [r for r in rows if 10.0 - 1e-6 <= float(r["TIME"]) <= anchor - 10.0 + 1e-6]
        post_rows = [r for r in rows if float(r["TIME"]) >= anchor - 1e-6][:n_points]

        z_abs: dict[str, list[float]] = {}
        z_sgn: dict[str, list[float]] = {}
        onset_step: dict[str, int] = {}
        onset_score: dict[str, float] = {}
        win_max: dict[str, float] = {}

        for v in vars_list:
            div = scales[v]["div"]
            floor = scales[v]["floor"]
            pv = [float(r[v]) / div for r in pre_rows]
            mu = sum(pv) / len(pv)
            sd = math.sqrt(sum((x - mu) ** 2 for x in pv) / max(1, len(pv) - 1))
            sc = max(sd, floor)

            ser_s = [(float(r[v]) / div - mu) / sc for r in post_rows]
            ser_a = [abs(x) for x in ser_s]
            z_sgn[v] = ser_s
            z_abs[v] = ser_a
            win_max[v] = max(ser_a) if ser_a else 0.0

            k_hit = NO_BREACH_STEP
            for k, val in enumerate(ser_a):
                if val >= tau:
                    k_hit = k
                    break
            onset_step[v] = k_hit
            onset_score[v] = ser_a[k_hit] if k_hit < NO_BREACH_STEP else win_max[v]

        k_min = min(onset_step.values())
        cache.append(
            {
                "sample": s,
                "z_abs": z_abs,
                "z_sgn": z_sgn,
                "onset_step": onset_step,
                "onset_score": onset_score,
                "win_max": win_max,
                "fallback": k_min >= NO_BREACH_STEP,
            }
        )
    return cache


def rank_with_ve5_lagcap(
    cache: list[dict[str, object]],
    vars_list: list[str],
    truth_classes: dict[str, dict[str, object]],
    edges: list[tuple[str, str]],
    use_graph: bool = True,
    use_priors: bool = True,
    tau: float = TAU_SIGMA,
    lag_cap: int = LAG_CAP_STEPS,
) -> list[dict[str, object]]:
    """Run frozen V-E5-LagCap over pre-extracted trajectory cache."""
    vars_set = set(vars_list)
    idx_map = {v: i for i, v in enumerate(vars_list)}
    active_edges = [(u, v) for (u, v) in edges if u in vars_set and v in vars_set and u != v]

    preds: list[dict[str, object]] = []
    eps = 1e-12

    for item in cache:
        s = item["sample"]  # type: ignore[assignment]
        z_abs: dict[str, list[float]] = item["z_abs"]  # type: ignore[assignment]
        z_sgn: dict[str, list[float]] = item["z_sgn"]  # type: ignore[assignment]
        fb = bool(item["fallback"])

        cls = str(s["accident_class"])
        tinfo = truth_classes[cls]
        root_set = set(tinfo["root_var_set"])  # type: ignore[arg-type]
        strict_var = str(tinfo["strict_single_var"])

        pk: dict[str, int] = {v: 0 for v in vars_list} if fb else dict(item["onset_step"])  # type: ignore[arg-type]
        raw: dict[str, float] = dict(item["win_max"] if fb else item["onset_score"])        # type: ignore[arg-type]
        anom = {v for v in vars_list if pk[v] < NO_BREACH_STEP}
        cur = {v: math.log1p(raw[v]) for v in vars_list}

        if use_priors:
            for v in MFM_COMPENSATORY_ACTUATORS:
                if v in cur:
                    cur[v] *= 0.5

        edges_fired: list[str] = []
        if use_graph and active_edges:
            pa: dict[str, list[str]] = {v: [] for v in vars_list}
            for u, v in active_edges:
                if use_priors and u in MFM_RELIEF_VALVE_GUARDS:
                    k_u = pk[u] if pk[u] < NO_BREACH_STEP else 0
                    if k_u >= len(z_abs[u]) or z_abs[u][k_u] < tau:
                        continue
                if use_priors and (u in MFM_COMPENSATORY_ACTUATORS) and (v in MFM_RADIATION_MONITORS):
                    continue
                pa[v].append(u)

            e_wt = dict(cur)
            for rnd in range(2):
                credit = {v: 0.0 for v in vars_list}
                explained = {v: 0.0 for v in vars_list}
                for v in vars_list:
                    if v not in anom:
                        continue
                    valid_pa = [u for u in pa[v] if u in anom and 0 <= (pk[v] - pk[u]) <= lag_cap]
                    if not valid_pa:
                        continue
                    explained[v] = 1.0
                    tot = sum(e_wt[u] for u in valid_pa) + eps
                    for u in valid_pa:
                        credit[u] += (e_wt[u] / tot) * cur[v]
                        if rnd == 0:
                            edges_fired.append(f"{u}->{v}")
                nxt: dict[str, float] = {}
                for v in vars_list:
                    if v in anom:
                        nxt[v] = cur[v] * (1.0 - 0.5 * explained[v]) + 1.0 * credit[v]
                    else:
                        nxt[v] = cur[v]
                cur = nxt

        # Signed R2 pressurizer adjuster transfer (bit-for-bit identical to S3.1/S3.3/S3.4)
        if use_priors and ("VOL" in anom):
            k_min = min(pk.values())
            fb_now = [v for v in vars_list if pk[v] == k_min]
            top1_pre = max(fb_now, key=lambda v: (cur[v], -idx_map[v]))
            if top1_pre in {"LVPZ", "P"} and pk["VOL"] <= pk[top1_pre]:
                k_vol, k_adj = pk["VOL"], pk[top1_pre]
                vol_s = z_sgn["VOL"][k_vol] if k_vol < len(z_sgn["VOL"]) else 0.0
                void_s = z_sgn["VOID"][k_vol] if ("VOID" in z_sgn and k_vol < len(z_sgn["VOID"])) else 0.0
                lvpz_s = z_sgn["LVPZ"][k_adj] if ("LVPZ" in z_sgn and k_adj < len(z_sgn["LVPZ"])) else 0.0
                p_s = z_sgn["P"][k_adj] if ("P" in z_sgn and k_adj < len(z_sgn["P"])) else 0.0
                signed_loss = (vol_s <= -tau or void_s >= tau) and (lvpz_s <= -tau or p_s <= -tau)
                signed_gain = (vol_s >= tau) and (lvpz_s >= tau or p_s >= tau)
                if signed_loss or signed_gain:
                    xfer = 0.8 * cur[top1_pre]
                    cur["VOL"] += xfer
                    cur[top1_pre] -= xfer
                    other = "P" if top1_pre == "LVPZ" else "LVPZ"
                    if other in anom and pk[other] == k_min:
                        cur[other] *= 0.2

        # Conservative tie-aware ranking (exact match with S3.1; handles masked target safely)
        def best_rank_of(targets: set[str]) -> int:
            avail = [v for v in targets if v in cur]
            if not avail:
                return len(vars_list) + 1
            best_v = min(avail, key=lambda v: (pk[v], -cur[v]))
            b_pk, b_sc = pk[best_v], cur[best_v]
            strictly_better = 0
            tied_others = 0
            for v in vars_list:
                if v in targets:
                    continue
                if pk[v] < b_pk:
                    strictly_better += 1
                elif pk[v] == b_pk:
                    if cur[v] > b_sc + eps:
                        strictly_better += 1
                    elif abs(cur[v] - b_sc) <= eps:
                        tied_others += 1
            return 1 + strictly_better + tied_others

        order = sorted(vars_list, key=lambda v: (pk[v], -cur[v], idx_map[v]))
        rk_set = best_rank_of(root_set)
        rk_strict = best_rank_of({strict_var})
        preds.append(
            {
                "trajectory_id": s["trajectory_id"],
                "accident_class": cls,
                "source_region": s["source_region"],
                "group_id": s["group_id"],
                "top1_var": order[0],
                "top3_vars": "|".join(order[:3]),
                "rank_set": rk_set,
                "rank_strict": rk_strict,
                "hit1_set": rk_set == 1,
                "hit3_set": rk_set <= 3,
                "hit1_strict": rk_strict == 1,
                "hit3_strict": rk_strict <= 3,
                "rr_set": 1.0 / rk_set,
                "rr_strict": 1.0 / rk_strict,
                "edges_fired": "|".join(edges_fired[:20]),
            }
        )
    return preds


def summarize_preds(preds: list[dict[str, object]]) -> dict[str, object]:
    n = len(preds)
    per_cls: dict[str, dict[str, object]] = {}
    by_cls: dict[str, list[dict[str, object]]] = {}
    for p in preds:
        by_cls.setdefault(str(p["accident_class"]), []).append(p)
    for cls, items in sorted(by_cls.items()):
        m = len(items)
        per_cls[cls] = {
            "n": m,
            "hit1_set": round(sum(1 for x in items if x["hit1_set"]) / m, 4),
            "hit1_strict": round(sum(1 for x in items if x["hit1_strict"]) / m, 4),
            "hit3_set": round(sum(1 for x in items if x["hit3_set"]) / m, 4),
            "mrr_set": round(sum(float(x["rr_set"]) for x in items) / m, 4),
        }
    return {
        "n": n,
        "hit1_set": round(sum(1 for x in preds if x["hit1_set"]) / n, 4),
        "hit1_strict": round(sum(1 for x in preds if x["hit1_strict"]) / n, 4),
        "hit3_set": round(sum(1 for x in preds if x["hit3_set"]) / n, 4),
        "mrr_set": round(sum(float(x["rr_set"]) for x in preds) / n, 4),
        "mrr_strict": round(sum(float(x["rr_strict"]) for x in preds) / n, 4),
        "n_hit1_strict": sum(1 for x in preds if x["hit1_strict"]),
        "per_class": per_cls,
    }
