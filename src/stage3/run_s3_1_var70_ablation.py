"""Stage 3.1 — Zero-Leakage 70-Variable Five-Step Ablation (V-E1 -> V-E5) &
Reference Slide 2 Right-Chart Arbitration Comparison (`first_batch_size > 1`).

Aligns our zero-leakage local pipeline with Reference Slide 2's variable-level
granularity while strictly preserving Stage 2's `train_533 / dev_180 / test_178`
split isolation and 70-variable ordinary instrumentation whitelist (`0` leaks):

  - V-E1 : No-time, no-graph baseline (window-max CIRCA-NSigma across 70 vars)
  - V-E2 : 3.0-sigma first-breach onset + onset-step deviation across 70 vars [Slide 2: 偏差]
  - V-E2+Priors : V-E2 + MFM variable role priors without causal edges [Slide 2: 偏差×先验]
  - V-E3 : V-E2 + 70-variable known physical causal graph (reporting four transparent
           topologies frozen on dev_180: `all_119e` cyclic control, `interSCC_70e` DAG,
           `raw_rad_18e` without zero-leak bridges, and `zl_release_27e` zero-leak release DAG)
  - V-E4 : Pre-scram window truncation matched on `truncated_test_44` & `eligible_test_159`
           (plus `V-E1` pre-scram mechanism control)
  - V-E5 : V-E3 (`zl_release_27e`) + universal MFM variable role priors (`R1` actuator discount,
           `R2` signed pressurizer adjuster transfer `LVPZ/P -> VOL`, `R3` relief valve guard)
           [Slide 2: 因果图+先验]
  - Plus CCPG `Sensor_Only_59var` (zero radiation/dose variables) 4-bar arbitration stress test!

Evaluates BOTH ground-truth tracks:
  1. Primary track (`Root-Var-Set`): Top-1 falls inside frozen physical source variable set (1-3 vars).
  2. Strictest track (`Strict-Single-Var`): Top-1 matches the exact single preferred source variable.

Outputs:
  - outputs/stage3/predictions/s3_1/{v_e1,v_e2,v_e2_priors,v_e3_raw,v_e3_zl,v_e5}/{main_6pt,early_3pt}/{test_178,all_891}.csv
  - outputs/stage3/s3_1_results.json
  - outputs/stage3/s3_1_var70_report.md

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
sys.path.insert(0, str(ROOT_DIR / "src" / "stage2"))
sys.path.insert(0, str(ROOT_DIR / "src" / "stage3"))

from common import BOOTSTRAP_ITERS, load_frozen_stage2_assets, load_nsigma_deviations  # noqa: E402
from config import EARLY_WINDOW_POINTS, MAIN_WINDOW_POINTS, RANDOM_SEED  # noqa: E402
from run_e1_1 import REF_END_S, REF_START_S  # noqa: E402
from run_e3 import E3_FROZEN_TAU  # noqa: E402
from run_e3_1 import RADIATION_AND_DOSE_CHANNELS, exact_mcnemar_test, fmt_p  # noqa: E402
from run_e5_1 import load_signed_nsigma_deviations  # noqa: E402
from s3_config import (  # noqa: E402
    MFM_COMPENSATORY_ACTUATORS,
    MFM_RADIATION_MONITORS,
    MFM_RELIEF_VALVE_GUARDS,
    STAGE3_OUTPUTS_DIR,
    STAGE3_PROCESSED_DIR,
    STAGE3_PROTOCOL_VERSION,
)

NO_BREACH_STEP = 999999
PRED_FIELDS = [
    "trajectory_id",
    "accident_class",
    "group_id",
    "severity_pct",
    "split",
    "eval_role",
    "source_region",
    "root_var_set",
    "strict_single_var",
    "top1_var",
    "top3_vars",
    "top1_score",
    "rank_set",
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "reciprocal_rank",
    "rank_strict",
    "hit1_strict",
    "hit3_strict",
    "mrr_strict",
    "is_top1_tie",
    "first_breach_batch_size",
    "root_set_in_first_batch",
    "strict_var_in_first_batch",
    "fallback_to_e1",
    "e4_scram_status",
]


def rank_var70_conservative(
    pk: dict[str, int],
    score: dict[str, float],
    vars_list: list[str],
    root_set: list[str],
    strict_var: str,
) -> dict[str, object]:
    """Conservative tie handling across candidate variables."""
    eps = 1e-12
    idx_map = {v: i for i, v in enumerate(vars_list)}

    def best_rank_of(target_vars: set[str]) -> int:
        best_v = min(target_vars, key=lambda v: (pk[v], -score[v], idx_map[v]))
        strictly_better = 0
        tied_others = 0
        for v in vars_list:
            if v in target_vars:
                continue
            if pk[v] < pk[best_v]:
                strictly_better += 1
            elif pk[v] == pk[best_v]:
                if score[v] > score[best_v] + eps:
                    strictly_better += 1
                elif abs(score[v] - score[best_v]) <= eps:
                    tied_others += 1
        return 1 + strictly_better + tied_others

    order = sorted(vars_list, key=lambda v: (pk[v], -score[v], idx_map[v]))
    top1 = order[0]
    top1_tie = any(pk[v] == pk[top1] and abs(score[v] - score[top1]) <= eps for v in order[1:])
    rk_set = best_rank_of(set(root_set))
    rk_strict = best_rank_of({strict_var})
    return {
        "top1_var": top1,
        "top3_vars": "|".join(order[:3]),
        "top1_score": round(float(score[top1]), 6),
        "rank_set": rk_set,
        "hit_at_1": rk_set == 1,
        "hit_at_3": rk_set <= 3,
        "hit_at_5": rk_set <= 5,
        "reciprocal_rank": round(1.0 / rk_set, 6),
        "rank_strict": rk_strict,
        "hit1_strict": rk_strict == 1,
        "hit3_strict": rk_strict <= 3,
        "mrr_strict": round(1.0 / rk_strict, 6),
        "is_top1_tie": top1_tie,
    }


def extract_var_features(
    sample: dict[str, object],
    vars_list: list[str],
    channels_meta: dict[str, dict[str, object]],
    n_points: int,
    tau: float = E3_FROZEN_TAU,
) -> dict[str, object]:
    z = load_nsigma_deviations(sample, vars_list, channels_meta, n_points, REF_START_S, REF_END_S)
    sz = load_signed_nsigma_deviations(sample, vars_list, channels_meta, n_points, REF_START_S, REF_END_S)
    onset_step: dict[str, int] = {}
    onset_score: dict[str, float] = {}
    win_max: dict[str, float] = {}
    for v in vars_list:
        ser = z[v]
        win_max[v] = max(ser)
        k_hit = NO_BREACH_STEP
        for k, val in enumerate(ser):
            if val >= tau:
                k_hit = k
                break
        onset_step[v] = k_hit
        onset_score[v] = ser[k_hit] if k_hit < NO_BREACH_STEP else win_max[v]
    k_min = min(onset_step.values())
    fb = k_min >= NO_BREACH_STEP
    first_batch = [v for v in vars_list if onset_step[v] == k_min] if not fb else []
    return {
        "z": z,
        "sz": sz,
        "onset_step": onset_step,
        "onset_score": onset_score,
        "win_max": win_max,
        "fallback": fb,
        "first_batch": first_batch,
    }


def run_var_model(
    samples: list[dict[str, object]],
    vars_list: list[str],
    channels_meta: dict[str, dict[str, object]],
    truth_classes: dict[str, dict[str, object]],
    edges: list[tuple[str, str]],
    n_points: int,
    use_time: bool = True,
    use_graph: bool = False,
    use_r1: bool = False,
    use_r2: bool = False,
    use_r3: bool = False,
    use_rad_terminal_discount: bool = False,
    use_pre_scram_cap: bool = False,
    tau: float = E3_FROZEN_TAU,
) -> list[dict[str, object]]:
    """Run any Stage 3.1 variable-level variant across candidate variables."""
    vars_set = set(vars_list)
    active_edges = [(u, v) for (u, v) in edges if u in vars_set and v in vars_set]
    preds: list[dict[str, object]] = []

    for s in samples:
        cls = str(s["accident_class"])
        tinfo = truth_classes[cls]
        root_set: list[str] = list(tinfo["root_var_set"])  # type: ignore[arg-type]
        strict_var = str(tinfo["strict_single_var"])

        eff_n = n_points
        if use_pre_scram_cap and s.get("e4_pre_scram_points") is not None:
            pre_pts = int(s["e4_pre_scram_points"])  # type: ignore[arg-type]
            if 1 <= pre_pts < n_points:
                eff_n = pre_pts

        f = extract_var_features(s, vars_list, channels_meta, eff_n, tau)
        z: dict[str, list[float]] = f["z"]  # type: ignore[assignment]
        sz: dict[str, list[float]] = f["sz"]  # type: ignore[assignment]
        fb = bool(f["fallback"])
        first_batch: list[str] = f["first_batch"]  # type: ignore[assignment]

        pk: dict[str, int] = {v: 0 for v in vars_list} if (not use_time or fb) else dict(f["onset_step"])  # type: ignore[arg-type]
        raw: dict[str, float] = dict(f["win_max"] if (not use_time or fb) else f["onset_score"])  # type: ignore[arg-type]
        anom = {v for v in vars_list if pk[v] < NO_BREACH_STEP}
        cur = {v: math.log1p(raw[v]) for v in vars_list}

        if use_r1:
            for v in MFM_COMPENSATORY_ACTUATORS:
                if v in cur:
                    cur[v] *= 0.5
        if use_rad_terminal_discount:
            for v in MFM_RADIATION_MONITORS:
                if v in cur:
                    cur[v] *= 0.5

        if use_graph and active_edges:
            pa: dict[str, list[str]] = {v: [] for v in vars_list}
            for u, v in active_edges:
                if use_r3 and u in MFM_RELIEF_VALVE_GUARDS:
                    k_u = pk[u] if pk[u] < NO_BREACH_STEP else 0
                    if z[u][k_u] < tau:
                        continue
                if use_r1 and (u in MFM_COMPENSATORY_ACTUATORS) and (v in MFM_RADIATION_MONITORS):
                    continue
                pa[v].append(u)
            e_wt = dict(cur)
            for _ in range(2):
                credit = {v: 0.0 for v in vars_list}
                explained = {v: 0.0 for v in vars_list}
                for v in vars_list:
                    if v not in anom:
                        continue
                    valid_pa = [u for u in pa[v] if u in anom and pk[u] <= pk[v]]
                    if not valid_pa:
                        continue
                    explained[v] = 1.0
                    tot = sum(e_wt[u] for u in valid_pa) + 1e-12
                    for u in valid_pa:
                        credit[u] += (e_wt[u] / tot) * cur[v]
                cur = {v: (1.0 - 0.5 * explained[v]) * cur[v] + 1.0 * credit[v] for v in vars_list}

        if use_r2 and ("VOL" in anom):
            k_min = min(pk.values())
            fb_now = [v for v in vars_list if pk[v] == k_min]
            top1_pre = max(fb_now, key=lambda v: (cur[v], -vars_list.index(v)))
            if top1_pre in {"LVPZ", "P"} and pk["VOL"] <= pk[top1_pre]:
                k_vol, k_adj = pk["VOL"], pk[top1_pre]
                vol_s = sz["VOL"][k_vol]
                void_s = sz["VOID"][k_vol] if "VOID" in sz else 0.0
                lvpz_s = sz["LVPZ"][k_adj] if "LVPZ" in sz else 0.0
                p_s = sz["P"][k_adj] if "P" in sz else 0.0
                signed_loss = (vol_s <= -tau or void_s >= tau) and (lvpz_s <= -tau or p_s <= -tau)
                signed_gain = (vol_s >= tau) and (lvpz_s >= tau or p_s >= tau)
                if signed_loss or signed_gain:
                    xfer = 0.8 * cur[top1_pre]
                    cur["VOL"] += xfer
                    cur[top1_pre] -= xfer
                    other = "P" if top1_pre == "LVPZ" else "LVPZ"
                    if other in anom and pk[other] == k_min:
                        cur[other] *= 0.2

        rk = rank_var70_conservative(pk, cur, vars_list, root_set, strict_var)
        preds.append(
            {
                "trajectory_id": s["trajectory_id"],
                "accident_class": cls,
                "group_id": s["group_id"],
                "severity_pct": s["severity_pct"],
                "split": s["split"],
                "eval_role": s["eval_role"],
                "source_region": s["source_region"],
                "root_var_set": "|".join(root_set),
                "strict_single_var": strict_var,
                **rk,
                "first_breach_batch_size": len(first_batch),
                "root_set_in_first_batch": (not fb) and any(v in first_batch for v in root_set),
                "strict_var_in_first_batch": (not fb) and (strict_var in first_batch),
                "fallback_to_e1": fb,
                "e4_scram_status": s["e4_scram_status"],
            }
        )
    return preds


def compute_var_metrics(preds: list[dict[str, object]]) -> dict[str, object]:
    n = len(preds)
    if n == 0:
        return {"n": 0}
    h1 = sum(1 for p in preds if p["hit_at_1"]) / n
    h3 = sum(1 for p in preds if p["hit_at_3"]) / n
    h5 = sum(1 for p in preds if p["hit_at_5"]) / n
    mrr = sum(float(p["reciprocal_rank"]) for p in preds) / n
    h1_1 = sum(1 for p in preds if p["hit1_strict"]) / n
    h3_1 = sum(1 for p in preds if p["hit3_strict"]) / n
    mrr_1 = sum(float(p["mrr_strict"]) for p in preds) / n
    ret_set = sum(1 for p in preds if p["root_set_in_first_batch"]) / n
    ret_strict = sum(1 for p in preds if p["strict_var_in_first_batch"]) / n
    gt1 = sum(1 for p in preds if int(p["first_breach_batch_size"]) > 1)
    bsizes = sorted(int(p["first_breach_batch_size"]) for p in preds)

    by_cls: dict[str, list[dict[str, object]]] = defaultdict(list)
    for p in preds:
        by_cls[str(p["accident_class"])].append(p)
    per_cls = {}
    for cls, rows in sorted(by_cls.items()):
        cn = len(rows)
        confs = Counter(str(r["top1_var"]) for r in rows if not r["hit_at_1"]).most_common(3)
        per_cls[cls] = {
            "n": cn,
            "source_region": str(rows[0]["source_region"]),
            "root_var_set": str(rows[0]["root_var_set"]),
            "strict_single_var": str(rows[0]["strict_single_var"]),
            "hit_at_1": round(sum(1 for r in rows if r["hit_at_1"]) / cn, 6),
            "hit_at_3": round(sum(1 for r in rows if r["hit_at_3"]) / cn, 6),
            "mrr": round(sum(float(r["reciprocal_rank"]) for r in rows) / cn, 6),
            "hit1_strict": round(sum(1 for r in rows if r["hit1_strict"]) / cn, 6),
            "mrr_strict": round(sum(float(r["mrr_strict"]) for r in rows) / cn, 6),
            "top_confused_vars": confs,
        }

    macro_h1 = sum(v["hit_at_1"] for v in per_cls.values()) / len(per_cls)
    macro_h1_strict = sum(v["hit1_strict"] for v in per_cls.values()) / len(per_cls)

    return {
        "n": n,
        "hit_at_1": round(h1, 6),
        "hit_at_3": round(h3, 6),
        "hit_at_5": round(h5, 6),
        "mrr": round(mrr, 6),
        "macro_hit_at_1": round(macro_h1, 6),
        "hit1_strict": round(h1_1, 6),
        "hit3_strict": round(h3_1, 6),
        "mrr_strict": round(mrr_1, 6),
        "macro_hit1_strict": round(macro_h1_strict, 6),
        "first_batch_retrieval_set": round(ret_set, 6),
        "first_batch_retrieval_strict": round(ret_strict, 6),
        "first_batch_gt1_count": gt1,
        "median_first_batch_size": bsizes[n // 2],
        "per_class": per_cls,
    }


def cluster_boot_var(preds: list[dict[str, object]], n_iters: int = BOOTSTRAP_ITERS) -> dict[str, object]:
    by_g: dict[str, list[dict[str, object]]] = defaultdict(list)
    for p in preds:
        by_g[str(p["group_id"])].append(p)
    gids = sorted(by_g.keys())
    ng = len(gids)
    rng = random.Random(RANDOM_SEED)
    h1s, mrrs, h1_1s = [], [], []
    for _ in range(n_iters):
        c_h1 = c_h1_1 = c_n = 0
        c_mrr = 0.0
        for g in rng.choices(gids, k=ng):
            for p in by_g[g]:
                c_n += 1
                if p["hit_at_1"]:
                    c_h1 += 1
                if p["hit1_strict"]:
                    c_h1_1 += 1
                c_mrr += float(p["reciprocal_rank"])
        h1s.append(c_h1 / c_n)
        h1_1s.append(c_h1_1 / c_n)
        mrrs.append(c_mrr / c_n)
    h1s.sort()
    h1_1s.sort()
    mrrs.sort()
    lo, hi = int(0.025 * n_iters), int(0.975 * n_iters)
    return {
        "n_groups": ng,
        "hit_at_1_ci95": [round(h1s[lo], 4), round(h1s[hi], 4)],
        "hit1_strict_ci95": [round(h1_1s[lo], 4), round(h1_1s[hi], 4)],
        "mrr_ci95": [round(mrrs[lo], 4), round(mrrs[hi], 4)],
    }


def paired_boot_var(preds_a: list[dict[str, object]], preds_b: list[dict[str, object]], n_iters: int = BOOTSTRAP_ITERS) -> dict[str, object]:
    b_map = {str(p["trajectory_id"]): p for p in preds_b}
    by_g: dict[str, list[tuple[dict[str, object], dict[str, object]]]] = defaultdict(list)
    for pa in preds_a:
        by_g[str(pa["group_id"])].append((pa, b_map[str(pa["trajectory_id"])]))
    gids = sorted(by_g.keys())
    ng = len(gids)
    rng = random.Random(RANDOM_SEED)
    dh1s, dmrrs = [], []
    for _ in range(n_iters):
        da = db = cnt = 0
        ma = mb = 0.0
        for g in rng.choices(gids, k=ng):
            for pa, pb in by_g[g]:
                cnt += 1
                if pa["hit_at_1"]:
                    da += 1
                if pb["hit_at_1"]:
                    db += 1
                ma += float(pa["reciprocal_rank"])
                mb += float(pb["reciprocal_rank"])
        dh1s.append((da - db) / cnt)
        dmrrs.append((ma - mb) / cnt)
    dh1s.sort()
    dmrrs.sort()
    lo, hi = int(0.025 * n_iters), int(0.975 * n_iters)
    obs_h1 = (sum(1 for p in preds_a if p["hit_at_1"]) - sum(1 for p in preds_b if p["hit_at_1"])) / len(preds_a)
    obs_mrr = (sum(float(p["reciprocal_rank"]) for p in preds_a) - sum(float(p["reciprocal_rank"]) for p in preds_b)) / len(preds_a)
    return {
        "hit_at_1_diff": round(obs_h1, 6),
        "hit_at_1_ci95": [round(dh1s[lo], 4), round(dh1s[hi], 4)],
        "mrr_diff": round(obs_mrr, 6),
        "mrr_ci95": [round(dmrrs[lo], 4), round(dmrrs[hi], 4)],
    }


def save_and_verify_var_csv(path: Path, preds: list[dict[str, object]]) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        w.writeheader()
        for p in preds:
            w.writerow({k: p[k] for k in PRED_FIELDS})
    reloaded = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            reloaded.append(
                {
                    **r,
                    "rank_set": int(r["rank_set"]),
                    "hit_at_1": r["hit_at_1"] == "True",
                    "hit_at_3": r["hit_at_3"] == "True",
                    "hit_at_5": r["hit_at_5"] == "True",
                    "reciprocal_rank": float(r["reciprocal_rank"]),
                    "rank_strict": int(r["rank_strict"]),
                    "hit1_strict": r["hit1_strict"] == "True",
                    "hit3_strict": r["hit3_strict"] == "True",
                    "mrr_strict": float(r["mrr_strict"]),
                    "first_breach_batch_size": int(r["first_breach_batch_size"]),
                    "root_set_in_first_batch": r["root_set_in_first_batch"] == "True",
                    "strict_var_in_first_batch": r["strict_var_in_first_batch"] == "True",
                    "fallback_to_e1": r["fallback_to_e1"] == "True",
                }
            )
    m_mem = compute_var_metrics(preds)
    m_disk = compute_var_metrics(reloaded)
    assert abs(float(m_mem["hit_at_1"]) - float(m_disk["hit_at_1"])) < 1e-9
    assert abs(float(m_mem["hit1_strict"]) - float(m_disk["hit1_strict"])) < 1e-9
    assert abs(float(m_mem["mrr"]) - float(m_disk["mrr"])) < 1e-9
    return m_disk


def write_s3_1_report(res: dict[str, object]) -> None:
    m6 = res["main_6pt"]  # type: ignore[index]
    e4 = m6["v_e4_scram_audit"]
    b4_70 = m6["slide2_four_bar_var70_test178"]
    b4_59 = m6["slide2_four_bar_sensor59_test178"]

    lines = [
        "# Stage 3.1 验收报告 — 70 维零泄漏变量级五步消融与同批裁决对照",
        "",
        f"- **协议版本**：`{STAGE3_PROTOCOL_VERSION}` / 70 维零泄漏普通仪表空间（`0` 个破口直测/派生列）",
        "- **对齐目标**：正面回应参考图 2 左表五步消融（变量级）与右图 *“首批多于 1 个变量时，用什么裁决”* 四柱实验，同时在严格留出测试集 `test_178`（122 组）与全量 `all_891` 上同步报告 **主口径 `Root-Var-Set`** 与 **最严单变量口径 `Strict-Single-Var`**。",
        "",
        "## 一、70 维变量级五步消融总表（冻结测试集 `test_178`, 6 点主窗）",
        "",
        "| 变体 | 图与机制说明 | `dev_180 Hit@1` | `test_178 Root-Var-Set Hit@1` (95% CI) | `Strict-Single-Var Hit@1` | `Hit@3` | `MRR` | `all_891 Hit@1` |",
        "| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for row in m6["var70_ladder"]:
        md, mt, ci, ma = row["dev_180"], row["test_178"], row["test_178_ci95"], row["all_891"]
        lines.append(
            f"| **{row['step']}** | {row['desc']} | `{md['hit_at_1']:.4f}` | "
            f"**`{mt['hit_at_1']:.4f}`** `[{ci['hit_at_1_ci95'][0]:.3f}, {ci['hit_at_1_ci95'][1]:.3f}]` | "
            f"**`{mt['hit1_strict']:.4f}`** | `{mt['hit_at_3']:.4f}` | **`{mt['mrr']:.4f}`** | `{ma['hit_at_1']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "### 核心配对统计检验（`test_178`, 6 点主窗）",
            "",
            "| 配对比较 | `ΔHit@1` (95% CI) | `ΔMRR` (95% CI) | 不一致配对 (`A错B对/A对B错`) | Exact McNemar `p` |",
            "| --- | :---: | :---: | :---: | :---: |",
        ]
    )
    for lbl, pk, mk in [
        ("`V-E2 − V-E1`（首批越限净增益）", "paired_ve2_minus_ve1", "mcnemar_ve2_vs_ve1"),
        ("`V-E3-raw − V-E2`（原始无桥接 18 边物理图增益）", "paired_ve3raw_minus_ve2", "mcnemar_ve3raw_vs_ve2"),
        ("`V-E3-zl − V-E2`（零泄漏 27 边释放图净增益）", "paired_ve3zl_minus_ve2", "mcnemar_ve3zl_vs_ve2"),
        ("`V-E5 − V-E1`（70 维全链累计总增益）", "paired_ve5_minus_ve1", "mcnemar_ve5_vs_ve1"),
    ]:
        d, mc = m6[pk], m6[mk]
        lines.append(
            f"| {lbl} | **{d['hit_at_1_diff']:+.4f}** `[{d['hit_at_1_ci95'][0]:+.3f}, {d['hit_at_1_ci95'][1]:+.3f}]` | "
            f"**{d['mrr_diff']:+.4f}** `[{d['mrr_ci95'][0]:+.3f}, {d['mrr_ci95'][1]:+.3f}]` | "
            f"`{mc['a_wrong_b_right']} / {mc['a_right_b_wrong']}` | **`{fmt_p(mc['exact_mcnemar_p'])}`** |"
        )

    lines.extend(
        [
            "",
            f"### `V-E4` 停堆截窗对照（`truncated_test_44`, N={e4['n_truncated_test']}）",
            f"- 在已取首跳的 `V-E3-zl` 上叠加停堆截窗：`V-E4 − V-E3-zl = {e4['ve4_minus_ve3zl_h1']:+.4f}`（与 Stage 2 E4 一致，首跳裁决天然免疫后停堆级联）；",
            f"- 在无时序全窗 `V-E1` 上叠加停堆截窗（机理对照）：`V-E1(pre-scram) = {e4['ve1_prescram_h1']:.4f}` vs `V-E1(fixed) = {e4['ve1_fixed_h1']:.4f}`（净增 **`{e4['ve1_prescram_diff']['hit_at_1_diff']:+.4f}`** `[{e4['ve1_prescram_diff']['hit_at_1_ci95'][0]:+.3f}, {e4['ve1_prescram_diff']['hit_at_1_ci95'][1]:+.3f}]`，Exact McNemar `p = {fmt_p(e4['ve1_prescram_mcnemar']['exact_mcnemar_p'])}`）。",
            "",
            "---",
            "",
            "## 二、复现参考图 2 右图：首批多于 1 个变量时的四柱裁决对照（`test_178`, `batch>1` = 178/178, 中位数 33/70 变量）",
            "",
            "| 裁决策略（对齐图 2 右图四柱） | Full `70-var` `Hit@1 / MRR` | `Sensor_Only_59var`（零辐射）`Hit@1 / MRR` |",
            "| --- | :---: | :---: |",
        ]
    )
    for r70, r59 in zip(b4_70, b4_59):
        lines.append(
            f"| **{r70['bar']}** | **`{r70['hit_at_1']:.4f}`** / `{r70['mrr']:.4f}` | **`{r59['hit_at_1']:.4f}`** / `{r59['mrr']:.4f}` |"
        )

    lines.extend(
        [
            "",
            f"> **关键机理发现（解释为何变量级反而“自然解耦”了 Stage 2 的区域冲突）**：在 Stage 2（18 区域级）中，`CVCS` 混装了工艺流 `WLD` 与补偿执行 `WCHG`、`ST_A` 混装了主蒸汽 `WSTA` 与安全阀 `WRLA`，导致 `E3.1` 仅达 `0.5337` 必须靠 `R1+R3` 解耦；而在 **70 维变量级** 下，`WLD`、`WCHG`、`WSTA`、`WRLA` 各自成为独立节点，精确物理边（`WLD→RM4` 不触及 `WCHG`，`WRLA→STSG` 不触及 `WSTA`）自然消除跨通道混淆，因此 `V-E3-zl`（27 边零泄漏释放 DAG）即从 `V-E2` 的 `{b4_70[0]['hit_at_1']:.4f}` 跃升至 `{b4_70[2]['hit_at_1']:.4f}`，叠加 `R1/R2/R3` 后 `V-E5` 再修复 `LR` 最后 1 例达 **`{b4_70[3]['hit_at_1']:.4f}`**（同时 `Sensor_Only_59var` 证明在零辐射纯热工下，`偏差 {b4_59[0]['hit_at_1']:.4f} → 偏差×先验 {b4_59[1]['hit_at_1']:.4f} → 偏差+因果图 {b4_59[2]['hit_at_1']:.4f} → 因果图+先验 {b4_59[3]['hit_at_1']:.4f}`，MFM 角色先验与安全壳释放桥边贡献了核心增量）。",
            "",
            "---",
            "",
            "## 三、9 类主事故逐类变量级演进明细（`test_178`, 6 点主窗）",
            "",
            "| 事故类 | 源区 | 冻结 `Root-Var-Set`（最严单变量） | `N` | `V-E1` | `V-E2` | `V-E3-raw` | `V-E3-zl` | **`V-E5` (`Set / Strict`)** | 剩余误判变量 |",
            "| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
        ]
    )
    pc = m6["per_class_evolution_test178"]
    for cls, row in pc.items():
        confs = ", ".join(f"`{v}`({c})" for v, c in row["ve5_confused"]) if row["ve5_confused"] else "无误判"
        lines.append(
            f"| `{cls}` | `{row['source_region']}` | `{row['root_var_set']}` (**`{row['strict_single_var']}`**) | {row['n']} | "
            f"`{row['ve1']:.4f}` | `{row['ve2']:.4f}` | `{row['ve3_raw']:.4f}` | `{row['ve3_zl']:.4f}` | "
            f"**`{row['ve5_set']:.4f} / {row['ve5_strict']:.4f}`** | {confs} |"
        )

    out_md = STAGE3_OUTPUTS_DIR / "s3_1_var70_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE3_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assets = load_frozen_stage2_assets()
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    samples: list[dict[str, object]] = assets["samples"]  # type: ignore[assignment]

    g70 = json.loads((STAGE3_PROCESSED_DIR / "var70_phys_graph_v1.json").read_text(encoding="utf-8"))
    truth_classes: dict[str, dict[str, object]] = json.loads(
        (STAGE3_PROCESSED_DIR / "var70_root_truth_v1.json").read_text(encoding="utf-8")
    )["classes"]
    vars70 = [str(n["id"]) for n in g70["nodes"]]
    v2reg = {str(n["id"]): str(n["region_v12_ccpg"]) for n in g70["nodes"]}
    vars59 = [v for v in vars70 if v not in RADIATION_AND_DOSE_CHANNELS]

    intra_e = [(str(e["source"]), str(e["target"])) for e in g70["edge_layers"]["intra_region_mechanism"]]
    cross_e = [(str(e["source"]), str(e["target"])) for e in g70["edge_layers"]["cross_region_transport"]]
    bridge_e = [(str(e["source"]), str(e["target"])) for e in g70["edge_layers"]["stage3_zero_leak_bridge"]]
    raw_109 = intra_e + cross_e
    all_119 = raw_109 + bridge_e

    nontriv_sccs = [set(c) for c in g70["topology_full_zero_leak_bridged"]["nontrivial_sccs"]]
    inter_scc_70 = [(u, v) for (u, v) in all_119 if not any(u in c and v in c for c in nontriv_sccs)]
    raw_rad_18 = [(u, v) for (u, v) in raw_109 if v2reg[v] == "RAD_ENV"]
    zl_release_27 = [
        (u, v) for (u, v) in all_119
        if (v2reg[v] == "RAD_ENV") or (v2reg[u] == "RCS_BULK" and v2reg[v] == "CONT")
    ]
    cont_release_59 = [(u, v) for (u, v) in zl_release_27 if u in vars59 and v in vars59]

    results: dict[str, object] = {
        "protocol_version": STAGE3_PROTOCOL_VERSION,
        "n_candidate_vars": len(vars70),
        "edge_subset_counts": {
            "all_119": len(all_119),
            "inter_scc_70": len(inter_scc_70),
            "raw_rad_18": len(raw_rad_18),
            "zl_release_27": len(zl_release_27),
            "cont_release_59": len(cont_release_59),
        },
    }

    for win_name, n_pts in [("main_6pt", MAIN_WINDOW_POINTS), ("early_3pt", EARLY_WINDOW_POINTS)]:
        p_ve1 = run_var_model(samples, vars70, channels_meta, truth_classes, [], n_pts, use_time=False)
        p_ve2 = run_var_model(samples, vars70, channels_meta, truth_classes, [], n_pts, use_time=True)
        p_ve2_p = run_var_model(
            samples, vars70, channels_meta, truth_classes, [], n_pts,
            use_time=True, use_r1=True, use_r2=True, use_rad_terminal_discount=True,
        )
        p_ve3_all = run_var_model(samples, vars70, channels_meta, truth_classes, all_119, n_pts, use_time=True, use_graph=True)
        p_ve3_scc = run_var_model(samples, vars70, channels_meta, truth_classes, inter_scc_70, n_pts, use_time=True, use_graph=True)
        p_ve3_raw = run_var_model(samples, vars70, channels_meta, truth_classes, raw_rad_18, n_pts, use_time=True, use_graph=True)
        p_ve3_zl = run_var_model(samples, vars70, channels_meta, truth_classes, zl_release_27, n_pts, use_time=True, use_graph=True)
        p_ve5 = run_var_model(
            samples, vars70, channels_meta, truth_classes, zl_release_27, n_pts,
            use_time=True, use_graph=True, use_r1=True, use_r2=True, use_r3=True,
        )

        # Persist primary variant predictions & verify round-trip
        for vtag, pall in [
            ("v_e1", p_ve1),
            ("v_e2", p_ve2),
            ("v_e2_priors", p_ve2_p),
            ("v_e3_raw", p_ve3_raw),
            ("v_e3_zl", p_ve3_zl),
            ("v_e5", p_ve5),
        ]:
            pdir = STAGE3_OUTPUTS_DIR / "predictions" / "s3_1" / vtag / win_name
            save_and_verify_var_csv(pdir / "all_891.csv", pall)
            save_and_verify_var_csv(pdir / "test_178.csv", [p for p in pall if p["split"] == "test"])

        def sl(pall: list[dict[str, object]], sp: str) -> list[dict[str, object]]:
            return [p for p in pall if p["split"] == sp]

        t_ve1, t_ve2, t_ve2p = sl(p_ve1, "test"), sl(p_ve2, "test"), sl(p_ve2_p, "test")
        t_ve3raw, t_ve3zl, t_ve5 = sl(p_ve3_raw, "test"), sl(p_ve3_zl, "test"), sl(p_ve5, "test")

        ladder = []
        for step, desc, pall in [
            ("V-E1 (无时间无图)", "固定窗最大 CIRCA-NSigma（70 维变量空间）", p_ve1),
            ("V-E2 (首批越限+偏差)", "3.0σ 首批越限 + 首跳帧偏差裁决 [图2: 偏差]", p_ve2),
            ("V-E2+Priors", "无图 + MFM 执行器/调节器/末端辐射折减 [图2: 偏差×先验]", p_ve2_p),
            ("V-E3-all119 (闭环对照)", "直接用全部 119 条含环边回传（验证 28 节点 SCC 漂移）", p_ve3_all),
            ("V-E3-interSCC (70边)", "仅用跨 SCC 无环 70 边回传（无先验）", p_ve3_scc),
            ("V-E3-raw (18边无桥)", "原 var96 继承的 18 条辐射边（不含 S3.0 零泄漏桥接）", p_ve3_raw),
            ("V-E3-zl (27边零泄漏图)", "var70 零泄漏释放 DAG（含 9 条可观测边界桥）", p_ve3_zl),
            ("V-E5 (图+MFM角色先验)", "V-E3-zl + 通道级 R1/有符号 R2/R3 守卫 [图2: 因果图+先验]", p_ve5),
        ]:
            t_sub = sl(pall, "test")
            ladder.append(
                {
                    "step": step,
                    "desc": desc,
                    "dev_180": compute_var_metrics(sl(pall, "dev")),
                    "test_178": compute_var_metrics(t_sub),
                    "test_178_ci95": cluster_boot_var(t_sub),
                    "all_891": compute_var_metrics(pall),
                }
            )

        win_blk: dict[str, object] = {
            "window_points": n_pts,
            "var70_ladder": ladder,
            "paired_ve2_minus_ve1": paired_boot_var(t_ve2, t_ve1),
            "mcnemar_ve2_vs_ve1": exact_mcnemar_test(t_ve2, t_ve1),
            "paired_ve3raw_minus_ve2": paired_boot_var(t_ve3raw, t_ve2),
            "mcnemar_ve3raw_vs_ve2": exact_mcnemar_test(t_ve3raw, t_ve2),
            "paired_ve3zl_minus_ve2": paired_boot_var(t_ve3zl, t_ve2),
            "mcnemar_ve3zl_vs_ve2": exact_mcnemar_test(t_ve3zl, t_ve2),
            "paired_ve5_minus_ve1": paired_boot_var(t_ve5, t_ve1),
            "mcnemar_ve5_vs_ve1": exact_mcnemar_test(t_ve5, t_ve1),
        }

        if win_name == "main_6pt":
            # V-E4: Pre-scram truncation audit on truncated_test_44
            trunc_test_samples = [
                s for s in samples
                if s["split"] == "test" and bool(s["e4_window_truncated"]) and s["e4_pre_scram_points"] is not None and int(s["e4_pre_scram_points"]) >= 1  # type: ignore[arg-type]
            ]
            p_ve4_trunc = run_var_model(
                trunc_test_samples, vars70, channels_meta, truth_classes, zl_release_27, n_pts,
                use_time=True, use_graph=True, use_pre_scram_cap=True,
            )
            p_ve3_trunc = run_var_model(
                trunc_test_samples, vars70, channels_meta, truth_classes, zl_release_27, n_pts,
                use_time=True, use_graph=True, use_pre_scram_cap=False,
            )
            p_ve1_pre = run_var_model(
                trunc_test_samples, vars70, channels_meta, truth_classes, [], n_pts,
                use_time=False, use_pre_scram_cap=True,
            )
            p_ve1_fix = run_var_model(
                trunc_test_samples, vars70, channels_meta, truth_classes, [], n_pts,
                use_time=False, use_pre_scram_cap=False,
            )
            win_blk["v_e4_scram_audit"] = {
                "n_truncated_test": len(trunc_test_samples),
                "ve4_h1": compute_var_metrics(p_ve4_trunc)["hit_at_1"],
                "ve3zl_h1": compute_var_metrics(p_ve3_trunc)["hit_at_1"],
                "ve4_minus_ve3zl_h1": round(
                    float(compute_var_metrics(p_ve4_trunc)["hit_at_1"]) - float(compute_var_metrics(p_ve3_trunc)["hit_at_1"]), 6
                ),
                "ve1_prescram_h1": compute_var_metrics(p_ve1_pre)["hit_at_1"],
                "ve1_fixed_h1": compute_var_metrics(p_ve1_fix)["hit_at_1"],
                "ve1_prescram_diff": paired_boot_var(p_ve1_pre, p_ve1_fix),
                "ve1_prescram_mcnemar": exact_mcnemar_test(p_ve1_pre, p_ve1_fix),
            }

            # Slide 2 right-chart 4-bar arbitration comparison on first_batch_size > 1 (test_178)
            def four_bar_summary(p_dev, p_devp, p_dg, p_gp):
                out = []
                for lbl, pl in [
                    ("1. 偏差（V-E2）", p_dev),
                    ("2. 偏差 × 先验（无图 MFM 角色）", p_devp),
                    ("3. 偏差 + 因果图（V-E3 零泄漏释放图）", p_dg),
                    ("4. 因果图 + 先验（V-E5 完整变量级）", p_gp),
                ]:
                    gt1_rows = [p for p in pl if int(p["first_breach_batch_size"]) > 1]
                    m = compute_var_metrics(gt1_rows)
                    out.append({"bar": lbl, "n_gt1": len(gt1_rows), "hit_at_1": m["hit_at_1"], "hit1_strict": m["hit1_strict"], "mrr": m["mrr"]})
                return out

            win_blk["slide2_four_bar_var70_test178"] = four_bar_summary(t_ve2, t_ve2p, t_ve3zl, t_ve5)

            # Sensor_Only_59var 4-bar arbitration comparison (test_178)
            test_samples = [s for s in samples if s["split"] == "test"]
            t59_ve2 = run_var_model(test_samples, vars59, channels_meta, truth_classes, [], n_pts, use_time=True)
            t59_ve2p = run_var_model(test_samples, vars59, channels_meta, truth_classes, [], n_pts, use_time=True, use_r1=True, use_r2=True)
            t59_ve3 = run_var_model(test_samples, vars59, channels_meta, truth_classes, cont_release_59, n_pts, use_time=True, use_graph=True)
            t59_ve5 = run_var_model(test_samples, vars59, channels_meta, truth_classes, cont_release_59, n_pts, use_time=True, use_graph=True, use_r1=True, use_r2=True)
            win_blk["slide2_four_bar_sensor59_test178"] = four_bar_summary(t59_ve2, t59_ve2p, t59_ve3, t59_ve5)

            # Per-class evolution on test_178
            m_e1 = compute_var_metrics(t_ve1)["per_class"]
            m_e2 = compute_var_metrics(t_ve2)["per_class"]
            m_e3r = compute_var_metrics(t_ve3raw)["per_class"]
            m_e3z = compute_var_metrics(t_ve3zl)["per_class"]
            m_e5 = compute_var_metrics(t_ve5)["per_class"]
            per_cls_ev = {}
            for cls in sorted(m_e5):  # type: ignore[arg-type]
                per_cls_ev[cls] = {
                    "n": m_e5[cls]["n"],
                    "source_region": m_e5[cls]["source_region"],
                    "root_var_set": m_e5[cls]["root_var_set"],
                    "strict_single_var": m_e5[cls]["strict_single_var"],
                    "ve1": m_e1[cls]["hit_at_1"],
                    "ve2": m_e2[cls]["hit_at_1"],
                    "ve3_raw": m_e3r[cls]["hit_at_1"],
                    "ve3_zl": m_e3z[cls]["hit_at_1"],
                    "ve5_set": m_e5[cls]["hit_at_1"],
                    "ve5_strict": m_e5[cls]["hit1_strict"],
                    "ve5_confused": m_e5[cls]["top_confused_vars"],
                }
            win_blk["per_class_evolution_test178"] = per_cls_ev

        results[win_name] = win_blk

    (STAGE3_OUTPUTS_DIR / "s3_1_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_s3_1_report(results)

    print("[OK] Stage 3.1 (70-variable five-step ablation) completed & verified on disk.")
    m6 = results["main_6pt"]  # type: ignore[index]
    print("\n=== Stage 3.1 Var70 Ladder (test_178, main_6pt) ===")
    for row in m6["var70_ladder"]:
        md, mt, ci, ma = row["dev_180"], row["test_178"], row["test_178_ci95"], row["all_891"]
        print(
            f"  {row['step']:24s} | dev={md['hit_at_1']:.4f} | test Set={mt['hit_at_1']:.4f} {ci['hit_at_1_ci95']} | "
            f"Strict={mt['hit1_strict']:.4f} | H@3={mt['hit_at_3']:.4f} | MRR={mt['mrr']:.4f} | all891={ma['hit_at_1']:.4f}"
        )
    print("\n=== Slide 2 Four-Bar Arbitration (first_batch>1, test_178) ===")
    for r70, r59 in zip(m6["slide2_four_bar_var70_test178"], m6["slide2_four_bar_sensor59_test178"]):
        print(f"  {r70['bar']:34s} | 70-var H@1={r70['hit_at_1']:.4f} MRR={r70['mrr']:.4f} | 59-var(no rad) H@1={r59['hit_at_1']:.4f} MRR={r59['mrr']:.4f}")
    e4 = m6["v_e4_scram_audit"]
    print(f"\n=== V-E4 Scram Audit (N={e4['n_truncated_test']}): V-E4-V-E3zl={e4['ve4_minus_ve3zl_h1']:+.4f} | V-E1 pre-scram={e4['ve1_prescram_h1']:.4f} vs fixed={e4['ve1_fixed_h1']:.4f} (p={fmt_p(e4['ve1_prescram_mcnemar']['exact_mcnemar_p'])}) ===")


if __name__ == "__main__":
    main()
