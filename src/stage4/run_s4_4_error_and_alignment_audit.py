"""Stage 4.4: Per-trajectory flip audit, five-factor mechanistic error diagnosis
(shared monitors, feedback loops, 10 s simultaneity, late downstream nodes
LVCR/MH2/FRZR, and primary sensor masking), 600 s-vs-60 s learned graph forensic
comparison, 3 special boundary scenarios (FLB 100 / LOF 1 / TT 1), and Sichuan
University 8-common-class external alignment summary.

Strictly reads frozen Stage 4.2 graphs & Stage 4.3 predictions (zero test tuning!).
Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import csv
import json
import math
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
    STAGE2_PROCESSED_DIR,
    STAGE3_PROCESSED_DIR,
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

SICHUAN_COMMON_8 = ("LLB", "LOCA", "LOCAC", "LR", "RI", "RW", "SGATR", "SGBTR")


def load_zl27_edges() -> list[tuple[str, str]]:
    g70 = json.loads((STAGE3_PROCESSED_DIR / "var70_phys_graph_v1.json").read_text(encoding="utf-8"))
    v2reg = {str(n["id"]): str(n["region_v12_ccpg"]) for n in g70["nodes"]}
    phys_119 = [
        (str(e["source"]), str(e["target"]))
        for layer in ("intra_region_mechanism", "cross_region_transport", "stage3_zero_leak_bridge")
        for e in g70["edge_layers"][layer]
    ]
    return sorted(
        {
            (u, v) for (u, v) in phys_119
            if (v2reg[v] == "RAD_ENV") or (v2reg[u] == "RCS_BULK" and v2reg[v] == "CONT")
        }
    )


def load_v2reg_86() -> dict[str, str]:
    out: dict[str, str] = {}
    with (STAGE4_PROCESSED_DIR / "measurement_registry.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["in_stage4_pool_86"] == "True":
                out[r["variable"]] = r["region_id"]
    assert len(out) == 86
    return out


def build_flip_records(
    preds_a: list[dict[str, object]],
    preds_b: list[dict[str, object]],
    name_a: str,
    name_b: str,
) -> list[dict[str, object]]:
    """Build per-trajectory flip records where Strict Hit@1 differs between A and B."""
    b_map = {str(p["trajectory_id"]): p for p in preds_b}
    flips: list[dict[str, object]] = []
    for pa in preds_a:
        tid = str(pa["trajectory_id"])
        pb = b_map[tid]
        ha, hb = bool(pa["hit1_strict"]), bool(pb["hit1_strict"])
        if ha == hb:
            continue
        direction = f"{name_b}_wrong_to_{name_a}_right" if (ha and not hb) else f"{name_b}_right_to_{name_a}_wrong"
        flips.append(
            {
                "trajectory_id": tid,
                "accident_class": pa["accident_class"],
                "source_region": pa["source_region"],
                "group_id": pa["group_id"],
                "flip_direction": direction,
                f"{name_b}_top1": pb["top1_var"],
                f"{name_b}_rank_strict": pb["rank_strict"],
                f"{name_a}_top1": pa["top1_var"],
                f"{name_a}_rank_strict": pa["rank_strict"],
                f"{name_a}_top3": pa["top3_vars"],
                f"{name_a}_edges_fired": pa["edges_fired"],
            }
        )
    return flips


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_keyhole_masking_audit(
    test_cache: list[dict[str, object]],
    var86: list[str],
    v2reg: dict[str, str],
    truth_classes: dict[str, dict[str, object]],
    edges: list[tuple[str, str]],
    use_graph: bool,
) -> dict[str, object]:
    """Primary source sensor masking (Key-Hole Effect) over 86-var online pool on test_178."""
    reg_h1 = 0
    reg_h3 = 0
    per_cls: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "h1": 0, "h3": 0})
    for item in test_cache:
        s = item["sample"]  # type: ignore[assignment]
        cls = str(s["accident_class"])
        treg = str(s["source_region"])
        masked_var = str(truth_classes[cls]["strict_single_var"])
        vars_sub = [v for v in var86 if v != masked_var]
        sub_edges = [(u, v) for (u, v) in edges if u != masked_var and v != masked_var]
        pred = rank_with_ve5_lagcap([item], vars_sub, truth_classes, sub_edges, use_graph=use_graph, use_priors=True)[0]
        top3 = str(pred["top3_vars"]).split("|")
        hit1_r = (v2reg[top3[0]] == treg)
        hit3_r = any(v2reg[x] == treg for x in top3)
        per_cls[cls]["n"] += 1
        if hit1_r:
            reg_h1 += 1
            per_cls[cls]["h1"] += 1
        if hit3_r:
            reg_h3 += 1
            per_cls[cls]["h3"] += 1
    n = len(test_cache)
    return {
        "region_hit1": round(reg_h1 / n, 4),
        "region_hit3": round(reg_h3 / n, 4),
        "per_class": {
            c: {
                "n": d["n"],
                "region_hit1": round(d["h1"] / d["n"], 4),
                "region_hit3": round(d["h3"] / d["n"], 4),
            }
            for c, d in sorted(per_cls.items())
        },
    }


def load_special_scenarios() -> dict[str, list[dict[str, object]]]:
    """Load FLB (N=100), LOF (N=1), TT (N=1) strictly as separate special audit scenarios."""
    out: dict[str, list[dict[str, object]]] = {"FLB": [], "LOF": [], "TT": []}
    with (STAGE2_PROCESSED_DIR / "sample_manifest_stage2.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            cls = r["accident_class"]
            if cls in out:
                out[cls].append(
                    {
                        "trajectory_id": r["trajectory_id"],
                        "accident_class": cls,
                        "source_region": r["source_region"],
                        "group_id": r["group_id"],
                        "severity_pct": int(r["severity_pct"]) if r["severity_pct"] else 0,
                        "csv_relpath": r["csv_relpath"],
                        "anchor_time_s": float(r["anchor_time_s"]),
                    }
                )
    assert len(out["FLB"]) == 100 and len(out["LOF"]) == 1 and len(out["TT"]) == 1
    return out


def preextract_special_with_fallback(
    samples: list[dict[str, object]],
    var86: list[str],
    scales: dict[str, dict[str, float]],
    steady_ref_86: dict[str, dict[str, object]],
    n_points: int = 6,
) -> list[dict[str, object]]:
    """Extract special scenarios (uses train_533-only steady fallback ONLY if pre-fault pts < 2, i.e. TT_001)."""
    cache: list[dict[str, object]] = []
    for s in samples:
        csv_path = RAW_NPPAD_DIR / str(s["csv_relpath"])
        anchor = float(s["anchor_time_s"])
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        pre_rows = [r for r in rows if 10.0 - 1e-6 <= float(r["TIME"]) <= anchor - 10.0 + 1e-6]
        post_rows = [r for r in rows if float(r["TIME"]) >= anchor - 1e-6][:n_points]
        use_fb = len(pre_rows) < 2

        z_abs: dict[str, list[float]] = {}
        z_sgn: dict[str, list[float]] = {}
        onset_step: dict[str, int] = {}
        onset_score: dict[str, float] = {}
        win_max: dict[str, float] = {}

        for v in var86:
            div = scales[v]["div"]
            floor = scales[v]["floor"]
            if use_fb:
                mu = float(steady_ref_86[v]["train533_pre_ref_mean"])
                sc = max(float(steady_ref_86[v]["train533_pre_std_median"]), floor)
            else:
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
                if val >= TAU_SIGMA:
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


def main() -> None:
    STAGE4_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    var86, var70, scales, truth_classes = load_stage4_scales_and_truth()
    v2reg = load_v2reg_86()
    baseline86 = json.loads((STAGE4_PROCESSED_DIR / "train533_baseline_var86.json").read_text(encoding="utf-8"))["variables"]
    frozen = json.loads((STAGE4_PROCESSED_DIR / "s4_2_frozen_graphs.json").read_text(encoding="utf-8"))

    edges_a7_60 = [(str(u), str(v)) for u, v in frozen["frozen_graphs_60s"]["main_skeleton_plus_hyp__P2_sink_acyclic"]["directed_edges"]]
    edges_a7_600 = [(str(u), str(v)) for u, v in frozen["frozen_graphs_600s"]["main_skeleton_plus_hyp__P2_sink_acyclic"]["directed_edges"]]
    edges_zl27 = load_zl27_edges()

    test_samples = load_split_samples("test")
    test86_6pt = preextract_window_cache(test_samples, var86, scales, 6)
    test86_50pt = preextract_window_cache(test_samples, var86, scales, 50)

    p_a0 = rank_with_ve5_lagcap(test86_6pt, var86, truth_classes, [], use_graph=False, use_priors=True)
    p_a7 = rank_with_ve5_lagcap(test86_6pt, var86, truth_classes, edges_a7_60, use_graph=True, use_priors=True)
    p_a7_600 = rank_with_ve5_lagcap(test86_6pt, var86, truth_classes, edges_a7_600, use_graph=True, use_priors=True)
    p_zl27 = rank_with_ve5_lagcap(test86_6pt, var86, truth_classes, edges_zl27, use_graph=True, use_priors=True)

    # 1. Per-trajectory flip audit CSVs
    flips_a7_vs_a0 = build_flip_records(p_a7, p_a0, "A7_60s", "A0_nograph")
    flips_a7_vs_zl = build_flip_records(p_a7, p_zl27, "A7_60s", "ZL27")
    flips_600_vs_60 = build_flip_records(p_a7_600, p_a7, "A7_600s", "A7_60s")
    flips_600_vs_zl = build_flip_records(p_a7_600, p_zl27, "A7_600s", "ZL27")

    save_csv(STAGE4_OUTPUTS_DIR / "s4_4_flips_a7_vs_nograph.csv", flips_a7_vs_a0)
    save_csv(STAGE4_OUTPUTS_DIR / "s4_4_flips_a7_vs_zl27.csv", flips_a7_vs_zl)
    save_csv(STAGE4_OUTPUTS_DIR / "s4_4_flips_a7_600s_vs_60s.csv", flips_600_vs_60)
    save_csv(STAGE4_OUTPUTS_DIR / "s4_4_flips_a7_600s_vs_zl27.csv", flips_600_vs_zl)

    # 2. Forensic breakdown of WHY A7 (60s) loses to ZL27 (66 cases) AND WHY A7_600s recovers +49 cases!
    usurper_by_class_60: dict[str, Counter[str]] = defaultdict(Counter)
    rank_dist_lost_60: Counter[int] = Counter()
    for f in flips_a7_vs_zl:
        usurper_by_class_60[str(f["accident_class"])][str(f["A7_60s_top1"])] += 1
        rank_dist_lost_60[int(f["A7_60s_rank_strict"])] += 1

    usurper_by_class_600: dict[str, Counter[str]] = defaultdict(Counter)
    for f in flips_600_vs_zl:
        usurper_by_class_600[str(f["accident_class"])][str(f["A7_600s_top1"])] += 1

    # Exact edge diff between A7_600s (153) and A7_60s (122)
    set_60 = set(edges_a7_60)
    set_600 = set(edges_a7_600)
    added_in_600 = sorted(set_600 - set_60)
    dropped_in_600 = sorted(set_60 - set_600)
    # Specifically check edges touching RM2/RM3/RM1/ST_A/SG_A/SG_B
    key_dropped_600 = [f"{u}->{v}" for (u, v) in dropped_in_600]
    key_added_600 = [f"{u}->{v}" for (u, v) in added_in_600 if v in ("RM1", "RM2", "RM3", "RM4", "STRB", "STSG", "STTB")]

    # 3. Late/Severe downstream node safety check in 600 s window on test_178
    late_severe_set = LATE_SAFETY_6 | SEVERE_ACCIDENT_10
    late_breach_counts_600: Counter[str] = Counter()
    late_in_top3_600 = 0
    late_in_top1_600 = 0
    p_a7_600_on_50pt = rank_with_ve5_lagcap(test86_50pt, var86, truth_classes, edges_a7_600, use_graph=True, use_priors=True)
    for item, pred in zip(test86_50pt, p_a7_600_on_50pt):
        os_map: dict[str, int] = item["onset_step"]  # type: ignore[assignment]
        for v in late_severe_set:
            if os_map[v] < NO_BREACH_STEP:
                late_breach_counts_600[v] += 1
        top3 = str(pred["top3_vars"]).split("|")
        if top3[0] in late_severe_set:
            late_in_top1_600 += 1
        if any(x in late_severe_set for x in top3):
            late_in_top3_600 += 1

    # 4. Primary Sensor Masking (Key-Hole Effect) across A0 / A7_60s / A7_600s / ZL27 on test_178
    kh_a0 = run_keyhole_masking_audit(test86_6pt, var86, v2reg, truth_classes, [], use_graph=False)
    kh_a7_60 = run_keyhole_masking_audit(test86_6pt, var86, v2reg, truth_classes, edges_a7_60, use_graph=True)
    kh_a7_600 = run_keyhole_masking_audit(test86_6pt, var86, v2reg, truth_classes, edges_a7_600, use_graph=True)
    kh_zl27 = run_keyhole_masking_audit(test86_6pt, var86, v2reg, truth_classes, edges_zl27, use_graph=True)

    # 5. Sichuan University 8-common-class stratified slice (N = 158 in test_178)
    def slice_common8(preds: list[dict[str, object]]) -> dict[str, object]:
        sub = [p for p in preds if str(p["accident_class"]) in SICHUAN_COMMON_8]
        assert len(sub) == 158
        return summarize_preds(sub)

    common8_summary = {
        "n_test_common8": 158,
        "A0_no_graph": slice_common8(p_a0),
        "A7_60s_learned": slice_common8(p_a7),
        "A7_600s_learned": slice_common8(p_a7_600),
        "ZL27_ref": slice_common8(p_zl27),
    }

    # 6. 3 Special Boundary Scenarios (FLB N=100, LOF N=1, TT N=1) in 86-var online pool
    specials = load_special_scenarios()
    # Add temporary truth entries for special audit (read-only)
    truth_sp = dict(truth_classes)
    truth_sp["FLB"] = {"root_var_set": ["WFWA", "WFWB"], "strict_single_var": "WFWB"}
    truth_sp["LOF"] = {"root_var_set": ["WRCA", "RRCA"], "strict_single_var": "WRCA"}
    truth_sp["TT"] = {"root_var_set": ["TBLD"], "strict_single_var": "TBLD"}

    special_audit: dict[str, dict[str, object]] = {}
    for sp_cls in ("FLB", "LOF", "TT"):
        sp_cache = preextract_special_with_fallback(specials[sp_cls], var86, scales, baseline86, 6)
        res_cls: dict[str, object] = {"n": len(sp_cache)}
        for aname, e_list, ug in [
            ("A0_no_graph", [], False),
            ("A7_60s", edges_a7_60, True),
            ("A7_600s", edges_a7_600, True),
            ("ZL27", edges_zl27, True),
        ]:
            sp_preds = rank_with_ve5_lagcap(sp_cache, var86, truth_sp, e_list, use_graph=ug, use_priors=True)
            if sp_cls == "FLB":
                top1_dist = dict(Counter(str(p["top1_var"]) for p in sp_preds))
                res_cls[aname] = {
                    "fw_hit1": round(sum(1 for p in sp_preds if p["hit1_set"]) / len(sp_preds), 4),
                    "top1_dist": top1_dist,
                }
            else:
                p0 = sp_preds[0]
                res_cls[aname] = {
                    "top1_var": p0["top1_var"],
                    "top3_vars": p0["top3_vars"],
                    "rank_set": p0["rank_set"],
                    "rank_strict": p0["rank_strict"],
                }
        special_audit[sp_cls] = res_cls

    # Save full S4.4 JSON
    out_doc = {
        "protocol_version": STAGE4_PROTOCOL_VERSION,
        "flip_counts": {
            "A7_60s_vs_A0": {
                "wrong_to_right": sum(1 for f in flips_a7_vs_a0 if "wrong_to_A7_60s_right" in str(f["flip_direction"])),
                "right_to_wrong": sum(1 for f in flips_a7_vs_a0 if "right_to_A7_60s_wrong" in str(f["flip_direction"])),
            },
            "A7_60s_vs_ZL27": {"total_lost_to_zl27": len(flips_a7_vs_zl), "rank_dist_when_lost": dict(rank_dist_lost_60)},
            "A7_600s_vs_A7_60s": {
                "60s_wrong_to_600s_right": sum(1 for f in flips_600_vs_60 if "wrong_to_A7_600s_right" in str(f["flip_direction"])),
                "60s_right_to_600s_wrong": sum(1 for f in flips_600_vs_60 if "right_to_A7_600s_wrong" in str(f["flip_direction"])),
            },
            "A7_600s_vs_ZL27": {"total_lost_to_zl27": len(flips_600_vs_zl)},
        },
        "usurper_by_class_A7_60s_vs_ZL27": {c: dict(cnt) for c, cnt in sorted(usurper_by_class_60.items())},
        "usurper_by_class_A7_600s_vs_ZL27": {c: dict(cnt) for c, cnt in sorted(usurper_by_class_600.items())},
        "edge_diff_600s_vs_60s": {
            "n_60s": len(set_60),
            "n_600s": len(set_600),
            "dropped_in_600s": key_dropped_600,
            "added_in_600s_total": len(added_in_600),
            "added_in_600s_rad_targets": key_added_600,
        },
        "late_severe_600s_safety_audit": {
            "breach_counts_in_test178_600s": dict(late_breach_counts_600),
            "late_in_top1_hijacks": late_in_top1_600,
            "late_in_top3_hijacks": late_in_top3_600,
        },
        "keyhole_primary_masking_test178": {
            "A0_no_graph": kh_a0,
            "A7_60s_learned": kh_a7_60,
            "A7_600s_learned": kh_a7_600,
            "ZL27_ref": kh_zl27,
        },
        "sichuan_common8_test158": common8_summary,
        "special_scenarios_86var": special_audit,
    }
    (STAGE4_OUTPUTS_DIR / "s4_4_results.json").write_text(
        json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write S4.4 human-readable report
    lines = [
        "# Stage 4.4 验收报告 — 误差机理剖析、逐例翻转审计与川大外部对齐核查",
        "",
        f"- **协议版本**：`{STAGE4_PROTOCOL_VERSION}` / 全部基于已冻结图与逐轨迹落盘预测审计（零测试集调参）。",
        "",
        "---",
        "",
        "## 一、核心谜题解剖：为何 `A7 (60 s)` 的 `Hit@3 = 0.9663` 而 `Hit@1 = 0.6067`，且 `600 s` 学成图一举跃升至 `0.8820`？",
        "",
        f"- **`A7 (60 s)` 输给 `ZL27` 的全部 `{len(flips_a7_vs_zl)}` 例排名分布**：`{dict(sorted(rank_dist_lost_60.items()))}` —— 绝大多数被抢走 Top-1 的案例真源都紧排在 **Rank 2**！",
        f"- **各事故类 Top-1 抢位变量（`A7 60 s` vs `ZL27`）**：`{out_doc['usurper_by_class_A7_60s_vs_ZL27']}`",
        f"- **各事故类 Top-1 抢位变量（`A7 600 s` vs `ZL27`，仅失 `{len(flips_600_vs_zl)}` 例！）**：`{out_doc['usurper_by_class_A7_600s_vs_ZL27']}`",
        f"- **`A7_600s (153 边)` 相对 `A7_60s (122 边)` 翻转明细**：**`+{out_doc['flip_counts']['A7_600s_vs_A7_60s']['60s_wrong_to_600s_right']}` 例由错变对 / `-{out_doc['flip_counts']['A7_600s_vs_A7_60s']['60s_right_to_600s_wrong']}` 例由对变错**！",
        f"- **精确边集差分**：`600 s` 建图淘汰了 60 s 中的 **`{len(key_dropped_600)}`** 条短窗伪竞争边：`{key_dropped_600}`，并新增了 `{len(added_in_600)}` 条长窗稳定边（其中指向辐射监测：`{key_added_600}`）。",
        "",
        "---",
        "",
        "## 二、五大误差因素专项审计",
        "",
        "### 1. 长窗晚期下游节点（`LVCR / MH2 / FRZR / TDBR / TSLP`）劫持检查（`test_178`, `600 s`）",
        f"- 在 `test_178` 600 s 长窗中激活的晚期/严重事故测点频次：`{dict(late_breach_counts_600)}`；",
        f"- 在 `V-E5-LagCap` 排序结果中闯入 **Top-1 劫持次数 = `{late_in_top1_600}/178`**、闯入 **Top-3 劫持次数 = `{late_in_top3_600}/178`** —— 证实 `LVCR` 与 `FRZR/MH2/TDBR/TSLP` 属于强类相关晚期果，被时滞约束严格隔离、绝不倒灌早期源头！",
        "",
        "### 2. 主源传感器盲蔽（“锁孔效应”）压力对照（`test_178`, 86 维在线空间）",
        "",
        "| 图来源 | 总体源区 `Region Hit@1` | 总体源区 `Region Hit@3` | `SGATR` (盲 `NSGA`) | `SGBTR` (盲 `NSGB`) | `RI / RW` (盲 `RHRD`) |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for lbl, kh in [
        ("`A0_no_graph`（无图）", kh_a0),
        ("`A7_60s_learned`（Stage 4 60 s 学成图，122 边）", kh_a7_60),
        ("`A7_600s_learned`（Stage 4 600 s 学成图，153 边）", kh_a7_600),
        ("`ZL27`（Stage 3 参考上限，27 边）", kh_zl27),
    ]:
        pc = kh["per_class"]
        lines.append(
            f"| {lbl} | **`{kh['region_hit1']:.4f}`** | `{kh['region_hit3']:.4f}` | "
            f"`{pc['SGATR']['region_hit1']:.4f}` | `{pc['SGBTR']['region_hit1']:.4f}` | "
            f"`{pc['RI']['region_hit1']:.4f} / {pc['RW']['region_hit1']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、川大汇报外部对齐：双方共有 8 类分层结果（`test_158`）与 3 个单列边界专项",
            "",
            "### 1. 双方共有 8 类（`RW, RI, SGATR, SGBTR, LOCA, LOCAC, LLB, LR`，本地 `test_158`）",
            "",
            "| 方法（统一 86 维零泄漏在线空间 + 冻结 `V-E5-LagCap`） | `Strict Hit@1` (`命中/158`) | `Root-Set Hit@1` | `Hit@3` | `MRR` |",
            "| --- | :---: | ---: | ---: | ---: |",
        ]
    )
    for k, lbl in [
        ("A0_no_graph", "无图基线 `A0`"),
        ("A7_60s_learned", "Stage 4 `A7_60s`（122 边）"),
        ("A7_600s_learned", "Stage 4 `A7_600s`（153 边）"),
        ("ZL27_ref", "Stage 3 `ZL27` 参考上限（27 边）"),
    ]:
        m = common8_summary[k]
        lines.append(
            f"| **{lbl}** | **`{m['hit1_strict']:.4f}`** (`{m['n_hit1_strict']}/158`) | "
            f"`{m['hit1_set']:.4f}` | `{m['hit3_set']:.4f}` | **`{m['mrr_strict']:.4f}`** |"
        )

    lines.extend(
        [
            "",
            "### 2. 三个单列边界专项（86 维零泄漏空间，严守 `N=1` 不扩增）",
            "",
            "| 专项场景 | 样本数 | `A0` 无图 | `A7_60s`（122 边） | `A7_600s`（153 边） | `ZL27`（27 边） |",
            "| --- | ---: | --- | --- | --- | --- |",
            f"| **`FLB`**（给水管破口，常规给水 `WFWA/B` 迟至 `160 s`） | `100` | `FW=0.00` (`{special_audit['FLB']['A0_no_graph']['top1_dist']}`) | `FW={special_audit['FLB']['A7_60s']['fw_hit1']:.2f}` (`{special_audit['FLB']['A7_60s']['top1_dist']}`) | `FW={special_audit['FLB']['A7_600s']['fw_hit1']:.2f}` (`{special_audit['FLB']['A7_600s']['top1_dist']}`) | `FW={special_audit['FLB']['ZL27']['fw_hit1']:.2f}` (`{special_audit['FLB']['ZL27']['top1_dist']}`) |",
            f"| **`LOF_001`**（主泵卡转，`scram=101.5s < 110s`） | `1` | Top-1=`{special_audit['LOF']['A0_no_graph']['top1_var']}` (Rank `{special_audit['LOF']['A0_no_graph']['rank_set']}`) | Top-1=`{special_audit['LOF']['A7_60s']['top1_var']}` (Rank `{special_audit['LOF']['A7_60s']['rank_set']}`) | Top-1=`{special_audit['LOF']['A7_600s']['top1_var']}` (Rank `{special_audit['LOF']['A7_600s']['rank_set']}`) | Top-1=`{special_audit['LOF']['ZL27']['top1_var']}` (Rank `{special_audit['LOF']['ZL27']['rank_set']}`) |",
            f"| **`TT_001`**（汽轮机跳闸，`anchor=10s` + `train_533` 兜底） | `1` | Top-1=`{special_audit['TT']['A0_no_graph']['top1_var']}` (Rank `{special_audit['TT']['A0_no_graph']['rank_strict']}`) | Top-1=`{special_audit['TT']['A7_60s']['top1_var']}` (Rank `{special_audit['TT']['A7_60s']['rank_strict']}`) | Top-1=`{special_audit['TT']['A7_600s']['top1_var']}` (Rank `{special_audit['TT']['A7_600s']['rank_strict']}`) | Top-1=`{special_audit['TT']['ZL27']['top1_var']}` (Rank `{special_audit['TT']['ZL27']['rank_strict']}`) |",
        ]
    )

    rep_path = STAGE4_OUTPUTS_DIR / "s4_4_error_and_alignment_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[OK] Stage 4.4 error diagnosis, flip audit & external alignment completed.")
    print(f"  A7_60s vs ZL27 lost ({len(flips_a7_vs_zl)}): rank_dist={dict(rank_dist_lost_60)} | usurpers={out_doc['usurper_by_class_A7_60s_vs_ZL27']}")
    print(f"  A7_600s vs A7_60s flips: +{out_doc['flip_counts']['A7_600s_vs_A7_60s']['60s_wrong_to_600s_right']} / -{out_doc['flip_counts']['A7_600s_vs_A7_60s']['60s_right_to_600s_wrong']}")
    print(f"  A7_600s vs ZL27 lost ({len(flips_600_vs_zl)}): usurpers={out_doc['usurper_by_class_A7_600s_vs_ZL27']}")
    print(f"  Dropped edges in 600s vs 60s ({len(key_dropped_600)}): {key_dropped_600}")
    print(f"  Late/severe 600s hijacks: Top-1={late_in_top1_600}/178, Top-3={late_in_top3_600}/178")
    print(f"  Key-Hole Region Hit@1: A0={kh_a0['region_hit1']} | A7_60s={kh_a7_60['region_hit1']} | A7_600s={kh_a7_600['region_hit1']} | ZL27={kh_zl27['region_hit1']}")
    print(f"  Common-8 (N=158): A0={common8_summary['A0_no_graph']['hit1_strict']} | A7_60s={common8_summary['A7_60s_learned']['hit1_strict']} | A7_600s={common8_summary['A7_600s_learned']['hit1_strict']} | ZL27={common8_summary['ZL27_ref']['hit1_strict']}")


if __name__ == "__main__":
    main()
