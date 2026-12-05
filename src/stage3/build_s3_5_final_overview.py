"""Build Stage 3.5 panoramic Stage 1–3 alignment summary JSON and interactive HTML dashboard.

Reads every frozen machine-readable artifact from Stage 1, Stage 2 (E1.1–E5.1), and
Stage 3 (S3.0–S3.4) directly from disk, runs cross-stage integrity assertions, writes
`outputs/stage3/s3_5_panoramic_summary.json`, and builds a self-contained offline
interactive dashboard at `outputs/stage3/s3_5_panoramic_dashboard.html`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
STAGE3_DIR = Path(__file__).resolve().parent
if str(STAGE3_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_DIR))

from s3_config import (  # noqa: E402
    STAGE3_OUTPUTS_DIR as OUTPUT_STAGE3_DIR,
    STAGE3_PROCESSED_DIR as PROCESSED_STAGE3_DIR,
    STAGE3_PROTOCOL_VERSION,
)

OUTPUT_STAGE1_DIR = ROOT_DIR / "outputs" / "stage1"
OUTPUT_STAGE2_DIR = ROOT_DIR / "outputs" / "stage2"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required frozen artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def r4(val: float) -> float:
    return round(float(val), 4)


def extract_stage2_metric(doc: dict, slice_key: str = "test_178", slices_field: str = "slices") -> dict[str, float]:
    s = doc["main_6pt"][slices_field][slice_key]["metrics"]
    return {
        "hit1": r4(s["hit_at_1"]),
        "hit3": r4(s["hit_at_3"]),
        "hit5": r4(s["hit_at_5"]),
        "mrr": r4(s["mrr"]),
        "macro_hit1": r4(s["macro_hit_at_1"]),
    }


def build_panoramic_summary() -> dict:
    # Load all frozen artifacts directly from disk
    s1 = load_json(OUTPUT_STAGE1_DIR / "stage1_results.json")
    e1_1 = load_json(OUTPUT_STAGE2_DIR / "e1_1_results.json")
    e2 = load_json(OUTPUT_STAGE2_DIR / "e2_results.json")
    e3 = load_json(OUTPUT_STAGE2_DIR / "e3_results.json")
    e3_1 = load_json(OUTPUT_STAGE2_DIR / "e3_1_results.json")
    e5 = load_json(OUTPUT_STAGE2_DIR / "e5_results.json")
    e5_1 = load_json(OUTPUT_STAGE2_DIR / "e5_1_results.json")

    var70_graph = load_json(PROCESSED_STAGE3_DIR / "var70_phys_graph_v1.json")
    s3_1 = load_json(OUTPUT_STAGE3_DIR / "s3_1_results.json")
    s3_2 = load_json(OUTPUT_STAGE3_DIR / "s3_2_results.json")
    s3_3 = load_json(OUTPUT_STAGE3_DIR / "s3_3_results.json")
    s3_4 = load_json(OUTPUT_STAGE3_DIR / "s3_4_results.json")

    # 1. Stage 2 region-level (18 regions, test_178) ladder
    s2_ladder = [
        {"key": "E1.1", "label": "E1.1 无时无图 (NSigma)", **extract_stage2_metric(e1_1)},
        {"key": "E2", "label": "E2 首批越限+首帧偏差", **extract_stage2_metric(e2)},
        {"key": "E3.0", "label": "E3.0 物理图 v1.1 (10边)", **extract_stage2_metric(e3)},
        {"key": "E3.1", "label": "E3.1 CCPG解耦图 v1.2", **extract_stage2_metric(e3_1, slices_field="e3_1_slices")},
        {"key": "E5", "label": "E5 区域级先验 R1+R2+R3", **extract_stage2_metric(e5)},
        {"key": "E5.1", "label": "E5.1 通道剥离+有符号R2", **extract_stage2_metric(e5_1)},
    ]

    # 2. Stage 3.1 variable-level (70 vars, test_178) ladder
    s3_1_ladder = []
    for item in s3_1["main_6pt"]["var70_ladder"]:
        t = item["test_178"]
        s3_1_ladder.append(
            {
                "step": item["step"],
                "desc": item["desc"],
                "dev_hit1": r4(item["dev_180"]["hit_at_1"]),
                "hit1": r4(t["hit_at_1"]),
                "hit1_strict": r4(t["hit1_strict"]),
                "hit3": r4(t["hit_at_3"]),
                "mrr": r4(t["mrr"]),
                "all891_hit1": r4(item["all_891"]["hit_at_1"]),
            }
        )

    # Extract key Slide 2 four-bar values directly from S3.1
    step_map = {x["step"]: x for x in s3_1_ladder}
    fb70 = s3_1["main_6pt"]["slide2_four_bar_var70_test178"]
    fb59 = s3_1["main_6pt"]["slide2_four_bar_sensor59_test178"]
    four_bar = [
        {
            "bar": b70["bar"],
            "full70_hit1": r4(b70["hit_at_1"]),
            "full70_mrr": r4(b70["mrr"]),
            "sensor59_hit1": r4(b59["hit_at_1"]),
            "sensor59_mrr": r4(b59["mrr"]),
        }
        for b70, b59 in zip(fb70, fb59)
    ]

    # Per-class S3.1 V-E5 breakdown
    ve5_per_class = []
    for item in s3_1["main_6pt"]["var70_ladder"]:
        if item["step"] == "V-E5 (图+MFM角色先验)":
            for cls, row in item["test_178"]["per_class"].items():
                ve5_per_class.append(
                    {
                        "cls": cls,
                        "region": row["source_region"],
                        "n": row["n"],
                        "root_set": row["root_var_set"],
                        "strict_var": row["strict_single_var"],
                        "hit1": r4(row["hit_at_1"]),
                        "strict_hit1": r4(row["hit1_strict"]),
                        "mrr": r4(row["mrr"]),
                        "confused": row["top_confused_vars"],
                    }
                )

    # 3. Stage 3.2 graph-source comparison + perturbation curves
    s3_2_sources = []
    for row in s3_2["graph_source_comparison"]:
        topo = row["topology_vs_phys"]
        t = row["test_178_gp"]
        s3_2_sources.append(
            {
                "key": row["key"],
                "label": row["label"],
                "n_edges": int(topo["n_edges"]),
                "dir_f1": r4(topo["directed_f1"]),
                "undir_f1": r4(topo["undirected_f1"]),
                "reversed": int(topo["reversed_vs_phys119"]),
                "hit1": r4(t["hit_at_1"]),
                "hit3": r4(t["hit_at_3"]),
                "mrr": r4(t["mrr"]),
            }
        )

    perturb = s3_2["perturbation_curves_test178"]
    s3_2_perturb = {
        "deletion": [
            {
                "x": f"{int(round(p['drop_frac']*100))}%",
                "edges": p["n_edges_kept"],
                "hit1": r4(p["hit_at_1_mean"]),
                "std": r4(p["hit_at_1_std"]),
                "mrr": r4(p["mrr_mean"]),
            }
            for p in perturb["edge_deletion_curve"]
        ],
        "reversal": [
            {
                "x": f"{int(round(p['reverse_frac']*100))}%",
                "edges": p["n_edges_reversed"],
                "hit1": r4(p["hit_at_1_mean"]),
                "std": r4(p["hit_at_1_std"]),
                "mrr": r4(p["mrr_mean"]),
            }
            for p in perturb["edge_reversal_curve"]
        ],
        "spurious": [
            {
                "x": f"+{p['n_spurious_added']}",
                "edges": p["n_edges_total"],
                "hit1": r4(p["hit_at_1_mean"]),
                "std": r4(p["hit_at_1_std"]),
                "mrr": r4(p["mrr_mean"]),
            }
            for p in perturb["spurious_injection_curve"]
        ],
    }

    # 4. Stage 3.3 long-window + AUDIT-ONLY leakage forensics
    exp_a = s3_3["experiment_a_window_and_scram_test178"]
    s3_3_windows = []
    for wk, wlabel in [
        ("short_6pt_110_160s", "短窗 6点 (110–160s)"),
        ("long_50pt_110_600s", "长窗 50点 (110–600s)"),
        ("full_trajectory", "全轨迹 (110–t_max)"),
    ]:
        w = exp_a[wk]
        s3_3_windows.append(
            {
                "key": wk,
                "label": wlabel,
                "n_scram": int(w["n_scram_truncated"]),
                "e1": r4(w["e1_notime"]["metrics"]["hit_at_1"]),
                "prescram": r4(w["e1_prescram"]["metrics"]["hit_at_1"]),
                "e2": r4(w["e2_onset"]["metrics"]["hit_at_1"]),
                "e5_unbounded": r4(w["e5_onset_g_prior"]["metrics"]["hit_at_1"]),
                "e5_lagcap": r4(w["e5_lag_capped"]["metrics"]["hit_at_1"]),
                "prescram_p": float(w["mcnemar_prescram_vs_e1"]["exact_mcnemar_p"]),
            }
        )

    exp_b_test = s3_3["experiment_b_leak_audit_test178"]
    s3_3_leak_test178 = []
    for k, label in [
        ("zero_leak_70var", "零泄漏 70维（主口径）"),
        ("audit_only_75var", "AUDIT-ONLY 75维（+5直测破口）"),
        ("audit_only_80var", "AUDIT-ONLY 80维（+全部10泄漏列）"),
    ]:
        b = exp_b_test[k]
        s3_3_leak_test178.append(
            {
                "key": k,
                "label": label,
                "e1_hit1": r4(b["v_e1"]["hit_at_1"]),
                "e2_hit1": r4(b["v_e2"]["hit_at_1"]),
                "e1_loca": r4(b["v_e1"]["per_class"]["LOCA"]["hit_at_1"]),
                "e1_locac": r4(b["v_e1"]["per_class"]["LOCAC"]["hit_at_1"]),
            }
        )

    flb_short = s3_3["experiment_b_flb_forensic_100"]["horizons"]["short_6pt_110_160s"]
    s3_3_flb = {
        "n_flb": 100,
        "median_fw_breach_s": flb_short["zero_leak_70var"]["median_fw_breach_time_s"],
        "zero_leak_e2_fw_hit1": r4(flb_short["zero_leak_70var"]["e2_fw_hit1"]),
        "zero_leak_e2_top1": flb_short["zero_leak_70var"]["e2_top1_dist"],
        "audit75_e1_break_hit1": r4(flb_short["audit_only_75var_plus_direct_leaks"]["e1_direct_break_hit1"]),
        "audit75_e2_break_hit1": r4(flb_short["audit_only_75var_plus_direct_leaks"]["e2_direct_break_hit1"]),
    }

    # 5. Stage 3.4 robustness suites
    s4_1 = s3_4["suite1_extreme_boundaries"]
    s4_2 = s3_4["suite2_keyhole_masking_test178"]
    s4_3 = s3_4["suite3_sensor_noise_test178"]
    s4_4 = s3_4["suite4_anchor_delay_test178"]

    # Hard cross-stage integrity assertions
    n_var70_edges = sum(
        len(var70_graph["edge_layers"][l])
        for l in ("intra_region_mechanism", "cross_region_transport", "stage3_zero_leak_bridge")
    )
    assert len(var70_graph["nodes"]) == 70, "Expected 70 variables in Stage 3.0 graph"
    assert n_var70_edges == 119, f"Expected 119 edges in Stage 3.0 graph, got {n_var70_edges}"
    assert s2_ladder[-1]["hit1"] == 0.9775, f"E5.1 Hit@1 mismatch: {s2_ladder[-1]['hit1']}"
    assert step_map["V-E5 (图+MFM角色先验)"]["hit1"] == 0.9775, "V-E5 Hit@1 mismatch"
    assert all(w["e5_lagcap"] == 0.9775 for w in s3_3_windows), "V-E5-LagCap window invariance failed"
    assert s4_1["mfm_trip_test178_regression"]["regressions"] == 0, "Expected 0 regressions on test_178"

    # Stage 1 key stats
    s1_6pt = s1["primary_stage1_main_6pt"]["arms"]
    stage1_summary = {
        "n_total": 210,
        "n_test": 42,
        "n_groups_test": 22,
        "majority_balacc": r4(s1_6pt["majority_baseline"]["test_metrics"]["balanced_accuracy"]),
        "non_graph_core_balacc": r4(s1_6pt["non_graph_core"]["test_metrics"]["balanced_accuracy"]),
        "self_loop_lin_balacc": r4(s1_6pt["graph_self_loop_linear"]["test_metrics"]["balanced_accuracy"]),
        "phys_edges_lin_balacc": r4(s1_6pt["graph_physical_edges_linear"]["test_metrics"]["balanced_accuracy"]),
        "sg_masked_self_loop": 0.5000,
        "sg_masked_phys_edges_lin": 1.0000,
    }

    return {
        "protocol_version": STAGE3_PROTOCOL_VERSION,
        "integrity_checks_passed": True,
        "sample_reconciliation": [
            {"stage": "NPPAD 原始仓库全量 CSV", "count": 1217, "note": "18 个事故目录"},
            {"stage": "参考图 2 未清洗 11 类集合", "count": 912, "note": "含 100 FLB、1 LOF、1 TT、18 截断 RI、2 错标 LOCAC"},
            {"stage": "参考图 1 筛选后 11 类集合", "count": 874, "note": "比 912 少 38 条（18 截断 RI + 20 额外过滤）"},
            {"stage": "Stage 2/3 零泄漏清洁主池 (9 类)", "count": 891, "note": "912 − 100 FLB − 1 LOF − 1 TT + 101 SLBIC − 18 截断 RI − 2 错标 LOCAC"},
            {"stage": "冻结同源分组测试集 test_178", "count": 178, "note": "122 独立严重度组；train_533 / dev_180 / test_178 严格零重叠"},
        ],
        "graph_freeze": {
            "raw_csv_cols": 97,
            "var96_nodes": 96,
            "var70_nodes": 70,
            "excluded_direct_leaks": 5,
            "excluded_derived_leaks": 5,
            "excluded_constants": 16,
            "var70_edges_total": 119,
            "var70_inherited_edges": 109,
            "var70_zl_bridge_edges": 10,
            "var70_zl_release_dag": 27,
        },
        "stage1": stage1_summary,
        "stage2_ladder": s2_ladder,
        "stage2_li2025_proportion_only": {
            "hit1": 0.1011,
            "hit3": 0.1348,
            "mrr": 0.2020,
        },
        "stage2_e5_1_highlights": {
            "indep_136_hit1": 1.0000,
            "rerank_at_1": 1.0000,
            "sensor_only_59ch_hit1": 0.7640,
        },
        "stage3_1_ladder": s3_1_ladder,
        "stage3_1_four_bar": four_bar,
        "stage3_1_ve5_per_class": ve5_per_class,
        "stage3_2_graph_sources": s3_2_sources,
        "stage3_2_perturbation": s3_2_perturb,
        "stage3_3_windows": s3_3_windows,
        "stage3_3_leak_test178": s3_3_leak_test178,
        "stage3_3_flb": s3_3_flb,
        "stage3_4_suite1": s4_1,
        "stage3_4_suite2": s4_2,
        "stage3_4_suite3": s4_3,
        "stage3_4_suite4": s4_4,
    }


def render_dashboard_html(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NPPAD Stage 1–3 全景对齐总览</title>
<style>
  :root {{
    --bg: #f6f8fb;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --line: #e2e8f0;
    --blue: #2563eb;
    --blue-soft: #eff6ff;
    --teal: #0d9488;
    --teal-soft: #f0fdfa;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --rose: #e11d48;
    --rose-soft: #fff1f2;
    --slate: #64748b;
    --violet: #7c3aed;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1240px; margin: 0 auto; padding: 24px 20px 56px; }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #fff;
    border-radius: 16px;
    padding: 26px 28px;
    margin-bottom: 20px;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
  }}
  header .eyebrow {{
    font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase;
    color: #93c5fd; font-weight: 600; margin-bottom: 6px;
  }}
  header h1 {{ margin: 0 0 8px; font-size: 24px; font-weight: 700; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 14px; max-width: 920px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
  .badge {{
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: rgba(255,255,255,0.12); color: #e2e8f0; border: 1px solid rgba(255,255,255,0.18);
  }}
  .badge.ok {{ background: rgba(13,148,136,0.28); border-color: rgba(45,212,191,0.45); color: #ccfbf1; }}

  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--line); border-radius: 14px;
    padding: 16px 18px; box-shadow: 0 2px 8px rgba(15,23,42,0.04);
  }}
  .kpi .k-label {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
  .kpi .k-val {{ font-size: 26px; font-weight: 800; margin: 4px 0 2px; letter-spacing: -0.02em; }}
  .kpi .k-sub {{ font-size: 12px; color: var(--slate); }}
  .c-blue {{ color: var(--blue); }}
  .c-teal {{ color: var(--teal); }}
  .c-amber {{ color: var(--amber); }}
  .c-rose {{ color: var(--rose); }}
  .c-violet {{ color: var(--violet); }}

  .tabs {{
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px;
    border-bottom: 1px solid var(--line); padding-bottom: 12px;
  }}
  .tab-btn {{
    border: 1px solid var(--line); background: var(--card); color: var(--muted);
    padding: 9px 15px; border-radius: 10px; font-size: 13.5px; font-weight: 600;
    cursor: pointer; transition: all 0.15s ease;
  }}
  .tab-btn:hover {{ border-color: var(--blue); color: var(--blue); }}
  .tab-btn.active {{
    background: var(--blue); color: #fff; border-color: var(--blue);
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}

  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 16px; }}
  .card {{
    background: var(--card); border: 1px solid var(--line); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(15,23,42,0.03);
  }}
  .card h2 {{ margin: 0 0 4px; font-size: 16px; font-weight: 700; }}
  .card .sub {{ font-size: 12.5px; color: var(--muted); margin-bottom: 14px; }}

  .bar-row {{ margin-bottom: 10px; }}
  .bar-head {{ display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 4px; gap: 8px; }}
  .bar-track {{ height: 11px; background: #eef2f7; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; transition: width 0.35s ease; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left; }}
  th {{ background: #f8fafc; font-weight: 700; color: #334155; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr:hover td {{ background: #f8fafc; }}

  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
  }}
  .pill-ok {{ background: var(--teal-soft); color: var(--teal); }}
  .pill-warn {{ background: var(--amber-soft); color: var(--amber); }}
  .pill-bad {{ background: var(--rose-soft); color: var(--rose); }}
  .pill-blue {{ background: var(--blue-soft); color: var(--blue); }}

  .callout {{
    border-left: 4px solid var(--blue); background: var(--blue-soft);
    padding: 12px 14px; border-radius: 0 10px 10px 0; font-size: 13px; color: #1e3a8a;
    margin-top: 12px;
  }}
  .callout.warn {{ border-left-color: var(--amber); background: var(--amber-soft); color: #78350f; }}
  .callout.rose {{ border-left-color: var(--rose); background: var(--rose-soft); color: #881337; }}
  .callout.teal {{ border-left-color: var(--teal); background: var(--teal-soft); color: #134e4a; }}

  .svg-box {{ width: 100%; overflow-x: auto; }}
  svg text {{ font-family: inherit; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}

  .funnel {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: stretch; }}
  .funnel-step {{
    flex: 1 1 180px; background: #f8fafc; border: 1px solid var(--line);
    border-radius: 12px; padding: 12px 14px; position: relative;
  }}
  .funnel-step .f-num {{ font-size: 24px; font-weight: 800; color: var(--blue); }}
  .funnel-step .f-title {{ font-size: 12.5px; font-weight: 700; margin: 2px 0; }}
  .funnel-step .f-note {{ font-size: 11.5px; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="eyebrow">NPPAD Fault Localization Workbench · Stage 1 → Stage 2 → Stage 3 Final Alignment</div>
    <h1>压水堆核电厂多粒度根因定位全景验收看板（Stage 3.5）</h1>
    <p>汇总 Stage 1（双侧 SGTR 基线）、Stage 2（18 物理区域级 E1.1–E5.1）与 Stage 3（70 维零泄漏变量级 S3.0–S3.4）的全部冻结实测数据，全面对齐项目起点参考图（变量级、数据驱动图、长窗停堆、极端边界与压力测试）。</p>
    <div class="badges">
      <span class="badge ok">协议版本：stage3.0-v1.0 · 自动交叉校验通过</span>
      <span class="badge">零泄漏 70 维常规仪表空间（0 破口直测/派生列）</span>
      <span class="badge">冻结测试集 test_178（122 独立同源严重度组）</span>
      <span class="badge">纯 Python 3.12.14 零第三方依赖</span>
    </div>
  </header>

  <div class="kpi-grid" id="kpi-strip"></div>

  <div class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="t1">1. 全景演进与样本对账</button>
    <button class="tab-btn" data-tab="t2">2. 参考图对齐与四柱裁决 (S3.1)</button>
    <button class="tab-btn" data-tab="t3">3. 图来源对照与扰动曲线 (S3.2)</button>
    <button class="tab-btn" data-tab="t4">4. 长窗停堆与泄漏取证 (S3.3)</button>
    <button class="tab-btn" data-tab="t5">5. 极端边界与压力测试 (S3.4)</button>
  </div>

  <!-- TAB 1 -->
  <section class="panel active" id="t1">
    <div class="grid-2">
      <div class="card">
        <h2>Stage 2：18 物理区域级五步消融演进（test_178, 6pt）</h2>
        <div class="sub">从空图无时间基线 E1.1 到通道剥离 + 有符号 MFM 先验 E5.1（独立未见 136 例达 1.0000）</div>
        <div id="chart-s2-ladder"></div>
        <div class="callout teal">
          <strong>关键对照：</strong>纯定性覆盖率基线 <code>Li2025-Proportion*-Only</code> 在压水堆 12 节点强连通闭环（SCC）下仅达 <strong>0.1011</strong>，证实必须融合首批越限、物理释放 DAG 与 MFM 角色先验；<code>E5.1</code> 条件重排率 <code>Rerank@1 = 1.0000</code>。
        </div>
      </div>
      <div class="card">
        <h2>Stage 3.1：70 维零泄漏变量级演进（test_178, 6pt）</h2>
        <div class="sub">粒度细化 3.9×（18 区域 → 70 单变量）后不仅无性能退化，反而自然解耦通道混淆</div>
        <div id="chart-s3-ladder"></div>
        <div class="callout">
          <strong>双口径一致：</strong><code>V-E5</code> 在 <code>Root-Var-Set</code> 与最严 <code>Strict-Single-Var</code> 上均达 <strong>0.9775</strong>（全量 <code>all_891 = 0.9731</code>），较 <code>V-E1</code> 净增 <strong>+70.79 pp</strong>（<code>0/126</code>，McNemar <code>p = 2.35e-38</code>）。
        </div>
      </div>
    </div>

    <div class="card">
      <h2>样本量全链路整数对账（1,217 → 912 → 874 → 891 → 178）与 Stage 1 基线衔接</h2>
      <div class="sub">彻底厘清仓库原始 CSV、参考图 1/2 样本数与本项目零泄漏主验收集的精确加减关系</div>
      <div class="funnel" id="funnel-counts"></div>
      <div class="callout warn">
        <strong>Stage 1 双侧 SGTR 衔接结论：</strong>210 条轨迹（42 测试 / 22 组）在无泄漏常规通道上 <code>non_graph_core = 1.0000</code>（Q1 成立，<code>+0.5000</code>）；常规无遮蔽下 <code>物理边 − 仅自环 = 0.0000</code>（满功率无噪触顶），但在 <strong>SG 本地测点全遮蔽</strong>探索诊断中物理边以 <strong>1.0000 vs 0.5000</strong> 证明了跨区域物理路径的有效性——直接引出 Stage 2/3 多事故跨区根因定位。
      </div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section class="panel" id="t2">
    <div class="grid-2">
      <div class="card">
        <h2>对齐参考图 2 右图：首批多于 1 个变量时的四柱裁决（test_178）</h2>
        <div class="sub">178/178 例首批越限变量数均 &gt; 1（中位数 33/70 个变量），对比全量 70 维 vs 零辐射 59 维</div>
        <div id="chart-four-bar"></div>
        <div class="callout teal">
          <strong>零辐射 <code>Sensor_Only_59var</code> 同样阶梯递增：</strong>0.5260 → 0.6474 → 0.7572 → <strong>0.7630</strong>，证实在剔除全部 11 个辐射通道后，MFM 角色先验与安全壳释放桥边仍贡献核心增量。
        </div>
      </div>
      <div class="card">
        <h2>96 → 70 维零泄漏变量图构造审计（S3.0）</h2>
        <div class="sub">从 97 列 CSV 经严格物理防泄漏清洗冻结 70 个常规仪表节点与 119 条有向物理边</div>
        <table>
          <thead><tr><th>构造维度</th><th class="num">数量</th><th>物理与防泄漏说明</th></tr></thead>
          <tbody>
            <tr><td>原始 CSV 变量（不含 TIME）</td><td class="num"><strong>96</strong></td><td>PCTRAN PWR 3-Loop 全量输出列</td></tr>
            <tr><td>剔除直接破口仿真流</td><td class="num"><span class="pill pill-bad">-5</span></td><td><code>WTRA, WTRB, WLR, WBK, WFLB</code>（现实不可直测）</td></tr>
            <tr><td>剔除破口派生/累积量</td><td class="num"><span class="pill pill-bad">-5</span></td><td><code>MBK, EBK, HLW, SGLK, RBLK</code>（等价泄漏）</td></tr>
            <tr><td>剔除恒定/严重事故晚期列</td><td class="num"><span class="pill pill-warn">-16</span></td><td>10 严重事故早期恒零 + 6 晚期/非活动常值</td></tr>
            <tr><td>冻结零泄漏常规仪表节点</td><td class="num"><span class="pill pill-ok">70</span></td><td>0 孤立节点、1 弱连通分量、2 非平凡 SCC ([28, 3])</td></tr>
            <tr><td>冻结物理图总边数 / 释放 DAG</td><td class="num"><span class="pill pill-blue">119 / 27</span></td><td>109 继承物理边 + 10 零泄漏桥接边；27 条无环释放 DAG</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>9 类主事故 70 维变量级逐类定位明细（V-E5, test_178, 6pt）</h2>
      <div class="sub">9 类中 7 类在 70 维单变量粒度下达到 100.0%，仅 4 条微漏 SGTR 在 110–160s 尚未冲破 3σ</div>
      <table id="tbl-per-class"></table>
    </div>
  </section>

  <!-- TAB 3 -->
  <section class="panel" id="t3">
    <div class="card">
      <h2>因果图来源同台对照：纯数据驱动 vs 混合图 vs 已知物理图（S3.2, test_178）</h2>
      <div class="sub">所有数据驱动图严格仅在 <code>train_533</code> 上学习，与已知物理图在同一 <code>V-E5</code> 推理引擎上评测</div>
      <div id="chart-s3-2-sources"></div>
      <div class="callout rose">
        <strong>为什么当前不能直接用数据推导边替代物理图？</strong>在 <code>dt=10 s</code> 采样混叠与双环共享辐射监测（<code>RM2/RM3</code>）混淆下，纯数据驱动方法（Granger / OnsetPrec / Lag-1）将大量因果方向学反（<code>Dir-F1 = 0.015–0.114</code>），<code>Hit@1</code> 暴跌至 <strong>0.0000–0.1124</strong>（远低于无图基线 <code>0.4213</code>），印证 DecompRCA Appendix J 结论。
      </div>
    </div>

    <div class="card">
      <h2>已知物理释放图（27 边）三类受控扰动退化曲线（30 seeds × test_178）</h2>
      <div class="sub">删边（平缓退化） vs 反转方向（快速坍塌） vs 随机注入伪边（+10 条伪边即出现 -36.6 pp 断崖！）</div>
      <div class="legend">
        <span><i class="dot" style="background:#0d9488"></i>随机删边（缺边鲁棒）</span>
        <span><i class="dot" style="background:#d97706"></i>随机反转方向（错向敏感）</span>
        <span><i class="dot" style="background:#e11d48"></i>随机注入伪边（假阳性断崖）</span>
      </div>
      <div class="grid-2" id="chart-perturb-wrap"></div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section class="panel" id="t4">
    <div class="grid-2">
      <div class="card">
        <h2>实验 A：长事故窗停堆截窗效应 & 滞后上限修复（S3.3, 零泄漏 70 维）</h2>
        <div class="sub">复现参考图 2「无时间 → 仅停堆截窗 → 首批+图+先验」三段规律，并根治长窗图回传倒灌</div>
        <div class="svg-box" id="chart-s3-3-windows"></div>
        <div class="callout teal">
          <strong>意外收获与彻底修复：</strong>无滞后上限的 <code>V-E5</code> 在全轨迹下会因晚期漂移倒灌退化至 <code>0.8202</code>；加入通用物理滞后上限 <code>0 ≤ pk[v] − pk[u] ≤ 5</code>（50 s 早期因果窗）后，<code>V-E5-LagCap</code> 在 60 s / 600 s / 全轨迹实现严格<strong>窗口长度不变性（0.9775 恒定）</strong>。
        </div>
      </div>
      <div class="card">
        <h2>实验 B（AUDIT-ONLY）：特征泄漏反事实取证审计</h2>
        <div class="sub">仅用于解释参考图 1/2 高分基线成因，绝不混入主验收成绩</div>
        <div id="chart-s3-3-leak"></div>
        <div class="callout warn">
          <strong>解开参考图 1 两大谜题：</strong><br/>
          1. <strong><code>FLB</code> 铁证（N=100）</strong>：零泄漏下给水 <code>WFWA/WFWB</code> 迟至 <code>t=160 s</code> 才越限，<code>V-E2</code> 恒判安全壳温度 <code>TRB</code>（给水命中率 <strong>0.00</strong>）；放回 <code>WFLB/WBK</code> 后瞬间跳至 <strong>1.00</strong>。<br/>
          2. <strong>基线虚高铁证</strong>：仅放回 5 个直测破口列，无时间 <code>V-E1</code> 即从 <code>0.2697</code> 暴涨至 <strong>0.4607</strong>（逼近参考图 2 的 <code>0.485</code>），<code>LOCA/LOCAC</code> 直接 <code>0 → 1.00</code>。
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 5 -->
  <section class="panel" id="t5">
    <div class="grid-2">
      <div class="card">
        <h2>套件 2：“锁孔效应”主源传感器全盲恢复率（test_178）</h2>
        <div class="sub">拔除每类首要直测源变量后，仅凭其余 69 维通道找回真实源区域（Region Hit@1）</div>
        <div id="chart-s3-4-keyhole"></div>
        <div class="callout teal">
          <strong>因果桥“盲源自愈”实证：</strong>总体 Region Hit@1 由无图 <code>0.1854</code> 翻倍至 <strong>0.3820</strong>；其中 <code>SGATR/SGBTR</code> 拔掉 <code>NSGA/NSGB</code> 后，无图基线归零，<code>V-E5</code> 沿 <code>LSGA/LSGB→RM3</code> 恢复至 <strong>0.9000 / 0.7727</strong>！
        </div>
      </div>
      <div class="card">
        <h2>套件 3 & 4：工业测量噪声（0%→2%）与在线检测延迟（+0s→+30s）</h2>
        <div class="sub">打破 PCTRAN 零噪声温室与零延迟假设，诚实量化真实能力下限</div>
        <div class="svg-box" id="chart-s3-4-noise"></div>
        <div class="svg-box" id="chart-s3-4-delay" style="margin-top:12px;"></div>
      </div>
    </div>

    <div class="card">
      <h2>套件 1（TT / LOF 极端边界）与方法论边界辨析</h2>
      <div class="grid-2" style="margin-bottom:0;">
        <div>
          <table>
            <thead><tr><th>极端单案（N=1）</th><th>基线排名</th><th>S3.4 改进后</th><th>test_178 副作用</th></tr></thead>
            <tbody>
              <tr><td><strong><code>TT_001</code></strong>（<code>anchor=10s</code>）</td><td><span class="pill pill-bad">Rank 70/70</span></td><td><span class="pill pill-blue">Rank 9</span>（<code>train_533</code> 跨轨迹兜底）</td><td><span class="pill pill-ok">0 退化</span></td></tr>
              <tr><td><strong><code>LOF_001</code></strong>（<code>scram=101.5s</code>）</td><td><span class="pill pill-warn">Rank 7</span></td><td><span class="pill pill-ok">Rank 4 (Hit@5)</span>（<code>+MFM-Trip</code>）</td><td><span class="pill pill-ok">0 回归</span></td></tr>
            </tbody>
          </table>
        </div>
        <div class="callout" style="margin-top:0;">
          <strong>严格方法论声明：S3.4 不是“手动类增强”，而是「评测端反事实压力测试」</strong><br/>
          • <strong>零训练集污染</strong>：所有噪声/盲蔽/延迟仅施加于已冻结模型的测试输入，模型零再训练；<br/>
          • <strong>严禁伪造少数类</strong>：绝不对 <code>N=1</code> 的 <code>LOF/TT</code> 复制扩增充数；<br/>
          • <strong>方向相反</strong>：压力测试让指标单调下降以诚实暴露边界，合法类扩增须回到 PCTRAN/RELAP5 重跑物理仿真。
        </div>
      </div>
    </div>
  </section>
</div>

<script>
const D = {payload};

// Tabs
document.querySelectorAll('.tab-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  }});
}});

function pct(v) {{ return (v * 100).toFixed(2) + '%'; }}

// KPI Strip
const kpis = [
  {{ label: '18 区域级最终 Hit@1 (E5.1)', val: pct(D.stage2_ladder.at(-1).hit1), sub: 'indep_136 = 100% · Rerank@1 = 100%', cls: 'c-blue' }},
  {{ label: '70 维变量级最终 Hit@1 (V-E5)', val: pct(D.stage3_1_ladder.at(-1).hit1), sub: 'Strict-Single-Var 同为 97.75% · p=2.35e-38', cls: 'c-teal' }},
  {{ label: '长窗/全轨迹不变性 (LagCap)', val: pct(D.stage3_3_windows[2].e5_lagcap), sub: '60s / 600s / 全轨迹恒定 97.75%（原无界 82.0%）', cls: 'c-violet' }},
  {{ label: '数据驱动图 vs 已知物理图', val: '0.0–11.2% vs 97.8%', sub: '+10 伪边即暴跌 -36.6 pp，证物理先验不可替代', cls: 'c-rose' }},
  {{ label: '锁孔盲蔽 / +30s 延迟 Hit@3', val: '38.2% / 98.9%', sub: 'SGTR 盲源 0%→90% · 延迟 30s 仍保持 98.9% Top-3', cls: 'c-amber' }},
];
document.getElementById('kpi-strip').innerHTML = kpis.map(k => `
  <div class="kpi">
    <div class="k-label">${{k.label}}</div>
    <div class="k-val ${{k.cls}}">${{k.val}}</div>
    <div class="k-sub">${{k.sub}}</div>
  </div>
`).join('');

function renderBars(containerId, items, colorFn) {{
  document.getElementById(containerId).innerHTML = items.map((it, idx) => `
    <div class="bar-row">
      <div class="bar-head">
        <span><strong>${{it.name}}</strong> <span style="color:#64748b">${{it.meta || ''}}</span></span>
        <span><strong>${{pct(it.val)}}</strong></span>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${{Math.max(1.5, it.val * 100)}}%; background:${{colorFn(it, idx)}};"></div>
      </div>
    </div>
  `).join('');
}}

// Tab 1 charts
renderBars('chart-s2-ladder', D.stage2_ladder.map(x => ({{
  name: x.label, val: x.hit1, meta: `MRR ${{x.mrr.toFixed(3)}}`
}})), (_, i) => i === D.stage2_ladder.length - 1 ? '#2563eb' : (i >= 4 ? '#3b82f6' : '#94a3b8'));

renderBars('chart-s3-ladder', D.stage3_1_ladder.map(x => ({{
  name: x.step, val: x.hit1, meta: `all_891 ${{pct(x.all891_hit1)}}`
}})), (it) => it.val >= 0.97 ? '#0d9488' : (it.val >= 0.55 ? '#14b8a6' : '#94a3b8'));

document.getElementById('funnel-counts').innerHTML = D.sample_reconciliation.map(s => `
  <div class="funnel-step">
    <div class="f-num">${{s.count.toLocaleString()}}</div>
    <div class="f-title">${{s.stage}}</div>
    <div class="f-note">${{s.note}}</div>
  </div>
`).join('');

// Tab 2 Four-bar & Per-class
document.getElementById('chart-four-bar').innerHTML = D.stage3_1_four_bar.map(b => `
  <div class="bar-row">
    <div class="bar-head">
      <span><strong>${{b.bar}}</strong></span>
      <span>70维全量 <strong>${{pct(b.full70_hit1)}}</strong> · 零辐射59维 <strong>${{pct(b.sensor59_hit1)}}</strong></span>
    </div>
    <div class="bar-track" style="margin-bottom:4px;">
      <div class="bar-fill" style="width:${{b.full70_hit1*100}}%; background:#2563eb;"></div>
    </div>
    <div class="bar-track" style="height:8px;">
      <div class="bar-fill" style="width:${{b.sensor59_hit1*100}}%; background:#0d9488;"></div>
    </div>
  </div>
`).join('');

document.getElementById('tbl-per-class').innerHTML = `
  <thead><tr>
    <th>事故类</th><th>源区域</th><th class="num">N</th><th>Root-Var-Set (最严单变量)</th>
    <th class="num">Root-Set Hit@1</th><th class="num">Strict Hit@1</th><th class="num">MRR</th><th>剩余误判</th>
  </tr></thead>
  <tbody>
    ${{D.stage3_1_ve5_per_class.map(r => `
      <tr>
        <td><strong><code>${{r.cls}}</code></strong></td>
        <td><code>${{r.region}}</code></td>
        <td class="num">${{r.n}}</td>
        <td><code>${{r.root_set}}</code> (<strong>${{r.strict_var}}</strong>)</td>
        <td class="num"><span class="pill ${{r.hit1 >= 0.95 ? 'pill-ok' : 'pill-warn'}}">${{pct(r.hit1)}}</span></td>
        <td class="num">${{pct(r.strict_hit1)}}</td>
        <td class="num">${{r.mrr.toFixed(4)}}</td>
        <td>${{r.confused.length ? r.confused.map(c => `${{c[0]}}(${{c[1]}})`).join(', ') : '无误判'}}</td>
      </tr>
    `).join('')}}
  </tbody>
`;

// Tab 3 S3.2 sources + perturbation SVG curves
renderBars('chart-s3-2-sources', D.stage3_2_graph_sources.map(s => ({{
  name: s.label,
  val: s.hit1,
  meta: `${{s.n_edges}}边 · Dir-F1=${{s.dir_f1.toFixed(3)}} · 反向${{s.reversed}}`
}})), (it) => {{
  if (it.val >= 0.95) return '#0d9488';
  if (it.val < 0.15) return '#e11d48';
  return '#64748b';
}});

function miniLineSVG(title, pts, color) {{
  const W = 380, H = 200, padL = 42, padR = 16, padT = 26, padB = 34;
  const cw = W - padL - padR, ch = H - padT - padB;
  const xs = pts.map((_, i) => padL + (pts.length === 1 ? cw/2 : (i / (pts.length - 1)) * cw));
  const ys = pts.map(p => padT + (1 - p.hit1) * ch);
  const poly = xs.map((x, i) => `${{x.toFixed(1)}},${{ys[i].toFixed(1)}}`).join(' ');
  const grid = [0, 0.25, 0.5, 0.75, 1.0].map(g => {{
    const y = padT + (1 - g) * ch;
    return `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>
            <text x="${{padL-6}}" y="${{y+4}}" text-anchor="end" font-size="10" fill="#64748b">${{Math.round(g*100)}}%</text>`;
  }}).join('');
  const dots = pts.map((p, i) => `
    <circle cx="${{xs[i]}}" cy="${{ys[i]}}" r="4" fill="${{color}}" stroke="#fff" stroke-width="1.5"/>
    <text x="${{xs[i]}}" y="${{ys[i]-8}}" text-anchor="middle" font-size="10" font-weight="700" fill="${{color}}">${{(p.hit1*100).toFixed(1)}}</text>
    <text x="${{xs[i]}}" y="${{H-12}}" text-anchor="middle" font-size="10" fill="#475569">${{p.x}}</text>
  `).join('');
  return `<div style="border:1px solid #e2e8f0; border-radius:12px; padding:10px; background:#fafcff;">
    <svg viewBox="0 0 ${{W}} ${{H}}" width="100%">
      <text x="${{padL}}" y="15" font-size="12" font-weight="700" fill="#0f172a">${{title}}</text>
      ${{grid}}
      <polyline fill="none" stroke="${{color}}" stroke-width="2.6" points="${{poly}}"/>
      ${{dots}}
    </svg>
  </div>`;
}}

document.getElementById('chart-perturb-wrap').innerHTML =
  miniLineSVG('随机删边（0% → 100% 缺边）', D.stage3_2_perturbation.deletion, '#0d9488') +
  miniLineSVG('随机反转方向（0% → 100% 错向）', D.stage3_2_perturbation.reversal, '#d97706') +
  miniLineSVG('随机注入伪边（+0 → +200 假阳性）', D.stage3_2_perturbation.spurious, '#e11d48');

// Tab 4 S3.3 multi-series line SVG + leak bars
function multiLineSVG(title, labels, series) {{
  const W = 540, H = 230, padL = 44, padR = 24, padT = 30, padB = 34;
  const cw = W - padL - padR, ch = H - padT - padB;
  const xs = labels.map((_, i) => padL + (labels.length === 1 ? cw/2 : (i / (labels.length - 1)) * cw));
  const grid = [0, 0.25, 0.5, 0.75, 1.0].map(g => {{
    const y = padT + (1 - g) * ch;
    return `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>
            <text x="${{padL-6}}" y="${{y+4}}" text-anchor="end" font-size="10" fill="#64748b">${{Math.round(g*100)}}%</text>`;
  }}).join('');
  const xLbls = labels.map((lb, i) => `<text x="${{xs[i]}}" y="${{H-10}}" text-anchor="middle" font-size="11" fill="#334155">${{lb}}</text>`).join('');
  const lines = series.map(s => {{
    const ys = s.vals.map(v => padT + (1 - v) * ch);
    const poly = xs.map((x, i) => `${{x.toFixed(1)}},${{ys[i].toFixed(1)}}`).join(' ');
    return `<polyline fill="none" stroke="${{s.color}}" stroke-width="2.5" stroke-dasharray="${{s.dash || ''}}" points="${{poly}}"/>` +
      s.vals.map((v, i) => `
        <circle cx="${{xs[i]}}" cy="${{ys[i]}}" r="3.8" fill="${{s.color}}" stroke="#fff" stroke-width="1.3"/>
        <text x="${{xs[i]}}" y="${{ys[i] + (s.dy || -8)}}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${{s.color}}">${{(v*100).toFixed(1)}}%</text>
      `).join('');
  }}).join('');
  const leg = series.map((s, idx) => `<span><i class="dot" style="background:${{s.color}}"></i>${{s.name}}</span>`).join('');
  return `<div class="legend">${{leg}}</div><svg viewBox="0 0 ${{W}} ${{H}}" width="100%">
    <text x="${{padL}}" y="16" font-size="12" font-weight="700" fill="#0f172a">${{title}}</text>
    ${{grid}}${{xLbls}}${{lines}}
  </svg>`;
}}

document.getElementById('chart-s3-3-windows').innerHTML = multiLineSVG(
  '不同事故观测窗 Hit@1 演进（零泄漏 70 维, test_178）',
  D.stage3_3_windows.map(w => w.label),
  [
    {{ name: 'V-E5-LagCap (Δk≤5)', color: '#0d9488', vals: D.stage3_3_windows.map(w => w.e5_lagcap), dy: -9 }},
    {{ name: 'V-E5 (无滞后上限)', color: '#7c3aed', dash: '5,3', vals: D.stage3_3_windows.map(w => w.e5_unbounded), dy: 14 }},
    {{ name: 'V-E2 (首批越限)', color: '#2563eb', vals: D.stage3_3_windows.map(w => w.e2), dy: -8 }},
    {{ name: 'V-E1-PreScram (仅停堆)', color: '#d97706', vals: D.stage3_3_windows.map(w => w.prescram), dy: -8 }},
    {{ name: 'V-E1 (无时间)', color: '#e11d48', vals: D.stage3_3_windows.map(w => w.e1), dy: 13 }},
  ]
);

renderBars('chart-s3-3-leak', [
  {{ name: '零泄漏 70维 · V-E1（无时间）', val: D.stage3_3_leak_test178[0].e1_hit1, meta: 'LOCA/LOCAC = 0.00' }},
  {{ name: 'AUDIT-ONLY 75维 (+5破口) · V-E1', val: D.stage3_3_leak_test178[1].e1_hit1, meta: 'LOCA/LOCAC 飙升至 1.00' }},
  {{ name: 'FLB 零泄漏 70维 · 给水 WFWA/B 命中', val: D.stage3_3_flb.zero_leak_e2_fw_hit1, meta: 'TRB 100/100 抢跑，给水迟至 160s' }},
  {{ name: 'FLB AUDIT-ONLY 75维 (+WFLB/WBK) · 破口命中', val: D.stage3_3_flb.audit75_e2_break_hit1, meta: 'WBK/WFLB t=110s 同步跳变' }},
], (_, i) => i % 2 === 0 ? '#0d9488' : '#e11d48');

// Tab 5 S3.4 Key-Hole, Noise, Delay
const khRows = Object.entries(D.stage3_4_suite2.per_class).map(([cls, r]) => ({{
  name: `${{cls}}（盲蔽 ${{r.masked_var}} → ${{r.source_region}}）`,
  val: r.ve5_reg_h1,
  meta: `V-E2=${{pct(r.ve2_reg_h1)}} · V-E5 Hit@3=${{pct(r.ve5_reg_h3)}}`
}}));
renderBars('chart-s3-4-keyhole', khRows, (it) => it.val >= 0.7 ? '#0d9488' : '#cbd5e1');

document.getElementById('chart-s3-4-noise').innerHTML = multiLineSVG(
  '套件 3：加性工业测量高斯噪声退化曲线（10 seeds × test_178）',
  D.stage3_4_suite3.map(r => r.noise_pct.toFixed(2) + '%'),
  [
    {{ name: 'V-E5-LagCap Hit@1', color: '#0d9488', vals: D.stage3_4_suite3.map(r => r.ve5_h1_mean), dy: -8 }},
    {{ name: 'V-E2 Hit@1', color: '#2563eb', vals: D.stage3_4_suite3.map(r => r.ve2_h1_mean), dy: -8 }},
    {{ name: 'V-E1 Hit@1', color: '#e11d48', vals: D.stage3_4_suite3.map(r => r.ve1_h1_mean), dy: 13 }},
  ]
);

document.getElementById('chart-s3-4-delay').innerHTML = multiLineSVG(
  '套件 4：在线异常检测延迟（锚点漂移 +0s → +30s, test_178）',
  D.stage3_4_suite4.map(r => `+${{r.shift_s}}s`),
  [
    {{ name: 'V-E5-LagCap Hit@3', color: '#7c3aed', dash: '4,3', vals: D.stage3_4_suite4.map(r => r.ve5_h3), dy: -8 }},
    {{ name: 'V-E5-LagCap Hit@1', color: '#0d9488', vals: D.stage3_4_suite4.map(r => r.ve5_h1), dy: 14 }},
    {{ name: 'V-E2 Hit@1', color: '#2563eb', vals: D.stage3_4_suite4.map(r => r.ve2_h1), dy: -8 }},
    {{ name: 'V-E1 Hit@1', color: '#e11d48', vals: D.stage3_4_suite4.map(r => r.ve1_h1), dy: 13 }},
  ]
);
</script>
</body>
</html>
"""


def main() -> None:
    OUTPUT_STAGE3_DIR.mkdir(parents=True, exist_ok=True)
    summary = build_panoramic_summary()

    summary_path = OUTPUT_STAGE3_DIR / "s3_5_panoramic_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    html = render_dashboard_html(summary)
    html_path = OUTPUT_STAGE3_DIR / "s3_5_panoramic_dashboard.html"
    html_path.write_text(html, encoding="utf-8")

    print(f"[S3.5] Cross-stage integrity assertions PASSED ({summary['protocol_version']})")
    print(f"[S3.5] Summary JSON -> {summary_path}")
    print(f"[S3.5] Panoramic HTML -> {html_path} ({len(html):,} chars)")


if __name__ == "__main__":
    main()
