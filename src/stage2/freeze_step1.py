"""Stage 2.1 (Steps 2.1.1 - 2.1.6): Multi-scenario sample audit, timing & scram
verification, steady-state baseline & whitelist freeze, train-only scale freeze,
and leakage-free split generation with Stage 1 regression isolation.

Outputs:
  - data/processed/stage2/scenario_audit_18classes.csv
  - data/processed/stage2/sample_manifest_stage2.csv
  - data/processed/stage2/variable_whitelist_stage2.csv
  - data/processed/stage2/split_manifest_stage2_v1.json
  - data/processed/stage2/channel_scales_stage2_v1.json
  - outputs/stage2/stage2_1_audit_report.md

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT_DIR / "src" / "graph"
if str(GRAPH_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_DIR))

from build_full_plant_graph import VAR_TO_NODE  # noqa: E402
from config import (  # noqa: E402
    E2_THRESHOLD_GRID,
    EARLY_WINDOW_POINTS,
    FORBIDDEN_DIRECT_LEAK_AND_DERIVED,
    FORBIDDEN_META_AND_NONUNIFORM,
    FULL_PLANT_GRAPH_PATH,
    LOOP_SCALE_DIVISOR,
    MAIN_WINDOW_POINTS,
    PRE_FAULT_OFFSET_S,
    RANDOM_SEED,
    RAW_NPPAD_DIR,
    SAMPLING_DT_S,
    SCENARIO_REGISTRY,
    STAGE1_PROCESSED_DIR,
    STAGE2_GRAPH_VERSION,
    STAGE2_OUTPUTS_DIR,
    STAGE2_PROCESSED_DIR,
    STAGE2_PROTOCOL_VERSION,
    STAGE2_SPLIT_VERSION,
    UPSTREAM_COMMIT,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_report(path: Path) -> dict[str, object]:
    if not path.exists():
        return {
            "initial_ic": "MISSING",
            "report_malf_time_s": None,
            "malfunction_id": None,
            "report_fraction_pct": None,
            "report_scram_time_s": None,
            "has_hpi": False,
        }
    text = path.read_text(encoding="utf-8", errors="replace")
    ic_m = re.search(r"Reset to IC #(\d+)", text)
    malf_m = re.search(
        r"([0-9]+\.[0-9]+)\s+sec,\s+Malfunction\s+#\s*(\d+)\s+Fraction\s*=\s*(-?[0-9]+\.[0-9]+)\s*%",
        text,
    )
    scram_m = re.search(r"([0-9]+\.[0-9]+)\s+sec,\s+Reactor Scram", text)
    return {
        "initial_ic": f"IC #{ic_m.group(1)}" if ic_m else "UNKNOWN",
        "report_malf_time_s": float(malf_m.group(1)) if malf_m else None,
        "malfunction_id": int(malf_m.group(2)) if malf_m else None,
        "report_fraction_pct": float(malf_m.group(3)) if malf_m else None,
        "report_scram_time_s": float(scram_m.group(1)) if scram_m else None,
        "has_hpi": bool(re.search(r"HPI Pump", text)),
    }


def inspect_trajectory_csv(
    csv_path: Path,
    base_cols: list[str],
    anchor_s: float | None,
) -> dict[str, object]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx_t = header.index("TIME")
        idx_rhrd = header.index("RHRD")
        idx_tbld = header.index("TBLD")
        base_indices = [header.index(c) for c in base_cols]

        n_rows = 0
        times: list[float] = []
        has_nan = False
        csv_scram_s: float | None = None
        main_win_hash = hashlib.sha256()

        t_pre = (anchor_s - PRE_FAULT_OFFSET_S) if anchor_s is not None else None
        t_win_end = (
            anchor_s + (MAIN_WINDOW_POINTS - 1) * SAMPLING_DT_S
            if anchor_s is not None
            else None
        )
        has_pre_sample = False
        main_window_count = 0

        for row in reader:
            if not row:
                continue
            n_rows += 1
            t = float(row[idx_t])
            times.append(t)
            for cell in row:
                val = float(cell)
                if math.isnan(val) or math.isinf(val):
                    has_nan = True
            # Detect true reactor scram in CSV: full scram bank drop (RHRD <= -6.0)
            # or coupled turbine trip (TBLD <= 1.0, excluding pure LR which has no scram report)
            rhrd = float(row[idx_rhrd])
            tbld = float(row[idx_tbld])
            if csv_scram_s is None and t > 0.0:
                if rhrd <= -6.0 or (rhrd <= -4.5 and tbld <= 5.0):
                    csv_scram_s = t
            if t_pre is not None and abs(t - t_pre) < 1e-6:
                has_pre_sample = True
            if anchor_s is not None and t_win_end is not None and anchor_s <= t <= t_win_end:
                main_window_count += 1
                main_win_hash.update(
                    (",".join(row[ci] for ci in base_indices) + "\n").encode("utf-8")
                )

    dts = sorted({round(times[i + 1] - times[i], 6) for i in range(len(times) - 1)}) if len(times) > 1 else []
    return {
        "n_cols": len(header),
        "n_rows": n_rows,
        "t_min_s": times[0] if times else None,
        "t_max_s": times[-1] if times else None,
        "dt_values": dts,
        "has_nan_or_inf": has_nan,
        "has_pre_sample": has_pre_sample,
        "main_window_count": main_window_count,
        "csv_scram_time_s": csv_scram_s,
        "main_window_sha256": main_win_hash.hexdigest(),
    }


def classify_e4_scram(
    anchor_s: float | None,
    report_scram_s: float | None,
    csv_scram_s: float | None,
) -> tuple[str, int | None, bool]:
    """Classify trajectory for Stage 2 E4 (pre-scram window truncation).

    Returns (status, n_pre_scram_points_in_main_window, window_actually_truncated).
    Cross-checks report scram time against CSV control-rod scram drop so mismatches
    (e.g., LOCA/43 report=45.0s vs CSV=130.0s) are isolated as `scram_time_unresolved`.
    """
    if anchor_s is None:
        return "not_applicable", None, False
    win_times = [anchor_s + i * SAMPLING_DT_S for i in range(MAIN_WINDOW_POINTS)]
    win_end = win_times[-1]

    if report_scram_s is None:
        return "no_scram", MAIN_WINDOW_POINTS, False

    # Cross-check: CSV scram sample should occur within [report_scram_s - 5s, report_scram_s + 25s]
    if csv_scram_s is not None:
        if not (report_scram_s - 5.0 <= csv_scram_s <= report_scram_s + 25.0):
            return "scram_time_unresolved", None, False

    if report_scram_s > win_end:
        return "scram_after_window", MAIN_WINDOW_POINTS, False

    # Count strictly pre-scram native samples t in [anchor, win_end] with t < report_scram_s
    pre_pts = sum(1 for t in win_times if t < report_scram_s)
    if pre_pts == 0:
        return "window_too_short_0pt", 0, True
    return "truncated_valid", pre_pts, True


def assign_stage2_splits(
    included_records: list[dict[str, object]],
    stage1_split_map: dict[str, str],
) -> dict[str, object]:
    """Freeze leakage-free train / dev / test splits at the homologous-group level.

    - SGATR & SGBTR inherit Stage 1's exact frozen splits; Stage 1 test trajectories
      are tagged `stage1_regression_test`.
    - New multi-region classes are stratified by severity decile (60% train / 20% dev / 20% test)
      at the homologous group level (`loca_sev_k`, `rod_sev_k`, `slbic_sev_k`, `llb_sev_k`,
      `lr_sev_k`), with test trajectories tagged `independent_unseen_test`.
    """
    rng = random.Random(RANDOM_SEED)
    group_to_split: dict[str, str] = {}

    # 1. Inherit Stage 1 exact splits for SGATR/SGBTR
    for rec in included_records:
        if rec["accident_class"] in ("SGATR", "SGBTR"):
            tid = str(rec["trajectory_id"])
            s1_sp = stage1_split_map[tid]
            s2_sp = "dev" if s1_sp == "val" else s1_sp
            gid = str(rec["group_id"])
            if gid in group_to_split:
                assert group_to_split[gid] == s2_sp
            group_to_split[gid] = s2_sp

    # 2. Stratified decile group split for each new group family
    family_groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    seen_groups = set(group_to_split.keys())
    for rec in included_records:
        gid = str(rec["group_id"])
        if gid in seen_groups:
            continue
        seen_groups.add(gid)
        fam = str(rec["group_family"])
        sev_mag = abs(int(rec["severity_pct"]))
        family_groups[fam].append((sev_mag, gid))

    for fam in sorted(family_groups.keys()):
        items = sorted(family_groups[fam], key=lambda x: x[0])
        # Partition into 10 approximately equal severity strata (deciles)
        n_g = len(items)
        for dec in range(10):
            start = (dec * n_g) // 10
            end = ((dec + 1) * n_g) // 10
            chunk = [gid for _, gid in items[start:end]]
            rng.shuffle(chunk)
            k = len(chunk)
            n_test = max(1, round(k * 0.2)) if k >= 3 else 0
            n_dev = max(1, round(k * 0.2)) if k >= 3 else 0
            n_train = k - n_dev - n_test
            for gid in chunk[:n_train]:
                group_to_split[gid] = "train"
            for gid in chunk[n_train : n_train + n_dev]:
                group_to_split[gid] = "dev"
            for gid in chunk[n_train + n_dev :]:
                group_to_split[gid] = "test"

    # Attach split & eval_role, verify strict zero overlap
    split_trajs: dict[str, set[str]] = defaultdict(set)
    split_groups: dict[str, set[str]] = defaultdict(set)
    by_split_region: dict[str, Counter[str]] = defaultdict(Counter)
    by_split_class: dict[str, Counter[str]] = defaultdict(Counter)
    by_eval_role: Counter[str] = Counter()

    for rec in included_records:
        gid = str(rec["group_id"])
        sp = group_to_split[gid]
        rec["split"] = sp
        if sp == "test":
            role = (
                "stage1_regression_test"
                if rec["accident_class"] in ("SGATR", "SGBTR")
                else "independent_unseen_test"
            )
        else:
            role = sp
        rec["eval_role"] = role
        split_trajs[sp].add(str(rec["trajectory_id"]))
        split_groups[sp].add(gid)
        by_split_region[sp][str(rec["source_region"])] += 1
        by_split_class[sp][str(rec["accident_class"])] += 1
        by_eval_role[role] += 1

    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        assert split_trajs[a].isdisjoint(split_trajs[b]), f"Trajectory overlap {a}/{b}"
        assert split_groups[a].isdisjoint(split_groups[b]), f"Group overlap {a}/{b}"

    return {
        "split_version": STAGE2_SPLIT_VERSION,
        "protocol_version": STAGE2_PROTOCOL_VERSION,
        "random_seed": RANDOM_SEED,
        "inheritance_note": "SGATR/SGBTR strictly inherit Stage 1 split_manifest_v1.json (val->dev, test->stage1_regression_test).",
        "overlap_audit": {
            "train_dev_traj_overlap": 0,
            "train_test_traj_overlap": 0,
            "dev_test_traj_overlap": 0,
            "train_dev_group_overlap": 0,
            "train_test_group_overlap": 0,
            "dev_test_group_overlap": 0,
        },
        "eval_role_counts": dict(by_eval_role),
        "splits": {
            sp: {
                "n_groups": len(split_groups[sp]),
                "n_trajectories": len(split_trajs[sp]),
                "by_source_region": dict(sorted(by_split_region[sp].items())),
                "by_accident_class": dict(sorted(by_split_class[sp].items())),
                "groups": sorted(split_groups[sp]),
            }
            for sp in ("train", "dev", "test")
        },
    }


def compute_train_only_channel_scales(
    included_records: list[dict[str, object]],
    base_cols: list[str],
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]]]:
    """Compute pre-fault steady-state scale floors & post-fault train statistics
    strictly on `train` split trajectories (zero dev/test leakage).
    """
    train_recs = [r for r in included_records if r["split"] == "train"]
    n_cols = len(base_cols)

    # Track:
    # 1. Pre-injection steady-state sample std over t in [10..100s] per train trajectory
    # 2. Pre-injection max drift |x(t) - x(t_pre)| for audit transparency (catches RW/RI ramp)
    # 3. Pre-injection baseline magnitude x(t_pre) across train
    # 4. Post-injection main-window max |x(t) - x(t_pre)| across train
    pre_stds_list: list[list[float]] = [[] for _ in range(n_cols)]
    pre_abs_devs: list[list[float]] = [[] for _ in range(n_cols)]
    pre_base_vals: list[list[float]] = [[] for _ in range(n_cols)]
    post_max_devs: list[list[float]] = [[] for _ in range(n_cols)]

    for rec in train_recs:
        anchor = float(rec["anchor_time_s"])
        t_pre = anchor - PRE_FAULT_OFFSET_S
        t_end = anchor + (MAIN_WINDOW_POINTS - 1) * SAMPLING_DT_S
        csv_path = RAW_NPPAD_DIR / str(rec["csv_relpath"])

        pre_rows: list[list[float]] = []
        post_rows: list[list[float]] = []
        ref_row: list[float] | None = None

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            hdr = next(reader)
            idx_t = hdr.index("TIME")
            col_idx = [hdr.index(c) for c in base_cols]
            for row in reader:
                if not row:
                    continue
                t = float(row[idx_t])
                if t > t_end:
                    break
                vals = [
                    float(row[ci]) / LOOP_SCALE_DIVISOR.get(c, 1.0)
                    for c, ci in zip(base_cols, col_idx)
                ]
                if 10.0 <= t <= t_pre:
                    pre_rows.append(vals)
                    if abs(t - t_pre) < 1e-6:
                        ref_row = vals
                elif anchor <= t <= t_end:
                    post_rows.append(vals)

        assert ref_row is not None and len(post_rows) == MAIN_WINDOW_POINTS
        n_pre = len(pre_rows)
        for j in range(n_cols):
            rv = ref_row[j]
            pre_base_vals[j].append(rv)
            if n_pre >= 2:
                pvals = [r[j] for r in pre_rows]
                pmu = sum(pvals) / n_pre
                pvar = sum((v - pmu) ** 2 for v in pvals) / (n_pre - 1)
                pre_stds_list[j].append(math.sqrt(pvar))
                pre_abs_devs[j].append(max(abs(v - rv) for v in pvals))
            post_dev = max(abs(r[j] - rv) for r in post_rows)
            post_max_devs[j].append(post_dev)

    scales: dict[str, dict[str, object]] = {}
    var_rows: list[dict[str, object]] = []
    for j, col in enumerate(base_cols):
        region = VAR_TO_NODE[col]
        loop_div = LOOP_SCALE_DIVISOR.get(col, 1.0)
        bvals = pre_base_vals[j]
        mean_ref = sum(bvals) / len(bvals)

        pstds = sorted(pre_stds_list[j])
        pre_std_median = pstds[len(pstds) // 2] if pstds else 0.0
        pdevs = sorted(pre_abs_devs[j])
        pre_p95 = pdevs[int(0.95 * (len(pdevs) - 1))] if pdevs else 0.0
        pre_rms = math.sqrt(sum(d * d for d in pdevs) / len(pdevs)) if pdevs else 0.0

        odevs = sorted(post_max_devs[j])
        post_p50 = odevs[len(odevs) // 2]
        post_p90 = odevs[int(0.90 * (len(odevs) - 1))]
        post_max = odevs[-1]
        active_train = post_max > 1e-12

        # Robust frozen scale floor (v1.1): median of train per-trajectory pre-fault std
        # (immune to the 20.3% RW/RI pre-injection ramp batch) guarded by relative physical floor.
        rel_floor = max(abs(mean_ref) * 1e-4, 1e-4)
        scale_floor = max(pre_std_median, rel_floor)

        if col in FORBIDDEN_DIRECT_LEAK_AND_DERIVED:
            role = f"forbidden_{FORBIDDEN_DIRECT_LEAK_AND_DERIVED[col]}"
            allowed = False
        elif not active_train:
            role = "excluded_constant_in_train_main_window"
            allowed = False
        else:
            role = "whitelist_ordinary_active"
            allowed = True

        scales[col] = {
            "region": region,
            "loop_scale_divisor": loop_div,
            "allowed_in_stage2": allowed,
            "audit_role": role,
            "train_pre_ref_mean": round(mean_ref, 6),
            "train_pre_std_median": round(pre_std_median, 6),
            "train_pre_drift_rms": round(pre_rms, 6),
            "train_pre_drift_p95": round(pre_p95, 6),
            "frozen_scale_floor": round(scale_floor, 6),
            "train_post_dev_p50": round(post_p50, 6),
            "train_post_dev_p90": round(post_p90, 6),
            "train_post_dev_max": round(post_max, 6),
        }
        var_rows.append(
            {
                "col_index": j + 1,
                "column": col,
                "physical_region": region,
                "loop_scale_divisor": loop_div,
                "audit_role": role,
                "allowed_in_stage2": allowed,
                "active_in_train_main_window": active_train,
                "train_pre_ref_mean": round(mean_ref, 6),
                "train_pre_std_median": round(pre_std_median, 6),
                "train_pre_drift_p95": round(pre_p95, 6),
                "frozen_scale_floor": round(scale_floor, 6),
                "train_post_dev_p90": round(post_p90, 6),
                "train_post_dev_max": round(post_max, 6),
            }
        )

    # Also append the 4 forbidden meta / non-uniform columns for completeness
    for col, reason in FORBIDDEN_META_AND_NONUNIFORM.items():
        var_rows.append(
            {
                "col_index": 0,
                "column": col,
                "physical_region": "META_OR_EXTRA",
                "loop_scale_divisor": 1.0,
                "audit_role": f"forbidden_{reason}",
                "allowed_in_stage2": False,
                "active_in_train_main_window": False,
                "train_pre_ref_mean": "",
                "train_pre_std_median": "",
                "train_pre_drift_p95": "",
                "frozen_scale_floor": "",
                "train_post_dev_p90": "",
                "train_post_dev_max": "",
            }
        )

    return scales, var_rows


def write_audit_report(
    scenario_rows: list[dict[str, object]],
    all_records: list[dict[str, object]],
    split_summary: dict[str, object],
    var_rows: list[dict[str, object]],
) -> None:
    included = [r for r in all_records if r["included_stage2_main"]]
    e4_counts = Counter(str(r["e4_scram_status"]) for r in included)
    e4_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    mismatches: list[dict[str, object]] = []
    for r in included:
        e4_by_class[str(r["accident_class"])][str(r["e4_scram_status"])] += 1
        if r["e4_scram_status"] == "scram_time_unresolved":
            mismatches.append(r)

    allowed_vars = [r for r in var_rows if r["allowed_in_stage2"]]
    allowed_by_region: dict[str, list[str]] = defaultdict(list)
    for r in allowed_vars:
        allowed_by_region[str(r["physical_region"])].append(str(r["column"]))

    graph_data = json.loads(FULL_PLANT_GRAPH_PATH.read_text(encoding="utf-8"))
    all_18_regions = [str(n["id"]) for n in graph_data["nodes"]]
    observable_regions = sorted(allowed_by_region.keys())
    unobserved_regions = sorted(set(all_18_regions) - set(observable_regions))
    included_classes = [r for r in scenario_rows if r["tier"] == "included_main"]
    included_regions = sorted({str(r["source_region"]) for r in included_classes})

    lines: list[str] = [
        "# Stage 2.1 — 多场景源区标签、时间锚点、信号白名单与防泄漏切分基线审计报告",
        "",
        f"- **协议版本**：`{STAGE2_PROTOCOL_VERSION}`",
        f"- **上游数据锁定修订**：`{UPSTREAM_COMMIT}`",
        f"- **基础物理图谱**：`{STAGE2_GRAPH_VERSION}`（18 物理区域节点 / 34 有向边）",
        f"- **切分版本**：`{STAGE2_SPLIT_VERSION}`（随机种子 `{RANDOM_SEED}`）",
        "",
        "---",
        "",
        "## Stage 2.1.1 — 候选场景全量盘点与单源区域标签核实",
        "",
        f"- **全库扫描规模**：18 类满功率工况、共 **{len(all_records)}** 条原始轨迹。",
        f"- **主评测纳入规模**：**{len(included_classes)} 类事故** → **{len(included_regions)} 个独立可定位源区域**（`{', '.join(included_regions)}`），有效完整轨迹 **{len(included)}** 条（排除 `RI` 18 条 11 行截断样本及 `LOCAC_026`/`LOCAC_030` 2 条上游误标 `Malfunction #3` 污染样本）。",
        "- **事故类别数与可定位源区域数分开统计**：`RW` 与 `RI` 共同映射至 `CORE`；`LOCA` 与 `LOCAC` 因 PCTRAN Fig. 4 将一回路集总为单一控制体 $V_1$（实测 `THA==THB`、`TCA==TCB` 高度对称），故共同映射至 `RCS_BULK`。",
        "",
        "| 工况 | 纳入层级 | 源区域标签 | 原始条数 | 纳入条数 | 注入锚点 | 核实依据 / 排除原因 |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for sr in scenario_rows:
        anc = f"{sr['anchor_time_s']}s" if sr["anchor_time_s"] != "" else "-"
        lines.append(
            f"| `{sr['accident_class']}` | `{sr['tier']}` | `{sr['source_region']}` | "
            f"{sr['n_total']} | {sr['n_included']} | {anc} | {sr['evidence']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Stage 2.1.2 — 逐类时间基准核对与 E4 停堆截窗可行性摸底",
            "",
            "- **注入锚点核实**：全部 9 类主评测工况的 `Transient Report.txt` 均在 `0.5 s` 记录故障下达，实际按 PCTRAN `Delay = 100 s` 配置在 `100.5 s` 起效，统一以首个注入后原生采样点 **`TIME = 110.0 s`** 作为锚点（6 点主窗 `110–160 s`，3 点早窗 `110–130 s`）。",
            "- **E4 停堆时刻交叉核验（事件报告 vs CSV 控制棒跌落 `RHRD`）**：",
            f"  - 全量纳入轨迹（{len(included)} 条）E4 状态汇总："
            + "、".join(f"`{k}` = **{v}**" for k, v in sorted(e4_counts.items())),
            f"  - 捕获报告与 CSV 停堆时刻冲突异常轨迹：**{len(mismatches)}** 条（"
            + (
                ", ".join(
                    f"`{m['trajectory_id']}` (报告={m['report_scram_time_s']}s vs CSV={m['csv_scram_time_s']}s)"
                    for m in mismatches
                )
                if mismatches
                else "无"
            )
            + "），已隔离标记为 `scram_time_unresolved`。",
            "",
            "| 工况 | 纳入数 | 无停堆 (`no_scram`) | 停堆在主窗后 (`scram_after_window`) | 窗内截断且有效 (`truncated_valid`) | 停堆≤锚点/0点 (`window_too_short_0pt`) | 时刻冲突 (`scram_time_unresolved`) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sr in included_classes:
        cls = str(sr["accident_class"])
        ec = e4_by_class[cls]
        lines.append(
            f"| `{cls}` | {sr['n_included']} | {ec['no_scram']} | {ec['scram_after_window']} | "
            f"{ec['truncated_valid']} | {ec['window_too_short_0pt']} | {ec['scram_time_unresolved']} |"
        )

    lines.extend(
        [
            "",
            f"> **E4 可行性结论**：`LOCA`（{e4_by_class['LOCA']['truncated_valid']} 条）、`LOCAC`（{e4_by_class['LOCAC']['truncated_valid']} 条）、`RI`（{e4_by_class['RI']['truncated_valid']} 条）共 **{e4_counts['truncated_valid']} 条**轨迹在 6 点主窗内真正发生停堆前截断且保留 1–5 个有效采样点，足以支撑 `E4 − E3` 同批配对检验；`RW` 有 {e4_by_class['RW']['window_too_short_0pt']}/100 条在 `102–110 s` 即触发高通量停堆（停堆前采样点为 0），将在 E4 中按协议单独记为 `窗太短` 并保留全量固定窗结果。",
            "",
            "---",
            "",
            "## Stage 2.1.3 — 正常稳态参考源审计与 96 维通道白名单/禁用表冻结",
            "",
            "- **稳态参考源审计结论**：",
            "  1. 上游 `Normal/1.csv` 在 `t = 0.0 s` 意外关闭 `FWIV #4`，**不可用作纯稳态参考**。",
            "  2. 虽 `ATWS/1.csv` 为无扰动 `IC #1` 稳态，但 `RW`/`RI`/`LOCA` 批次在 `t = 0–100 s` 存在轻微批次稳态漂移（如 `RW/RI` 在 `t = 100 s` 时 `PWR = 102.21%`、`PSGA = 66.41 bar`）。",
            "  3. 因此 Stage 2 冻结采用**逐轨迹注入前稳态参考点 `t_pre = anchor − 10 s = 100.0 s`**（严格位于故障生效前，零未来泄漏，且彻底消除跨批次基线漂移），并在 `10–90 s` 训练集稳态段上估计自然波动尺度。",
            f"- **通道白名单与禁用表统计**（96 基础变量 + 4 元数据/非统一列）：",
            f"  - **严格禁用直接泄漏/派生破口量（10 列）**：`{', '.join(sorted(FORBIDDEN_DIRECT_LEAK_AND_DERIVED.keys()))}`。",
            f"  - **严格禁用元数据与非统一列（4 列）**：`TIME`、`WPCS`、`WPMU`、`WPFW`（后三列仅存于 `SLBIC/1..25.csv`）。",
            f"  - **主窗训练集恒定排除（{sum(1 for r in var_rows if r['audit_role']=='excluded_constant_in_train_main_window')} 列）**：严重事故熔融物、未触发喷淋/蓄压等在训练集 6 点主窗内零波动变量。",
            f"  - **冻结纳入白名单常规测点（{len(allowed_vars)} 列）**：覆盖 18 区域中的 **{len(observable_regions)}** 个可观测区域（无活跃常规测点区域：`{', '.join(unobserved_regions) if unobserved_regions else '无'}`），广延量按 PCTRAN Fig. 2 固定几何比例（`1x A` / `2x B` / `3x CORE`）折算单环路。",
            "",
            "| 物理区域 | 纳入白名单测点数 | 白名单测点列表 |",
            "| --- | ---: | --- |",
        ]
    )
    for reg in all_18_regions:
        vlist = allowed_by_region.get(reg, [])
        lines.append(f"| `{reg}` | {len(vlist)} | `{', '.join(vlist)}` |" if vlist else f"| `{reg}` | 0 | *(主窗训练集无活跃常规测点)* |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## Stage 2.1.4 — 尺度下限与越限阈值冻结口径（仅用训练集，抗批次漂移修正 v1.1）",
            "",
            "- **为何放弃跨训练集 `p95` 漂移而采用 `median` 标准差（根因记录）**：实测核查发现，`RW`（100 条）与 `RI`（100 条）仿真批次在注入前 `0–100 s` 存在系统性慢爬坡（`TBLD` 从 `100.00%` 升至 `102.19%`、`PSGA` 降至 `66.41 bar`、`WFWA` 升至 `1947.2 t/h`），合计占训练集 20.3%。原 `p95` 落入该爬坡批次，将热工通道下限虚高 10–180 倍，而 `RM3/RM4/PRB/RHRD` 保持 0 波动下限 `1e-4`，导致 $10^3\\text{–}10^4$ 倍尺度失衡。",
            "- **修正后冻结尺度下限**：`frozen_scale_floor = max(train_pre_std_median, 1e-4 × |train_pre_ref_mean|, 1e-4)`，严格基于 `train` 切分各轨迹注入前 `10–100 s` 样本标准差的中位数计算（抗 20.3% 离群批次污染，**零 dev/test 信息参与**）。在 CIRCA `NSigma`（E1.1）中进一步取 `sigma_c = max(sigma_c_ref_traj, frozen_scale_floor_c)`，既保证 `RW/RI` 自身按各自爬坡标准差防误报，又避免污染其余 7 类工况。",
            "- 通道标准化偏差定义（用于后续 E1.1/E2/E3）：`a_c(t) = |x_c(t)/d_c − mu_{c,ref}| / max(sigma_{c,ref}, frozen_scale_floor_c)`。",
            f"- 预先登记 E2 越限阈值候选网格：`tau ∈ {list(E2_THRESHOLD_GRID)}`（将在 Stage 2.2 中严格仅在 `dev` 集上冻结唯一阈值后再触碰 `test`）。",
            "- 完整逐通道尺度参数已固化至 `data/processed/stage2/channel_scales_stage2_v1.json`。",
            "",
            "---",
            "",
            "## Stage 2.1.5 — 同源组定义、Stage 1 回归集隔离与防泄漏切分冻结",
            "",
            "- **同源组防泄漏规则**：",
            "  - `SGATR/k` 与 `SGBTR/k` → 共享 `sgtr_sev_k`，**严格继承 Stage 1 冻结切分**，其 42 条留出测试轨迹标记为 `stage1_regression_test`。",
            "  - `LOCA/k` 与 `LOCAC/k` → 共享 `loca_sev_k`（同破口尺寸、同目标源区 `RCS_BULK`）。",
            "  - `RW/k` 与 `RI/-k` → 共享 `rod_sev_k`（同棒位扰动幅值、同目标源区 `CORE`）。",
            "  - `SLBIC/k`、`LLB/k`、`LR/k` → 各自按严重度建组，按严重度十分位分层 60% / 20% / 20% 切分，留出测试轨迹标记为 `independent_unseen_test`。",
            "- **防泄漏交集断言**：`train / dev / test` 之间轨迹交集 = **0**，同源组交集 = **0**。",
            "",
            "| 切分 | 同源组数 | 轨迹总数 | 评估角色分布 | 覆盖源区域分布（7 区） |",
            "| --- | ---: | ---: | --- | --- |",
        ]
    )
    for sp in ("train", "dev", "test"):
        sinfo = split_summary["splits"][sp]  # type: ignore[index]
        reg_str = ", ".join(f"{k}:{v}" for k, v in sinfo["by_source_region"].items())
        if sp == "test":
            rc = split_summary["eval_role_counts"]  # type: ignore[index]
            role_str = f"independent_unseen={rc.get('independent_unseen_test', 0)}, stage1_regression={rc.get('stage1_regression_test', 0)}"
        else:
            role_str = sp
        lines.append(f"| `{sp}` | {sinfo['n_groups']} | {sinfo['n_trajectories']} | {role_str} | {reg_str} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## Stage 2.1.6 — Stage 2.1 必交冻结产物与校验状态",
            "",
            "| 产物路径 | 作用 | 状态 |",
            "| --- | --- | :---: |",
            "| `data/processed/stage2/scenario_audit_18classes.csv` | 全库 18 类纳入/单独登记/排除总表 | 已冻结 |",
            "| `data/processed/stage2/sample_manifest_stage2.csv` | 全库 1,217 条轨迹 SHA-256、源区、锚点、停堆状态与切分清单 | 已冻结 |",
            "| `data/processed/stage2/variable_whitelist_stage2.csv` | 96+4 通道白名单、禁用泄漏链与训练集尺度下限审计表 | 已冻结 |",
            "| `data/processed/stage2/split_manifest_stage2_v1.json` | 同源组防泄漏切分清单（跨集交集断言 = 0） | 已冻结 |",
            "| `data/processed/stage2/channel_scales_stage2_v1.json` | 训练集冻结的通道稳态基线、尺度下限与 E2 阈值候选网格 | 已冻结 |",
            "| `outputs/stage2/stage2_1_audit_report.md` | 本审计报告（Stage 2.1.1–2.1.6 基线记录） | 已生成 |",
        ]
    )

    out_md = STAGE2_OUTPUTS_DIR / "stage2_1_audit_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE2_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    STAGE2_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load exact Stage 1 frozen splits for SGATR/SGBTR inheritance
    s1_manifest_path = STAGE1_PROCESSED_DIR / "sample_manifest.csv"
    stage1_split_map: dict[str, str] = {}
    with s1_manifest_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            stage1_split_map[r["trajectory_id"]] = r["split"]

    # Base 96 operational variable order from SGATR/1.csv
    with (RAW_NPPAD_DIR / "Operation_csv_data" / "SGATR" / "1.csv").open("r", encoding="utf-8", newline="") as f:
        hdr97 = next(csv.reader(f))
    base_cols = [c for c in hdr97 if c != "TIME"]
    assert len(base_cols) == 96

    all_records: list[dict[str, object]] = []
    scenario_rows: list[dict[str, object]] = []
    main_win_hashes: dict[str, list[str]] = defaultdict(list)

    op_root = RAW_NPPAD_DIR / "Operation_csv_data"
    txt_root = RAW_NPPAD_DIR / "NPPAD"

    for cls in sorted(SCENARIO_REGISTRY.keys()):
        cfg = SCENARIO_REGISTRY[cls]
        tier = str(cfg["tier"])
        anchor_s = float(cfg["anchor_time_s"]) if cfg["anchor_time_s"] is not None else None
        expected_malf = cfg["expected_malf_id"]

        csv_dir = op_root / cls
        txt_dir = txt_root / cls
        csv_files = sorted(csv_dir.glob("*.csv"), key=lambda p: int(p.stem))

        n_incl = 0
        n_excl = 0
        n_extra_cols = 0

        for csv_path in csv_files:
            sev = int(csv_path.stem)
            txt_path = txt_dir / f"{sev}Transient Report.txt"
            rep = parse_report(txt_path)
            aud = inspect_trajectory_csv(csv_path, base_cols, anchor_s)
            if int(aud["n_cols"]) != 97:
                n_extra_cols += 1

            traj_id = f"{cls}_{sev:03d}" if sev >= 0 else f"{cls}_m{abs(sev):03d}"
            gid = f"{cfg['group_prefix']}_{abs(sev):03d}"

            reasons: list[str] = []
            if tier != "included_main":
                reasons.append(tier)
            else:
                if expected_malf is not None and rep["malfunction_id"] != expected_malf:
                    reasons.append(f"malf_id={rep['malfunction_id']}!=expected_{expected_malf}")
                if aud["has_nan_or_inf"]:
                    reasons.append("nan_or_inf")
                if aud["dt_values"] != [SAMPLING_DT_S]:
                    reasons.append(f"non_uniform_dt={aud['dt_values']}")
                if not aud["has_pre_sample"]:
                    reasons.append("missing_pre_fault_100s")
                if int(aud["main_window_count"]) < MAIN_WINDOW_POINTS:
                    reasons.append(f"incomplete_main_window_{aud['main_window_count']}pt")

            included_main = len(reasons) == 0
            if included_main:
                n_incl += 1
                main_win_hashes[str(aud["main_window_sha256"])].append(traj_id)
            else:
                n_excl += 1

            e4_status, e4_pts, e4_trunc = classify_e4_scram(
                anchor_s if included_main else None,
                rep["report_scram_time_s"],  # type: ignore[arg-type]
                aud["csv_scram_time_s"],  # type: ignore[arg-type]
            )

            all_records.append(
                {
                    "trajectory_id": traj_id,
                    "upstream_commit": UPSTREAM_COMMIT,
                    "accident_class": cls,
                    "tier": tier,
                    "source_region": cfg["source_region"],
                    "severity_pct": sev,
                    "group_family": cfg["group_prefix"],
                    "group_id": gid,
                    "csv_relpath": csv_path.relative_to(RAW_NPPAD_DIR).as_posix(),
                    "csv_sha256": sha256_file(csv_path),
                    "report_relpath": txt_path.relative_to(RAW_NPPAD_DIR).as_posix() if txt_path.exists() else "",
                    "report_sha256": sha256_file(txt_path) if txt_path.exists() else "",
                    "n_cols_raw": aud["n_cols"],
                    "n_rows": aud["n_rows"],
                    "t_max_s": aud["t_max_s"],
                    "initial_ic": rep["initial_ic"],
                    "malfunction_id": rep["malfunction_id"] if rep["malfunction_id"] is not None else "",
                    "report_command_time_s": rep["report_malf_time_s"] if rep["report_malf_time_s"] is not None else "",
                    "anchor_time_s": anchor_s if anchor_s is not None else "",
                    "pre_fault_ref_time_s": (anchor_s - PRE_FAULT_OFFSET_S) if anchor_s is not None else "",
                    "report_scram_time_s": rep["report_scram_time_s"] if rep["report_scram_time_s"] is not None else "",
                    "csv_scram_time_s": aud["csv_scram_time_s"] if aud["csv_scram_time_s"] is not None else "",
                    "e4_scram_status": e4_status,
                    "e4_pre_scram_points": e4_pts if e4_pts is not None else "",
                    "e4_window_truncated": e4_trunc,
                    "included_stage2_main": included_main,
                    "exclusion_reason": ";".join(reasons),
                    "split": "",
                    "eval_role": "excluded",
                }
            )

        scenario_rows.append(
            {
                "accident_class": cls,
                "tier": tier,
                "source_region": cfg["source_region"],
                "expected_malf_id": expected_malf if expected_malf is not None else "",
                "anchor_time_s": anchor_s if anchor_s is not None else "",
                "n_total": len(csv_files),
                "n_included": n_incl,
                "n_excluded": n_excl,
                "n_100col_files": n_extra_cols,
                "evidence": cfg["evidence"],
            }
        )

    dup_wins = {h: ids for h, ids in main_win_hashes.items() if len(ids) > 1}
    assert not dup_wins, f"Duplicate main windows across included Stage 2 trajectories: {dup_wins}"

    included_records = [r for r in all_records if r["included_stage2_main"]]
    split_summary = assign_stage2_splits(included_records, stage1_split_map)
    scales, var_rows = compute_train_only_channel_scales(included_records, base_cols)

    # E4 summary inside split_manifest
    e4_overall = Counter(str(r["e4_scram_status"]) for r in included_records)
    e4_test = Counter(str(r["e4_scram_status"]) for r in included_records if r["split"] == "test")
    split_summary["e4_scram_audit"] = {
        "overall_included": dict(e4_overall),
        "test_split": dict(e4_test),
        "duplicate_main_windows": len(dup_wins),
    }

    # Write CSV / JSON artifacts
    def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(STAGE2_PROCESSED_DIR / "scenario_audit_18classes.csv", scenario_rows)
    write_csv(STAGE2_PROCESSED_DIR / "sample_manifest_stage2.csv", all_records)
    write_csv(STAGE2_PROCESSED_DIR / "variable_whitelist_stage2.csv", var_rows)

    (STAGE2_PROCESSED_DIR / "split_manifest_stage2_v1.json").write_text(
        json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (STAGE2_PROCESSED_DIR / "channel_scales_stage2_v1.json").write_text(
        json.dumps(
            {
                "protocol_version": STAGE2_PROTOCOL_VERSION,
                "split_scope": "train_only",
                "n_train_trajectories": split_summary["splits"]["train"]["n_trajectories"],
                "pre_fault_reference_rule": "per_trajectory_t_pre = anchor_time_s - 10.0s (100.0s)",
                "e2_threshold_grid": list(E2_THRESHOLD_GRID),
                "channels": scales,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    write_audit_report(scenario_rows, all_records, split_summary, var_rows)

    n_allowed = sum(1 for r in var_rows if r["allowed_in_stage2"])
    print(f"[OK] Stage 2.1 audited {len(all_records)} trajectories across 18 classes.")
    print(f"[OK] Included in Stage 2 main: {len(included_records)} trajectories (9 classes -> 7 source regions), 0 duplicate windows.")
    for sp in ("train", "dev", "test"):
        c = split_summary["splits"][sp]
        print(f"     split={sp:5s}: groups={c['n_groups']:3d}, trajs={c['n_trajectories']:3d} | regions={c['by_source_region']}")
    print(f"[OK] Test eval roles: {split_summary['eval_role_counts']}")
    print(f"[OK] E4 scram audit (overall): {dict(e4_overall)}")
    print(f"[OK] E4 scram audit (test)   : {dict(e4_test)}")
    print(f"[OK] Variable whitelist: {n_allowed} allowed ordinary active channels, 10 direct/derived leak forbidden, 4 meta/extra forbidden.")


if __name__ == "__main__":
    main()
