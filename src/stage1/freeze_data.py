"""Step 1-3 of Stage 1: Freeze sample manifest, variable audit, graph spec, and splits.

Generates immutable, checksummed audit files under data/processed/stage1/:
  - sample_manifest.csv
  - variable_audit.csv
  - split_manifest_v1.json
  - graph_spec_v1.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from config import (
    ANCHOR_TIME_S,
    EARLY_WINDOW_POINTS,
    FORBIDDEN_DIRECT_LEAK,
    FORBIDDEN_META_FIELDS,
    GRAPH_NODES,
    GRAPH_SLOTS,
    GRAPH_SPEC_VERSION,
    INJECTION_DELAY_S,
    INJECTION_RAMP_S,
    MAIN_WINDOW_POINTS,
    NODE_CHANNEL_MAP,
    PHYSICAL_EDGES,
    PROCESSED_DIR,
    PROTOCOL_VERSION,
    RANDOM_SEED,
    RAW_NPPAD_DIR,
    REPORT_COMMAND_TIME_S,
    SAMPLING_DT_S,
    SPLIT_VERSION,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    VARIABLE_META,
    WHITELIST_CORE_PAIRS,
    WHITELIST_EXTENDED_PAIRS,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_transient_report(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8", errors="replace")
    ic_match = re.search(r"Reset to IC #(\d+)", text)
    malf_match = re.search(
        r"([0-9]+\.[0-9]+)\s+sec,\s+Malfunction\s+#\s*(\d+)\s+Fraction\s*=\s*([0-9]+\.[0-9]+)\s*%",
        text,
    )
    scram_match = re.search(r"([0-9]+\.[0-9]+)\s+sec,\s+Reactor Scram", text)
    return {
        "initial_ic": f"IC #{ic_match.group(1)}" if ic_match else "UNKNOWN",
        "report_malf_time_s": float(malf_match.group(1)) if malf_match else None,
        "malfunction_id": int(malf_match.group(2)) if malf_match else None,
        "report_fraction_pct": float(malf_match.group(3)) if malf_match else None,
        "scram_time_s": float(scram_match.group(1)) if scram_match else None,
    }


def audit_csv_trajectory(csv_path: Path) -> dict[str, object]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx_time = header.index("TIME")
        idx_wtra = header.index("WTRA")
        idx_wtrb = header.index("WTRB")

        row_count = 0
        times: list[float] = []
        first_wtra_s: float | None = None
        first_wtrb_s: float | None = None
        max_wtra = 0.0
        max_wtrb = 0.0
        has_nan_or_inf = False
        pre_window_hash = hashlib.sha256()
        main_window_hash = hashlib.sha256()

        for row in reader:
            if not row:
                continue
            row_count += 1
            t = float(row[idx_time])
            times.append(t)
            for cell in row:
                val = float(cell)
                if math.isnan(val) or math.isinf(val):
                    has_nan_or_inf = True
            va = float(row[idx_wtra])
            vb = float(row[idx_wtrb])
            if va > max_wtra:
                max_wtra = va
            if vb > max_wtrb:
                max_wtrb = vb
            if first_wtra_s is None and va > 0.0:
                first_wtra_s = t
            if first_wtrb_s is None and vb > 0.0:
                first_wtrb_s = t
            if t <= INJECTION_DELAY_S:
                pre_window_hash.update((",".join(row) + "\n").encode("utf-8"))
            if ANCHOR_TIME_S <= t <= ANCHOR_TIME_S + (MAIN_WINDOW_POINTS - 1) * SAMPLING_DT_S:
                main_window_hash.update((",".join(row) + "\n").encode("utf-8"))

    dts = {round(times[i + 1] - times[i], 6) for i in range(len(times) - 1)}
    anchor_idx = times.index(ANCHOR_TIME_S) if ANCHOR_TIME_S in times else -1
    has_full_main_window = (
        anchor_idx >= 0 and (anchor_idx + MAIN_WINDOW_POINTS) <= len(times)
    )
    return {
        "header": header,
        "n_cols": len(header),
        "n_rows": row_count,
        "t_min_s": times[0] if times else None,
        "t_max_s": times[-1] if times else None,
        "dt_values": sorted(dts),
        "first_wtra_s": first_wtra_s,
        "first_wtrb_s": first_wtrb_s,
        "max_wtra": max_wtra,
        "max_wtrb": max_wtrb,
        "has_nan_or_inf": has_nan_or_inf,
        "has_full_main_window": has_full_main_window,
        "pre_window_sha256": pre_window_hash.hexdigest(),
        "main_window_sha256": main_window_hash.hexdigest(),
    }


def assign_stratified_group_splits(
    records: list[dict[str, object]],
) -> tuple[dict[str, str], dict[str, object]]:
    """Assign train / val / test splits strictly at the severity-group level.

    Every paired severity (sev_001..sev_100, containing SGATR/k and SGBTR/k) is kept
    intact inside one split. Groups are stratified into 10 severity deciles so
    train (60%), val (20%), and test (20%) each span the full 1%-100% range.
    Unpaired high-severity SGBTR-only groups (sev_101..sev_110) are stratified
    similarly (6 train, 2 val, 2 test) and flagged for sensitivity checks.
    """
    rng = random.Random(RANDOM_SEED)
    group_to_split: dict[str, str] = {}

    # Paired severity groups 1..100 -> 10 deciles of 10 groups each: 6 train / 2 val / 2 test
    for decile in range(10):
        lo = decile * 10 + 1
        hi = lo + 10
        gids = [f"sev_{k:03d}" for k in range(lo, hi)]
        rng.shuffle(gids)
        for gid in gids[:6]:
            group_to_split[gid] = "train"
        for gid in gids[6:8]:
            group_to_split[gid] = "val"
        for gid in gids[8:10]:
            group_to_split[gid] = "test"

    # Unpaired SGBTR-only high-severity groups 101..110 -> 6 train / 2 val / 2 test
    extra_gids = [f"sev_{k:03d}" for k in range(101, 111)]
    rng.shuffle(extra_gids)
    for gid in extra_gids[:6]:
        group_to_split[gid] = "train"
    for gid in extra_gids[6:8]:
        group_to_split[gid] = "val"
    for gid in extra_gids[8:10]:
        group_to_split[gid] = "test"

    # Attach splits and assert zero leakage
    split_trajs: dict[str, set[str]] = defaultdict(set)
    split_groups: dict[str, set[str]] = defaultdict(set)
    split_side_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"SG-A": 0, "SG-B": 0})
    for rec in records:
        gid = str(rec["group_id"])
        sp = group_to_split[gid]
        rec["split"] = sp
        split_trajs[sp].add(str(rec["trajectory_id"]))
        split_groups[sp].add(gid)
        split_side_counts[sp][str(rec["true_side"])] += 1

    # Strict disjointness assertions (Acceptance Criterion #3)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert split_trajs[a].isdisjoint(split_trajs[b]), f"Trajectory overlap {a}/{b}"
        assert split_groups[a].isdisjoint(split_groups[b]), f"Group overlap {a}/{b}"

    summary = {
        "split_version": SPLIT_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "random_seed": RANDOM_SEED,
        "grouping_rule": "paired_severity_group (SGATR/k and SGBTR/k share sev_k; kept intact in same split)",
        "stratification_rule": "10 severity deciles for sev_001..sev_100 (6/2/2 per decile) + sev_101..sev_110 (6/2/2)",
        "historical_debug_trajectories": [],
        "overlap_audit": {
            "train_val_traj_overlap": 0,
            "train_test_traj_overlap": 0,
            "val_test_traj_overlap": 0,
            "train_val_group_overlap": 0,
            "train_test_group_overlap": 0,
            "val_test_group_overlap": 0,
        },
        "counts": {
            sp: {
                "n_groups": len(split_groups[sp]),
                "n_trajectories": len(split_trajs[sp]),
                "SG-A": split_side_counts[sp]["SG-A"],
                "SG-B": split_side_counts[sp]["SG-B"],
                "groups": sorted(split_groups[sp]),
            }
            for sp in ("train", "val", "test")
        },
    }
    return group_to_split, summary


def build_variable_audit(header: list[str], sample_csvs: list[Path]) -> list[dict[str, object]]:
    """Audit all 97 CSV columns across all 210 trajectories in the 6-pt main window."""
    col_min = {c: math.inf for c in header}
    col_max = {c: -math.inf for c in header}

    for csv_path in sample_csvs:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            hdr = next(reader)
            assert hdr == header
            idx_t = hdr.index("TIME")
            for row in reader:
                if not row:
                    continue
                t = float(row[idx_t])
                if ANCHOR_TIME_S <= t <= ANCHOR_TIME_S + (MAIN_WINDOW_POINTS - 1) * SAMPLING_DT_S:
                    for c, cell in zip(hdr, row):
                        v = float(cell)
                        if v < col_min[c]:
                            col_min[c] = v
                        if v > col_max[c]:
                            col_max[c] = v

    core_cols = {c for a, b, *_ in WHITELIST_CORE_PAIRS for c in (a, b)}
    ext_cols = {c for a, b, *_ in WHITELIST_EXTENDED_PAIRS for c in (a, b)}
    rows: list[dict[str, object]] = []
    for idx, col in enumerate(header, start=1):
        region, unit, desc = VARIABLE_META.get(col, ("UNKNOWN", "UNKNOWN", ""))
        span = col_max[col] - col_min[col]
        varies_in_main_window = span > 1e-12
        loop_scale = NODE_CHANNEL_MAP[col][2] if col in NODE_CHANNEL_MAP else 1.0
        graph_node = NODE_CHANNEL_MAP[col][0] if col in NODE_CHANNEL_MAP else ""
        graph_slot = NODE_CHANNEL_MAP[col][1] if col in NODE_CHANNEL_MAP else ""

        if col in FORBIDDEN_DIRECT_LEAK:
            role = "forbidden_direct_leak"
            allowed = False
        elif col in FORBIDDEN_META_FIELDS:
            role = "forbidden_meta"
            allowed = False
        elif col in core_cols:
            role = "whitelist_core"
            allowed = True
        elif col in ext_cols:
            role = "whitelist_extended_paired"
            allowed = True
        elif col in NODE_CHANNEL_MAP:
            role = "whitelist_graph_shared_context"
            allowed = True
        elif not varies_in_main_window:
            role = "excluded_constant_in_window"
            allowed = False
        else:
            role = "excluded_shared_unmapped"
            allowed = False

        rows.append(
            {
                "col_index": idx,
                "column": col,
                "physical_region": region,
                "unit": unit,
                "description": desc,
                "loop_scale_divisor": loop_scale,
                "main_window_min": round(col_min[col], 6),
                "main_window_max": round(col_max[col], 6),
                "varies_in_main_window": varies_in_main_window,
                "audit_role": role,
                "allowed_in_model": allowed,
                "graph_node": graph_node,
                "graph_slot": graph_slot,
            }
        )
    return rows


def build_graph_spec() -> dict[str, object]:
    n = len(GRAPH_NODES)
    node_idx = {name: i for i, name in enumerate(GRAPH_NODES)}

    adj_self = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    adj_phys = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    for u, v, _ in PHYSICAL_EDGES:
        iu, iv = node_idx[u], node_idx[v]
        adj_phys[iu][iv] = 1
        adj_phys[iv][iu] = 1

    return {
        "graph_spec_version": GRAPH_SPEC_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "provenance": [
            "Qi et al. (2022) Scientific Data 9:766, Fig. 2 (PCTRAN PWR 3-Loop Main Interface) & Fig. 4 (RCS/SG Model)",
            "Cross-checked against Zhang et al. (2026) RESS 267:111802 and Sun et al. (2026) Applied Sciences 16(12):5930",
        ],
        "candidate_nodes": ["SG_A", "SG_B"],
        "nodes": list(GRAPH_NODES),
        "slots": list(GRAPH_SLOTS),
        "node_channel_map": {
            ch: {"node": nd, "slot": sl, "scale_divisor": sc}
            for ch, (nd, sl, sc) in NODE_CHANNEL_MAP.items()
        },
        "physical_edges": [
            {"source": u, "target": v, "relation": rel, "direction": "undirected"}
            for u, v, rel in PHYSICAL_EDGES
        ],
        "adjacency_self_loop": adj_self,
        "adjacency_physical_with_self_loop": adj_phys,
        "forbidden_channels_present": sorted(
            set(NODE_CHANNEL_MAP.keys()) & (FORBIDDEN_DIRECT_LEAK | FORBIDDEN_META_FIELDS)
        ),
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    headers_seen: set[tuple[str, ...]] = set()
    csv_hashes: dict[str, list[str]] = defaultdict(list)
    window_hashes: dict[str, list[str]] = defaultdict(list)
    pre_hashes: set[str] = set()
    all_csv_paths: list[Path] = []

    for cls, side, expected_malf in [("SGATR", "SG-A", 10), ("SGBTR", "SG-B", 11)]:
        csv_dir = RAW_NPPAD_DIR / "Operation_csv_data" / cls
        txt_dir = RAW_NPPAD_DIR / "NPPAD" / cls
        csv_files = sorted(csv_dir.glob("*.csv"), key=lambda p: int(p.stem))

        for csv_path in csv_files:
            sev = int(csv_path.stem)
            txt_path = txt_dir / f"{sev}Transient Report.txt"
            assert txt_path.exists(), f"Missing report for {csv_path}"

            all_csv_paths.append(csv_path)
            rep = parse_transient_report(txt_path)
            aud = audit_csv_trajectory(csv_path)
            headers_seen.add(tuple(aud["header"]))

            csv_sha = sha256_file(csv_path)
            txt_sha = sha256_file(txt_path)
            traj_id = f"{cls}_{sev:03d}"
            csv_hashes[csv_sha].append(traj_id)
            window_hashes[str(aud["main_window_sha256"])].append(traj_id)
            pre_hashes.add(str(aud["pre_window_sha256"]))

            # Consistency checks for inclusion
            reasons: list[str] = []
            if rep["malfunction_id"] != expected_malf:
                reasons.append(f"malfunction_id={rep['malfunction_id']}!=expected_{expected_malf}")
            if side == "SG-A" and (aud["first_wtra_s"] != ANCHOR_TIME_S or aud["first_wtrb_s"] is not None):
                reasons.append(f"wtr_mismatch_A({aud['first_wtra_s']},{aud['first_wtrb_s']})")
            if side == "SG-B" and (aud["first_wtrb_s"] != ANCHOR_TIME_S or aud["first_wtra_s"] is not None):
                reasons.append(f"wtr_mismatch_B({aud['first_wtra_s']},{aud['first_wtrb_s']})")
            if aud["has_nan_or_inf"]:
                reasons.append("nan_or_inf")
            if aud["dt_values"] != [SAMPLING_DT_S]:
                reasons.append(f"non_uniform_dt={aud['dt_values']}")
            if not aud["has_full_main_window"]:
                reasons.append("incomplete_main_window")

            included = len(reasons) == 0
            records.append(
                {
                    "trajectory_id": traj_id,
                    "upstream_commit": UPSTREAM_COMMIT,
                    "csv_relpath": csv_path.relative_to(RAW_NPPAD_DIR).as_posix(),
                    "csv_sha256": csv_sha,
                    "report_relpath": txt_path.relative_to(RAW_NPPAD_DIR).as_posix(),
                    "report_sha256": txt_sha,
                    "accident_folder": cls,
                    "true_side": side,
                    "label_evidence": f"folder={cls};Malfunction#{rep['malfunction_id']};offline_wtr_anchor={ANCHOR_TIME_S}s",
                    "severity_pct": sev,
                    "group_id": f"sev_{sev:03d}",
                    "is_paired_severity": sev <= 100,
                    "initial_condition": f"{rep['initial_ic']} (100% power)",
                    "report_command_time_s": rep["report_malf_time_s"],
                    "configured_delay_s": INJECTION_DELAY_S,
                    "configured_ramp_s": INJECTION_RAMP_S,
                    "first_wtra_nonzero_s": aud["first_wtra_s"] if aud["first_wtra_s"] is not None else "",
                    "first_wtrb_nonzero_s": aud["first_wtrb_s"] if aud["first_wtrb_s"] is not None else "",
                    "window_anchor_s": ANCHOR_TIME_S,
                    "time_anchor_status": "verified_delay100s_anchor110s" if included else "unresolved",
                    "scram_time_s": rep["scram_time_s"] if rep["scram_time_s"] is not None else "",
                    "n_rows": aud["n_rows"],
                    "t_max_s": aud["t_max_s"],
                    "included": included,
                    "exclusion_reason": ";".join(reasons),
                    "split": "",
                }
            )

    assert len(headers_seen) == 1, f"Inconsistent CSV headers: {len(headers_seen)}"
    header = list(next(iter(headers_seen)))

    dup_csv = {h: ids for h, ids in csv_hashes.items() if len(ids) > 1}
    dup_win = {h: ids for h, ids in window_hashes.items() if len(ids) > 1}
    assert not dup_csv, f"Duplicate full CSVs found: {dup_csv}"
    assert not dup_win, f"Duplicate main windows found: {dup_win}"

    included_records = [r for r in records if r["included"]]
    assert len(included_records) == 210, f"Unexpected included count: {len(included_records)}"

    _, split_summary = assign_stratified_group_splits(included_records)

    # Write sample_manifest.csv
    manifest_path = PROCESSED_DIR / "sample_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Write variable_audit.csv
    var_rows = build_variable_audit(header, all_csv_paths)
    var_path = PROCESSED_DIR / "variable_audit.csv"
    with var_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(var_rows[0].keys()))
        writer.writeheader()
        writer.writerows(var_rows)

    # Write split_manifest_v1.json
    split_summary["duplicate_audit"] = {
        "duplicate_full_csv_groups": len(dup_csv),
        "duplicate_main_window_groups": len(dup_win),
        "unique_pre_injection_0_100s_hashes": len(pre_hashes),
    }
    split_summary["time_alignment_evidence"] = {
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "script_provenance": "Simulator Run Script/Accident run script.Q (Delay Time=100s, Ramp Time=10s)",
        "report_command_time_s": REPORT_COMMAND_TIME_S,
        "anchor_time_s": ANCHOR_TIME_S,
        "main_window_times_s": [ANCHOR_TIME_S + i * SAMPLING_DT_S for i in range(MAIN_WINDOW_POINTS)],
        "early_window_times_s": [ANCHOR_TIME_S + i * SAMPLING_DT_S for i in range(EARLY_WINDOW_POINTS)],
        "unresolved_trajectories": 0,
    }
    split_path = PROCESSED_DIR / "split_manifest_v1.json"
    split_path.write_text(json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write graph_spec_v1.json
    graph_spec = build_graph_spec()
    assert graph_spec["forbidden_channels_present"] == []
    graph_path = PROCESSED_DIR / "graph_spec_v1.json"
    graph_path.write_text(json.dumps(graph_spec, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Frozen {len(records)} trajectories ({len(included_records)} included, 0 excluded).")
    print(f"[OK] Unique 0-100s pre-injection steady-state hashes across all 210 runs: {len(pre_hashes)}")
    print(f"[OK] Duplicate full CSVs: {len(dup_csv)}, duplicate main windows: {len(dup_win)}")
    for sp in ("train", "val", "test"):
        c = split_summary["counts"][sp]
        print(f"     split={sp:5s}: groups={c['n_groups']:2d}, trajs={c['n_trajectories']:3d} (SG-A={c['SG-A']:2d}, SG-B={c['SG-B']:2d})")
    n_allowed = sum(1 for r in var_rows if r["allowed_in_model"])
    n_forbidden = sum(1 for r in var_rows if str(r["audit_role"]).startswith("forbidden"))
    print(f"[OK] Variable audit: 97 total, {n_allowed} allowed in models, {n_forbidden} explicitly forbidden (0 leaked).")


if __name__ == "__main__":
    main()
