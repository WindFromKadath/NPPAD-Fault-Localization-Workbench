"""Replay the frozen Stage 5 closeout for the 12-class static cohort."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

FULL_SPLIT_COUNTS = {"train": 593, "dev": 200, "test": 198, "singleton": 2}

WORKBENCH = Path(__file__).resolve().parents[2]
ARCHIVED = {
    "no_graph": "B0_no_graph_no_r4",
    "a7_600s": "B2_a7_9cls_600s_no_r4",
    "a7_600s_r4": "F2b_a7_9cls_600s_plus_r4",
}
COMPARE_FIELDS = ("top1_var", "top3_vars", "rank_set", "rank_strict",
                  "hit1_strict", "hit3_strict", "hit1_set", "edges_fired")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_archives(root: Path, offline: dict, n_main: int) -> dict:
    matched = {}
    for arm, filename in ARCHIVED.items():
        path = root / f"outputs/stage4_extra_flb/predictions/{filename}_test198_6pt.csv"
        expected = {row["trajectory_id"]: row for row in read_csv(path)}
        actual = offline[arm][:n_main]
        if set(expected) != {row["trajectory_id"] for row in actual} or len(expected) != n_main:
            raise ValueError(f"Archived trajectory IDs differ for {arm}")
        for p in actual:
            peer = expected[p["trajectory_id"]]
            if any(str(p[key]) != peer[key] for key in COMPARE_FIELDS):
                raise ValueError(f"Archived prediction differs for {arm}: {p['trajectory_id']}")
        matched[arm] = len(actual)
    return matched


def event_times(row: dict) -> tuple[float, float | None, float | None]:
    # Stage 2 froze a 100 s delay for these static faults. TT applies its trip immediately.
    delay = 0.0 if row["accident_class"] == "TT" else 100.0
    command = float(row["report_command_time_s"])
    return command + delay, optional_float(row["report_scram_time_s"]), optional_float(row["csv_scram_time_s"])


def optional_float(value: str) -> float | None:
    return float(value) if value else None


def first_breach(cache: dict, variable: str, times: list[float]) -> tuple[float | None, float | None]:
    index = cache["onset_step"][variable]
    if index >= len(times):
        return None, None
    return times[index], round(cache["z_sgn"][variable][index], 4)


def evidence(item: dict, pred: dict, arm: str, truth: dict, regions: dict,
             metadata: dict, trace_times: list[float], result: dict, marker: str, spec) -> dict:
    anchor = float(item["sample"]["anchor_time_s"])
    prefault_n = sum(10.0 - 1e-6 <= time <= anchor - 10.0 + 1e-6 for time in trace_times)
    window = [time for time in trace_times if time >= anchor - 1e-6][:spec.rank_window_points]
    if len(window) != spec.rank_window_points or any(
        not math.isclose(b - a, spec.sample_period_s, abs_tol=1e-6) for a, b in zip(window, window[1:])
    ):
        raise ValueError(f"Unexpected archived diagnostic window: {pred['trajectory_id']}")
    target = truth["strict_single_var"]
    target_time, target_z = first_breach(item, target, window)
    top1 = pred["top1_var"]
    top1_time, top1_z = first_breach(item, top1, window)
    online = result["first_alarm"]
    osc = online.get("arms", {}).get(arm, {})
    onset, scram, csv_scram = event_times(metadata)
    online_state = online["state"]
    if online.get("anchor_s", math.inf) <= onset:
        online_state = "pre_fault_alarm"
    elif online.get("confirmed_s", math.inf) - onset <= spec.alarm_deadline_s:
        if online_state == "ranked":
            online_state = "timely_hit" if osc["hit1_strict"] else "timely_wrong_root"
    elif online.get("confirmed_s") is not None:
        online_state = "late_alarm"
    r4 = marker in pred["edges_fired"].split("|")
    if pred["hit1_strict"]:
        offline_status = "hit_with_r4" if r4 else "hit"
    elif prefault_n < 2:
        offline_status = "needs_train_reference"
    elif scram is not None and scram <= anchor:
        offline_status = "first_window_after_scram"
    elif target_time is None:
        offline_status = "target_below_threshold"
    else:
        offline_status = "different_top1"
    return {
        "trace_id": pred["trajectory_id"], "group_id": pred["group_id"],
        "accident_class": pred["accident_class"], "arm": arm,
        "source_region": truth["source_region"], "strict_target": target,
        "root_set": "|".join(truth["root_var_set"]),
        "effective_fault_onset_s": onset, "report_scram_s": scram, "csv_scram_s": csv_scram,
        "offline_anchor_s": anchor, "offline_window_end_s": window[-1],
        "reference_mode": "train533_steady_fallback" if prefault_n < 2 else "trajectory_prefault",
        "reference_points": prefault_n,
        "strict_target_breach_s": target_time, "strict_target_signed_sigma": target_z,
        "offline_top1": top1, "offline_top1_region": regions[top1], "offline_top3": pred["top3_vars"],
        "offline_top1_breach_s": top1_time, "offline_top1_signed_sigma": top1_z,
        "offline_rank_strict_reported": pred["rank_strict"],
        "offline_rank_set_reported": pred["rank_set"],
        "offline_strict_hit1": pred["hit1_strict"], "offline_strict_hit3": pred["hit3_strict"],
        "offline_set_hit1": pred["hit1_set"], "offline_region_hit1": regions[top1] == truth["source_region"],
        "offline_fired_edges_excerpt": pred["edges_fired"], "offline_r4": r4,
        "offline_outcome": offline_status,
        "first_online_alarm_anchor_s": online.get("anchor_s"), "first_online_confirmed_s": online.get("confirmed_s"),
        "first_online_rank_available_s": online.get("rank_available_s"),
        "first_online_top1": osc.get("top1_var"), "first_online_top3": osc.get("top3_vars"),
        "first_online_outcome": online_state,
    }


def aggregate(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["accident_class"], row["arm"])].append(row)
    out = {}
    for (accident, arm), group in sorted(groups.items()):
        wrong = [p for p in group if not p["offline_strict_hit1"]]
        out.setdefault(accident, {})[arm] = {
            "n": len(group),
            "strict_hit1": sum(p["offline_strict_hit1"] for p in group),
            "strict_hit3": sum(p["offline_strict_hit3"] for p in group),
            "root_set_hit1": sum(p["offline_set_hit1"] for p in group),
            "source_region_hit1": sum(p["offline_region_hit1"] for p in group),
            "r4_triggers": sum(p["offline_r4"] for p in group),
            "wrong_top1": dict(sorted(Counter(p["offline_top1"] for p in wrong).items())),
            "online_timely_hit1": sum(p["first_online_outcome"] == "timely_hit" for p in group),
            "online_first_alarm_outcomes": dict(sorted(Counter(p["first_online_outcome"] for p in group).items())),
        }
    return out


def summarize_r4_non_flb(traces: list[dict]) -> dict:
    non_flb = [t for t in traces if t["fault_code"] != "FLB"]
    rankable = [(t, a) for t in non_flb for a in t["alarms"] if a["ranked"]]
    stats = {}
    for arm in ("no_graph_r4", "a7_600s_r4"):
        triggered = [(t, a) for t, a in rankable if a[arm] is True]
        affected = {t["trace_id"]: t["fault_code"] for t, _ in triggered}
        delta = [a["anchor_s"] - t["onset_s"] for t, a in triggered]
        stats[arm] = {
            "non_flb_trajectories": len(non_flb),
            "rankable_windows": len(rankable),
            "triggered_windows": len(triggered),
            "triggered_trajectories": len(affected),
            "triggered_trajectories_per_class": dict(sorted(Counter(affected.values()).items())),
            "first_alarm_triggers": sum(
                bool(t["first_alarm"].get("arms", {}).get(arm, {}).get("r4_triggered")) for t in non_flb
            ),
            "first_trigger_offset_s": min(delta, default=None),
            "last_trigger_offset_s": max(delta, default=None),
        }
    return stats


def full_cohort_metrics(rows: list[dict]) -> list[dict]:
    cohorts = {
        "all12": rows,
        "shared11": [row for row in rows if row["accident_class"] != "SLBIC"],
        "main10": [row for row in rows if row["split"] != "singleton"],
        "shared9": [row for row in rows if row["split"] != "singleton" and row["accident_class"] != "SLBIC"],
    }
    result = []
    for cohort, selection in cohorts.items():
        groups = defaultdict(list)
        for row in selection:
            for split, accident_class in (
                ("all", "ALL"), (row["split"], "ALL"),
                ("all", row["accident_class"]), (row["split"], row["accident_class"]),
            ):
                groups[(split, accident_class, row["arm"])].append(row)
        for (split, accident_class, arm), group in sorted(groups.items()):
            n = len(group)
            # The frozen R4 fallback can approximate deep ranks after promotion.
            approximate = sum(row["offline_r4"] and row["offline_rank_strict_reported"] > 3 for row in group)
            result.append({
                "cohort": cohort, "split": split, "accident_class": accident_class, "arm": arm, "n": n,
                "strict_hit1": sum(row["offline_strict_hit1"] for row in group),
                "strict_hit3": sum(row["offline_strict_hit3"] for row in group),
                "root_set_hit1": sum(row["offline_set_hit1"] for row in group),
                "source_region_hit1": sum(row["offline_region_hit1"] for row in group),
                "offline_mrr_strict": None if approximate else round(
                    math.fsum(1 / row["offline_rank_strict_reported"] for row in group) / n, 6
                ),
                "mrr_omitted_approximate_ranks": approximate,
                "online_timely_hit1": sum(row["first_online_outcome"] == "timely_hit" for row in group),
            })
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbench", type=Path, default=WORKBENCH)
    parser.add_argument("--cohort", choices=("test", "full"), default="test",
                        help="Replay the archived test subset or all static train/dev/test trajectories.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    full = args.cohort == "full"
    default_dir = "closeout-full" if full else "closeout"
    if args.out is None:
        args.out = Path("outputs/stage5") / default_dir
    root = args.workbench.resolve()
    for source in ("src/stage4", "src/stage5"):
        sys.path.insert(0, str(root / source))
    from run_generalization import (
        ANONYMOUS, ARMS, GRAPH_KEY, R4_MARKER, Spec, Trace, digest, evaluate, read_checked, read_json, read_rows,
    )
    from run_extra_flb_10class import build_flb_60_20_20_split, rank_with_ve5_lagcap_plus_r4
    from run_s4_4_error_and_alignment_audit import (
        load_special_scenarios, load_v2reg_86, preextract_special_with_fallback,
    )
    from s4_ranker import load_split_samples, load_stage4_scales_and_truth, preextract_window_cache

    spec_file = root / "src/stage5/protocol.json"
    frozen = read_json(spec_file)
    for relative, sha in frozen["normalized_sha256"].items():
        if digest((root / relative).read_bytes().replace(b"\r\n", b"\n")) != sha:
            raise ValueError(f"Frozen Stage 5 input changed: {relative}")
    spec = Spec(**{name: frozen[name] for name in Spec.__dataclass_fields__})
    regions = load_v2reg_86()
    variables, _, scales, truths = load_stage4_scales_and_truth()
    truths["FLB"] = {**truths["FLB"], "source_region": "FW_B"}
    if set(variables) != set(regions) or any(regions[t["strict_single_var"]] != t["source_region"] for t in truths.values()):
        raise ValueError("Frozen truth is inconsistent with the measurement registry")
    proc = root / "data/processed"
    raw = root / "data/raw/NPPAD"
    gates = read_json(proc / "stage4/s4_2_frozen_graphs.json")
    edges = [tuple(pair) for pair in gates["frozen_graphs_600s"][GRAPH_KEY]["directed_edges"]]
    flb_train, flb_dev, flb_test, split_map = build_flb_60_20_20_split()
    if split_map != read_json(proc / "stage4_extra_flb/flb_10class_split_v1.json")["flb_split_map"]:
        raise ValueError("The historical FLB split differs from the frozen manifest")
    cohorts = {"test": load_split_samples("test") + flb_test}
    if full:
        cohorts["train"] = load_split_samples("train") + flb_train
        cohorts["dev"] = load_split_samples("dev") + flb_dev
    ordinary = [sample for cohort in cohorts.values() for sample in cohort]
    specials = load_special_scenarios()
    singletons = specials["LOF"] + specials["TT"]
    cohorts["singleton"] = singletons
    samples = ordinary + singletons
    by_split = {split: len(cohort) for split, cohort in cohorts.items()}
    split_by_id = {sample["trajectory_id"]: split for split, cohort in cohorts.items() for sample in cohort}
    expected = {split: FULL_SPLIT_COUNTS[split] for split in cohorts}
    if by_split != expected or len(split_by_id) != len(samples):
        raise ValueError(f"Unexpected trajectory counts or duplicates: {by_split}")
    row_by_id = {r["trajectory_id"]: r for r in read_csv(proc / "stage2/sample_manifest_stage2.csv")}
    cache = preextract_window_cache(ordinary, variables, scales, spec.rank_window_points)
    baseline = read_json(proc / "stage4/train533_baseline_var86.json")["variables"]
    cache += preextract_special_with_fallback(singletons, variables, scales, baseline, spec.rank_window_points)

    offline = {}
    anonymous = [{**item, "sample": {**item["sample"], "accident_class": "unlabeled", "source_region": ""}}
                 for item in cache]
    ranker = rank_with_ve5_lagcap_plus_r4
    for arm, (graph, r4) in ARMS.items():
        flags = {"use_graph": graph, "use_priors": True, "tau": spec.sigma_threshold,
                 "use_r4_cont_conservation": r4}
        offline[arm], _ = ranker(cache, variables, truths, edges, **flags)
        blinded, _ = ranker(anonymous, variables, ANONYMOUS, edges, **flags)
        for p, q in zip(offline[arm], blinded, strict=True):
            if any(p[key] != q[key] for key in ("top1_var", "top3_vars", "edges_fired")):
                raise ValueError(f"Labels changed the ranking of {p['trajectory_id']}")
    matched = verify_archives(root, offline, by_split["test"])
    special_archive = read_json(root / "outputs/stage4/s4_4_results.json")["special_scenarios_86var"]
    for index, case in enumerate(("LOF", "TT"), start=len(ordinary)):
        for arm, original in (("no_graph", "A0_no_graph"), ("a7_600s", "A7_600s")):
            expected = special_archive[case][original]
            if any(offline[arm][index][key] != value for key, value in expected.items()):
                raise ValueError(f"Archived singleton differs for {case}: {arm}")
    print(f"Offline archive checked: {matched}, plus LOF and TT.", flush=True)

    online, rows = [], []
    by_id = {item["sample"]["trajectory_id"]: item for item in cache}
    for i, sample in enumerate(samples):
        trace_id = sample["trajectory_id"]
        metadata = row_by_id[trace_id]
        content = read_checked(raw / metadata["csv_relpath"], metadata["csv_sha256"])
        read_checked(raw / metadata["report_relpath"], metadata["report_sha256"])
        times, values = read_rows(content, variables)
        onset, _, _ = event_times(metadata)
        trace = Trace(trace_id, sample["group_id"], sample["accident_class"], onset, times, values)
        record = evaluate(trace, variables, scales, truths, spec, edges, ranker)
        scope = {"split": split_by_id[trace_id]} if full else {}
        online.append({**scope, **record})
        for arm in ARMS:
            row = evidence(by_id[trace_id], offline[arm][i], arm, truths[trace.fault_code], regions,
                           metadata, times, record, R4_MARKER, spec)
            rows.append({**scope, **row})
        if (i + 1) % (100 if full else 50) == 0:
            print(f"Static online replay: {i + 1}/{len(samples)}", flush=True)

    cohort_counts = {r["accident_class"]: int(r["n_total"])
                     for r in read_csv(proc / "stage2/scenario_audit_18classes.csv")
                     if r["accident_class"] in truths}
    main_rows = [p for p in rows if p["accident_class"] not in ("LOF", "TT")]
    result = {
        "protocol": "s5-static-full-v1" if full else "s5-static-closeout-v1",
        "evidence_scope": "historical_replay",
        "source_protocol": frozen["protocol"],
        "stage5_frozen_spec_sha256": digest(spec_file.read_bytes().replace(b"\r\n", b"\n")),
        "archive_rows_verified": matched,
        "singleton_archive_verified": ["LOF", "TT"],
        "historical_test_trajectories": by_split["test"],
        "historical_singleton_trajectories": len(singletons),
        "archived_raw_counts": cohort_counts,
        "main_totals": {
            arm: {k: sum(p[k] for p in main_rows if p["arm"] == arm)
                  for k in ("offline_strict_hit1", "offline_strict_hit3", "offline_set_hit1", "offline_region_hit1")}
            | {"online_timely_hit1": sum(p["first_online_outcome"] == "timely_hit"
                                        for p in main_rows if p["arm"] == arm)}
            for arm in ARMS
        },
        "per_class": aggregate(rows),
        "online_r4_non_flb": summarize_r4_non_flb(online),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if full:
        metrics = full_cohort_metrics(rows)
        result["split_counts"] = by_split
        result["historical_main_trajectories"] = len(ordinary)
        result["cohort_totals"] = [row for row in metrics if row["accident_class"] == "ALL"]
        write_csv(args.out / "cohort_metrics.csv", metrics)
    write_csv(args.out / "static_case_evidence.csv", rows)
    for filename, payload in (("closeout_summary.json", result), ("static_online_replay.json", online)):
        (args.out / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8", newline="\n")
    print(json.dumps(result["main_totals"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
