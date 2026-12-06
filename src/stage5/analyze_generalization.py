"""Diagnose Stage 5 failures without changing the frozen primary experiment."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

from run_generalization import (
    GRAPH_KEY, Spec, Trace, cache_at, digest, evaluate, monitor, predict, read_json, read_rows,
)

MALFUNCTION = {"LOCA": 1, "RW": 12, "SGATR": 10, "SGBTR": 11}
R4_CHANNELS = ("TRB", "PRB", "VOL", "RM1", "WSTA", "WUP")


def fixed_level_window(trace, start, variables, floors, spec):
    before = start - spec.history_points
    after = start + spec.rank_window_points
    if before < 0 or after > len(trace.times):
        return None
    times = trace.times[before:after]
    if any(not math.isclose(b - a, spec.sample_period_s, abs_tol=1e-6) for a, b in zip(times, times[1:])):
        return None
    reference = [(statistics.mean(col), max(statistics.stdev(col), floor))
                 for col, floor in zip(zip(*trace.values[before:start]), floors, strict=True)]
    scores = {i: [(x - mean) / scale for x, (mean, scale) in zip(trace.values[i], reference, strict=True)]
              for i in range(start, after)}
    return cache_at(scores, start, variables, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbench", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    root = args.workbench.resolve()
    base = read_json(args.result)
    if base["study"] != "variable-power" or digest(args.manifest.read_bytes()) != base["manifest_sha256"]:
        raise ValueError("The input manifest must match the completed variable-power experiment")
    protocol = read_json(Path(__file__).with_name("protocol.json"))
    if base["protocol"] != protocol:
        raise ValueError("The result uses a different protocol")
    for relpath, sha in protocol["normalized_sha256"].items():
        if digest((root / relpath).read_bytes().replace(b"\r\n", b"\n")) != sha:
            raise ValueError(f"Frozen input changed: {relpath}")
    spec = Spec(**{name: protocol[name] for name in Spec.__dataclass_fields__})
    sys.path.insert(0, str(root / "src/stage4"))
    from s4_ranker import load_stage4_scales_and_truth
    from run_extra_flb_10class import rank_with_ve5_lagcap_plus_r4

    variables, _, scales, truths = load_stage4_scales_and_truth()
    graphs = read_json(root / "data/processed/stage4/s4_2_frozen_graphs.json")
    edges = [tuple(pair) for pair in graphs["frozen_graphs_600s"][GRAPH_KEY]["directed_edges"]]
    source = root / "data/raw/NPPAD/Variable_Power_Data"
    with (source / "file_checksums.csv").open(encoding="utf-8-sig", newline="") as af:
        report_hash = {r["target_directory"]: r["target_sha256"] for r in csv.DictReader(af)
                       if r["target_file"] == "case1.txt"}
    with args.manifest.open(newline="", encoding="utf-8-sig") as mf:
        rows = {r["trace_id"]: r for r in csv.DictReader(mf)}
    floors = [scales[v]["floor"] for v in variables]
    diagnosis = {"command_vs_report": [], "r4_counterexamples": []}
    for primary in base["per_trace"]:
        name, code = primary["trace_id"], primary["fault_code"]
        if code == "NORMAL":
            continue
        row = rows[name]
        data = (args.manifest.parent / row["csv_relpath"]).read_bytes()
        if digest(data) != row["csv_sha256"]:
            raise ValueError(f"Converted data changed for {name}")
        times, values = read_rows(data, variables)
        source_text = (source / name / "case1.txt").read_bytes()
        if digest(source_text) != report_hash[name]:
            raise ValueError(f"Event report changed for {name}")
        pattern = rf"(?m)^([0-9.]+)\s+sec,\s+Malfunction\s+#\s*{MALFUNCTION[code]}\s+Fraction"
        event_time = float(re.search(pattern, source_text.decode("utf-8")).group(1))
        original = Trace(name, row["group_id"], code, event_time, times, values)
        re_scored = evaluate(original, variables, scales, truths, spec, edges, rank_with_ve5_lagcap_plus_r4)
        normalized = Trace(name, row["group_id"], code, event_time, times, [
            tuple(x / scales[v]["div"] for x, v in zip(row_values, variables, strict=True))
            for row_values in values
        ])
        i = next(i for i, time in enumerate(times) if time > event_time)
        cache = fixed_level_window(normalized, i, variables, floors, spec)
        level = predict(cache, variables, edges, truths, normalized, spec, rank_with_ve5_lagcap_plus_r4) if cache else {}
        diagnosis["command_vs_report"].append({
            "trace_id": name, "command_s": primary["onset_s"], "report_s": event_time,
            "command_oracle_s": primary["known_onset"].get("anchor_s"),
            "report_oracle_s": re_scored["known_onset"].get("anchor_s"),
            "report_post_alarm": re_scored["first_post_onset_alarm"],
            "report_oracle": re_scored["known_onset"],
            "report_oracle_fixed_level": level,
        })
        scores, _ = monitor(normalized, spec, floors)
        for alarm in primary["alarms"]:
            if alarm["a7_600s_r4"] is not True:
                continue
            i = times.index(alarm["anchor_s"])
            cache = cache_at(scores, i, variables, spec)
            predictions = predict(cache, variables, edges, truths, normalized, spec, rank_with_ve5_lagcap_plus_r4)
            original_top1 = predictions["a7_600s"]["top1_var"]
            step = cache["onset_step"][original_top1]
            diagnosis["r4_counterexamples"].append({
                "trace_id": name, "fault_code": code, "event_report_onset_s": event_time,
                "alarm_anchor_s": alarm["anchor_s"], "r4_evidence_time_s": times[i + step],
                "top1_without_r4": original_top1,
                "top1_with_r4": predictions["a7_600s_r4"]["top1_var"],
                "signed_sigma": {v: round(scores[i + step][variables.index(v)], 4) for v in R4_CHANNELS},
            })
    destination = args.result.with_name("generalization_diagnostics.json")
    destination.write_text(json.dumps(diagnosis, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
