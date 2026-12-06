"""Run frozen Stage 4 localization on new trajectories with a causal alarm."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import struct
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

WORKBENCH = Path(__file__).resolve().parents[2]
GRAPH_KEY = "main_skeleton_plus_hyp__P2_sink_acyclic"
ARMS = {
    "no_graph": (False, False),
    "no_graph_r4": (False, True),
    "a7_600s": (True, False),
    "a7_600s_r4": (True, True),
}
MODES = ("first_alarm", "first_post_onset_alarm", "known_onset")
ANONYMOUS = {"unlabeled": {"root_var_set": [], "strict_single_var": ""}}
R4_MARKER = "IF_H06:WFWB->CONT(R4_mass_balance)"


@dataclass(frozen=True)
class Spec:
    sample_period_s: int
    history_points: int
    alarm_consecutive: int
    sigma_threshold: float
    alarm_deadline_s: int
    rank_window_points: int


@dataclass(frozen=True)
class Trace:
    trace_id: str
    group_id: str
    fault_code: str
    onset_s: float | None
    times: list[float]
    values: list[tuple[float, ...]]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def beneath(root: Path, rel: str) -> Path:
    path = (root / rel).resolve()
    if not rel or Path(rel).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Expected a relative path beneath {root}: {rel!r}")
    return path


def read_checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if digest(data) != expected.lower():
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def read_rows(data: bytes, variables: list[str]) -> tuple[list[float], list[tuple[float, ...]]]:
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    names = next(reader)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate signal columns")
    index = [names.index(name) for name in ["TIME", *variables]]
    times, values = [], []
    for row in reader:
        if len(row) != len(names):
            raise ValueError("Inconsistent row width")
        time, *row_values = (float(row[i]) for i in index)
        if not math.isfinite(time) or (times and time <= times[-1]) or not all(map(math.isfinite, row_values)):
            raise ValueError("Expected finite signals and strictly increasing TIME")
        times.append(time)
        values.append(tuple(row_values))
    if not times:
        raise ValueError("Empty trajectory")
    return times, values


def signature(times: list[float], values: list[tuple[float, ...]]) -> str:
    # Normalize MDB and CSV serialization to single precision, as used by PCTRAN PlotData.
    payload = hashlib.sha256()
    pack_row = struct.Struct(f"<d{len(values[0])}f").pack
    for time, row in zip(times, values, strict=True):
        payload.update(pack_row(time, *row))
    return payload.hexdigest()


def published_rows(root: Path) -> dict[str, dict]:
    path = root / "data/raw/NPPAD/Variable_Power_Data/manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        return {row["scenario_id"]: row for row in csv.DictReader(source)}


def load_traces(manifest: Path, source_root: Path, labels: set[str], variables: list[str],
                root: Path, study: str):
    manifest_bytes = manifest.read_bytes()
    rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8-sig"), newline="")))
    published = published_rows(root)
    if not rows:
        raise ValueError("The cohort manifest is empty")
    if study == "variable-power" and (
        len(rows) != len(published) or {row["trace_id"] for row in rows} != set(published)
    ):
        raise ValueError("Use all official variable-power scenarios")
    traces, integrity = [], []
    seen_ids, seen_sources, seen_signatures = set(), set(), set()
    if study == "external":
        receipt = read_json(root / "docs/stage5/variable_power_receipt.json")
        seen_signatures.update(item["signature"] for item in receipt["input_integrity"])
    frozen_source = root / "data/raw/NPPAD/Variable_Power_Data"
    with (frozen_source / "file_checksums.csv").open(encoding="utf-8-sig", newline="") as af:
        public_hashes = {
            (r["target_directory"], r["target_file"]): r["target_sha256"].lower()
            for r in csv.DictReader(af)
        }
    for row in rows:
        trace_id, group_id, label = row["trace_id"], row["group_id"], row["fault_code"]
        onset_s = float(row["onset_s"]) if row["onset_s"] else None
        if not trace_id or not group_id or not row["source_ref"] or trace_id in seen_ids or label not in labels:
            raise ValueError(f"Invalid ID, group, source or label for {trace_id!r}")
        if (label == "NORMAL") != (onset_s is None) or (onset_s is not None and not math.isfinite(onset_s)):
            raise ValueError(f"Invalid reference onset for {trace_id!r}")
        source_sha = row["source_sha256"].lower()
        if study == "variable-power":
            expected = published[trace_id]
            expected_label = "NORMAL" if expected["fault_code"] == "NA" else expected["fault_code"]
            expected_onset = None if expected["injection_time_s"] == "NA" else float(expected["injection_time_s"])
            expected_group = f'{expected["start_power_pct"]}_to_{expected["end_power_pct"]}'
            expected_file = expected["operation_file"]
            if (label, onset_s, group_id, row["source_relpath"], source_sha) != (
                expected_label, expected_onset, expected_group, f"{trace_id}/{expected_file}",
                public_hashes[(trace_id, expected_file)],
            ):
                raise ValueError(f"Manifest disagrees with the official metadata for {trace_id}")
        elif source_sha in public_hashes.values():
            raise ValueError(f"Previously used variable-power source: {trace_id}")
        data_path = beneath(manifest.parent, row["csv_relpath"])
        raw_path = beneath(source_root, row["source_relpath"])
        csv_data = read_checked(data_path, row["csv_sha256"])
        read_checked(raw_path, source_sha)
        try:
            times, values = read_rows(csv_data, variables)
        except (ValueError, StopIteration) as error:
            raise ValueError(f"Malformed measurement data for {trace_id}: {error}") from error
        if onset_s is not None and not times[0] < onset_s < times[-1]:
            raise ValueError(f"Fault onset is outside the observed trajectory: {trace_id}")
        sig = signature(times, values)
        if sig in seen_signatures or source_sha in seen_sources:
            raise ValueError(f"Duplicate trajectory or source: {trace_id}")
        seen_ids.add(trace_id)
        seen_sources.add(source_sha)
        seen_signatures.add(sig)
        traces.append(Trace(trace_id, group_id, label, onset_s, times, values))
        integrity.append({
            "trace_id": trace_id, "source_ref": row["source_ref"],
            "source_sha256": source_sha, "csv_sha256": digest(csv_data),
            "signature": sig, "samples": len(times),
        })
    return traces, integrity, digest(manifest_bytes)


def check_history(root: Path, variables: list[str], integrity: list[dict]) -> int:
    raw_root = root / "data/raw/NPPAD"
    manifest = root / "data/processed/stage2/sample_manifest_stage2.csv"
    new_signatures = {row["signature"] for row in integrity}
    new_file_hashes = {row[k] for row in integrity for k in ("source_sha256", "csv_sha256")}
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    checked = {}
    for row in rows:
        sha = row["csv_sha256"]
        if sha in new_file_hashes:
            raise ValueError(f'Previously used static trajectory: {row["trajectory_id"]}')
        if sha not in checked:
            data = read_checked(beneath(raw_root, row["csv_relpath"]), sha)
            times, values = read_rows(data, variables)
            checked[sha] = signature(times, values)
        if checked[sha] in new_signatures:
            raise ValueError(f'Exact static signal overlap: {row["trajectory_id"]}')
    return len(rows)


def monitor(trace: Trace, spec: Spec, floors: list[float]):
    # A discontinuity resets the fit and alarm state. Never impute across missing blocks.
    h = spec.history_points
    center = (h - 1) / 2
    offsets = [i - center for i in range(h)]
    xx = sum(x * x for x in offsets)
    z = {}
    alarms = []
    consecutive = [0] * len(floors)
    active = False
    segment_start = 0
    for i, time in enumerate(trace.times):
        if i and not math.isclose(time - trace.times[i - 1], spec.sample_period_s, abs_tol=1e-6):
            segment_start = i
            consecutive = [0] * len(floors)
            active = False
        if i - segment_start < h:
            continue
        hist = trace.values[i - h:i]
        scores = []
        for series, actual, floor in zip(zip(*hist), trace.values[i], floors, strict=True):
            mean = sum(series) / h
            slope = sum(x * y for x, y in zip(offsets, series, strict=True)) / xx
            sd = math.sqrt(sum((y - mean - slope * x) ** 2
                               for x, y in zip(offsets, series, strict=True)) / (h - 2))
            scores.append((actual - (mean + slope * (h - center))) / max(sd, floor))
        z[i] = scores
        consecutive = [n + 1 if abs(score) >= spec.sigma_threshold else 0
                       for n, score in zip(consecutive, scores, strict=True)]
        firing = max(consecutive) >= spec.alarm_consecutive
        if firing and not active:
            alarms.append((i - spec.alarm_consecutive + 1, i))
        active = firing
    return z, alarms


def cache_at(scores: dict, index: int, variables: list[str], spec: Spec) -> dict | None:
    # The window includes only native contiguous samples with a valid preceding fit.
    indices = range(index, index + spec.rank_window_points)
    if any(i not in scores for i in indices):
        return None
    z_sgn = {v: [scores[i][j] for i in indices] for j, v in enumerate(variables)}
    z_abs = {v: list(map(abs, series)) for v, series in z_sgn.items()}
    peak = {v: max(series) for v, series in z_abs.items()}
    empty = 10**6
    onset = {v: next((j for j, a in enumerate(series) if a >= spec.sigma_threshold), empty)
             for v, series in z_abs.items()}
    return {
        "z_sgn": z_sgn, "z_abs": z_abs, "win_max": peak, "onset_step": onset,
        "onset_score": {v: z_abs[v][k] if k != empty else peak[v] for v, k in onset.items()},
        "fallback": all(k == empty for k in onset.values()),
    }


def predict(cache: dict, variables: list[str], edges: list, truths: dict, trace: Trace,
            spec: Spec, ranker) -> dict[str, dict]:
    sample = {"trajectory_id": trace.trace_id, "accident_class": "unlabeled",
              "source_region": "", "group_id": trace.group_id}
    results = {}
    for arm, (graph, r4) in ARMS.items():
        args = {"use_graph": graph, "use_priors": True, "tau": spec.sigma_threshold,
                "use_r4_cont_conservation": r4}
        prediction = ranker([{**cache, "sample": sample}], variables, ANONYMOUS, edges, **args)[0][0]
        result = {k: prediction[k] for k in ("top1_var", "top3_vars", "edges_fired")}
        result["r4_triggered"] = R4_MARKER in result["edges_fired"].split("|")
        if trace.fault_code in truths:
            truth = truths[trace.fault_code]
            target = {"accident_class": trace.fault_code, "source_region": truth["source_region"]}
            scored = ranker([{**cache, "sample": {**sample, **target}}], variables, truths, edges, **args)[0][0]
            if any(scored[k] != v for k, v in result.items() if k != "r4_triggered"):
                raise RuntimeError("Ground truth changed the frozen ranking")
            result.update({k: scored[k] for k in ("hit1_strict", "hit3_strict", "hit1_set")})
        results[arm] = result
    return results


def evaluate(trace: Trace, variables: list[str], scales: dict, truths: dict,
             spec: Spec, edges: list, ranker):
    trace = Trace(trace.trace_id, trace.group_id, trace.fault_code, trace.onset_s, trace.times,
                  [tuple(x / scales[v]["div"] for x, v in zip(row, variables, strict=True))
                   for row in trace.values])
    scores, alarms = monitor(trace, spec, [scales[v]["floor"] for v in variables])
    onset = trace.onset_s
    alarms_post = [(i, j) for i, j in alarms if onset is not None and trace.times[i] > onset]
    oracle = next((i for i, time in enumerate(trace.times) if time > onset), None) if onset is not None else None
    anchor_map = {"first_alarm": alarms[0] if alarms else None,
                  "first_post_onset_alarm": alarms_post[0] if alarms_post else None,
                  "known_onset": (oracle, oracle) if oracle is not None else None}
    used = {i for i, _ in alarms} | {pair[0] for pair in anchor_map.values() if pair is not None}
    ranked = {}
    for i in sorted(used):
        cache = cache_at(scores, i, variables, spec)
        if cache is not None:
            ranked[i] = predict(cache, variables, edges, truths, trace, spec, ranker)
    alarm_rows = [
        {"anchor_s": trace.times[i], "confirmed_s": trace.times[j], "ranked": i in ranked,
         "no_graph_r4": ranked[i]["no_graph_r4"]["r4_triggered"] if i in ranked else None,
         "a7_600s_r4": ranked[i]["a7_600s_r4"]["r4_triggered"] if i in ranked else None}
        for i, j in alarms
    ]
    views = {}
    for mode, pair in anchor_map.items():
        if pair is None:
            views[mode] = {"state": "no_anchor"}
            continue
        i, j = pair
        view = {"anchor_s": trace.times[i], "confirmed_s": trace.times[j]}
        if mode == "known_onset":
            view["confirmed_s"] = None
        if i not in ranked:
            views[mode] = {**view, "state": "insufficient_contiguous_samples"}
            continue
        views[mode] = {**view, "state": "ranked",
                       "rank_available_s": trace.times[i + spec.rank_window_points - 1],
                       "arms": ranked[i]}
    return {"trace_id": trace.trace_id, "group_id": trace.group_id, "fault_code": trace.fault_code,
            "onset_s": onset, "monitorable_samples": len(scores), "alarms": alarm_rows, **views}


def summary(traces: list[dict], spec: Spec) -> dict:
    accident = [t for t in traces if t["onset_s"] is not None]
    normal = [t for t in traces if t["onset_s"] is None]
    flb = [t for t in accident if t["fault_code"] == "FLB"]
    non_flb = [t for t in traces if t["fault_code"] != "FLB"]
    within_deadline = [
        t for t in accident
        if (a := t["first_alarm"]).get("anchor_s", -math.inf) > t["onset_s"]
        and a["confirmed_s"] - t["onset_s"] <= spec.alarm_deadline_s
    ]
    out = {
        "class_counts": dict(sorted(Counter(t["fault_code"] for t in traces).items())),
        "groups": sorted({t["group_id"] for t in traces}),
        "detection": {
            "accident_traces": len(accident),
            "normal_traces": len(normal),
            "normal_with_alarm": sum(bool(t["alarms"]) for t in normal),
            "normal_alarm_count": sum(len(t["alarms"]) for t in normal),
            "normal_monitorable_hours": round(sum(t["monitorable_samples"] for t in normal)
                                             * spec.sample_period_s / 3600, 4),
            "faults_with_early_first_alarm": sum(
                t["first_alarm"].get("anchor_s", math.inf) <= t["onset_s"] for t in accident),
            "faults_with_any_post_onset_alarm": sum(
                t["first_post_onset_alarm"]["state"] != "no_anchor" for t in accident),
            "faults_with_timely_first_alarm": len(within_deadline),
        },
        "modes": {},
        "independent_flb_positive_status": "evaluated" if flb else "no_positive_trajectories",
        "r4": {},
    }
    for mode in MODES:
        outcomes = {}
        for arm in ARMS:
            ranked = [t[mode]["arms"][arm] for t in accident if t[mode]["state"] == "ranked"]
            scored = [p for p in ranked if "hit1_strict" in p]
            outcomes[arm] = {"ranked": len(ranked), "scored": len(scored),
                             "hit1": sum(p["hit1_strict"] for p in scored),
                             "hit3": sum(p["hit3_strict"] for p in scored)}
            if mode == "first_alarm":
                outcomes[arm]["timely_detect_and_hit1"] = sum(
                    bool(t[mode].get("arms", {}).get(arm, {}).get("hit1_strict")) for t in within_deadline)
                outcomes[arm]["faults_with_frozen_truth"] = sum(
                    t["fault_code"] != "OTHER_NON_FLB" for t in accident)
        out["modes"][mode] = outcomes
    for arm in ("no_graph_r4", "a7_600s_r4"):
        ranked_non_flb = [t for t in non_flb if any(a["ranked"] for a in t["alarms"])]
        out["r4"][arm] = {
            "non_flb_traces": len(non_flb),
            "non_flb_with_rankable_alarm": len(ranked_non_flb),
            "non_flb_traces_triggered": sum(any(a[arm] for a in t["alarms"]) for t in ranked_non_flb),
            "non_flb_alarm_windows_ranked": sum(a["ranked"] for t in non_flb for a in t["alarms"]),
            "non_flb_alarm_windows_triggered": sum(a[arm] is True for t in non_flb for a in t["alarms"]),
            "flb_traces": len(flb),
            "flb_timely_detect_and_hit1": sum(
                bool(t["first_alarm"].get("arms", {}).get(arm, {}).get("hit1_strict"))
                for t in within_deadline if t["fault_code"] == "FLB"),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbench", type=Path, default=WORKBENCH)
    parser.add_argument("--study", choices=("variable-power", "external"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.workbench.resolve()
    protocol_path = Path(__file__).with_name("protocol.json")
    protocol = read_json(protocol_path)
    for relpath, sha in protocol["normalized_sha256"].items():
        if digest((root / relpath).read_bytes().replace(b"\r\n", b"\n")) != sha:
            raise ValueError(f"Frozen input changed: {relpath}")
    spec = Spec(**{name: protocol[name] for name in Spec.__dataclass_fields__})
    sys.path.insert(0, str(root / "src/stage4"))
    from s4_ranker import load_stage4_scales_and_truth
    from run_extra_flb_10class import rank_with_ve5_lagcap_plus_r4

    variables, _, scales, truths = load_stage4_scales_and_truth()
    from s4_config import FORBIDDEN_LEAK_10
    if len(variables) != 86 or {"TIME", *FORBIDDEN_LEAK_10}.intersection(variables):
        raise ValueError("The frozen measurement whitelist is invalid")
    truths["FLB"] = {"source_region": "FW_B", "root_var_set": ["WFWB", "WFWA"],
                     "strict_single_var": "WFWB"}
    graphs = read_json(root / "data/processed/stage4/s4_2_frozen_graphs.json")
    edges = [tuple(pair) for pair in graphs["frozen_graphs_600s"][GRAPH_KEY]["directed_edges"]]
    if len(edges) != 153:
        raise ValueError("Expected the frozen 153-edge Stage 4 graph")
    traces, integrity, manifest_sha = load_traces(
        args.manifest, args.source_root, set(truths) | {"NORMAL", "OTHER_NON_FLB"},
        variables, root, args.study)
    checked = check_history(root, variables, integrity)
    results = [evaluate(trace, variables, scales, truths, spec, edges, rank_with_ve5_lagcap_plus_r4)
               for trace in traces]
    report = {"study": args.study, "protocol": protocol, "manifest_sha256": manifest_sha,
              "pipeline_sha256": digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
              "static_manifest_rows_checked": checked, "input_integrity": integrity,
              "summary": summary(results, spec), "per_trace": results}
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / "generalization_results.json"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=args.out, delete=False) as handle:
        pending = Path(handle.name)
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
