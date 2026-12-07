"""Build frozen Stage 6 anonymized manifest, structured event logs, and online evidence packets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

WORKBENCH = Path(__file__).resolve().parents[2]
for rel in ("src/stage4", "src/stage5", "src/stage6"):
    path_str = str(WORKBENCH / rel)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from s6_config import (  # noqa: E402
    ANON_SALT,
    CONTAINMENT_RELEASE_VARS,
    EVENT_TEMPLATES,
    FORBIDDEN_PACKET_TOKENS,
    KEY_BOUNDARY_VARS,
    PROTOCOL_VERSION,
    REPORT_LINE_RE,
    STRATIFIED_SEED,
    STRATIFIED_ZERO_EVENT_SAMPLE,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_report_events(text: str, cutoff_s: float | None) -> tuple[list[dict], list[dict]]:
    """Parse PCTRAN Transient Report into anonymized early (<= cutoff) and late (> cutoff) events.

    Strictly filters out Reset lines and ALL Malfunction lines (including scram-induced
    'Malfunction # 9 Fraction = 00.0 %'). Preserves anonymous line citations 'EVENT_LOG:L<n>'.
    """
    early: list[dict] = []
    late: list[dict] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = REPORT_LINE_RE.match(line)
        if not match:
            continue
        time_s = float(match.group(1))
        body = match.group(2).strip()
        if body.lower().startswith("malfunction"):
            continue
        parsed = classify_event_body(body)
        record = {
            "event_id": f"EVENT_LOG:L{line_no}",
            "time_s": time_s,
            "event_type": parsed["event_type"],
            "equipment": parsed["equipment"],
            "action": parsed["action"],
            "trigger_var": parsed["trigger_var"],
            "expected_sign": parsed["expected_sign"],
            "setpoint_or_value": parsed["setpoint_or_value"],
            "raw_message": body,
        }
        if cutoff_s is not None and time_s <= cutoff_s + 1e-9:
            early.append(record)
        else:
            late.append(record)
    return early, late


def classify_event_body(body: str) -> dict:
    for event_type, pattern, equipment, action, trigger_var, expected_sign in EVENT_TEMPLATES:
        m = pattern.match(body)
        if m:
            groups = m.groups()
            setpoint = None
            if len(groups) == 1:
                setpoint = float(groups[0])
            elif len(groups) == 2:
                equipment = f"{equipment}_{groups[0]}"
                setpoint = float(groups[1])
            return {
                "event_type": event_type,
                "equipment": equipment,
                "action": action,
                "trigger_var": trigger_var,
                "expected_sign": expected_sign,
                "setpoint_or_value": setpoint,
            }
    return {
        "event_type": "other_plant_event",
        "equipment": "plant_component",
        "action": "unparsed_event",
        "trigger_var": None,
        "expected_sign": None,
        "setpoint_or_value": None,
    }


def load_var_metadata(registry_path: Path) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    with registry_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["in_stage4_pool_86"] == "True":
                meta[row["variable"]] = {
                    "variable": row["variable"],
                    "label": row["nppad_label"],
                    "physical_quantity": row["physical_quantity"],
                    "unit": row["unit"],
                    "region_id": row["region_id"],
                    "side": row["side"],
                    "role": row["measurement_or_actuator_role"],
                }
    return meta


def assign_anonymous_ids(trace_ids: list[str]) -> dict[str, str]:
    """Deterministic anonymized CASE_0001..CASE_0991 ordering independent of class/severity."""
    ranked = sorted(
        trace_ids,
        key=lambda tid: hashlib.sha256(f"{ANON_SALT}:{tid}".encode("utf-8")).hexdigest(),
    )
    return {tid: f"CASE_{idx:04d}" for idx, tid in enumerate(ranked, start=1)}


def extract_local_subgraph(
    top3: list[str],
    edges_fired: list[str],
    all_edges: list[tuple[str, str]],
    active_vars: set[str],
) -> list[dict]:
    """Extract compact 1-hop local subgraph around Top-3 candidates plus all fired edges."""
    fired_pairs: set[tuple[str, str]] = set()
    for item in edges_fired:
        if "->" in item and not item.startswith("IF_"):
            u, v = item.split("->", 1)
            fired_pairs.add((u.strip(), v.strip()))

    top3_set = set(top3)
    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    # 1) Always include all fired edges first.
    for pair in sorted(fired_pairs):
        if pair not in seen:
            seen.add(pair)
            selected.append(pair)

    # 2) Include 1-hop edges touching Top-3 where the neighbor breached in the window.
    for u, v in all_edges:
        if (u, v) in seen:
            continue
        if (u in top3_set and v in active_vars) or (v in top3_set and u in active_vars):
            seen.add((u, v))
            selected.append((u, v))

    # Cap deterministic list length to keep prompt budget tight and reproducible.
    out = []
    for idx, (u, v) in enumerate(selected[:24], start=1):
        out.append({
            "edge_id": f"E{idx:02d}",
            "source": u,
            "target": v,
            "fired_in_stage5_online": (u, v) in fired_pairs,
            "graph_source": "A7_600s_153edges",
        })
    return out


def summarize_var_state(
    var: str,
    cache: dict,
    win_times: list[float],
    var_meta: dict[str, dict],
) -> dict:
    step = cache["onset_step"][var]
    breached = step < len(win_times)
    breach_s = win_times[step] if breached else None
    breach_z = round(cache["z_sgn"][var][step], 3) if breached else None
    series = cache["z_sgn"][var]
    max_idx = max(range(len(series)), key=lambda i: abs(series[i]))
    max_z = round(series[max_idx], 3)
    meta = var_meta[var]
    return {
        "var": var,
        "region": meta["region_id"],
        "role": meta["role"],
        "label": meta["label"],
        "breached": breached,
        "first_breach_s": breach_s,
        "first_breach_z": breach_z,
        "max_abs_z_signed": max_z,
        "max_abs_z_time_s": win_times[max_idx],
    }


def scan_packet_for_leaks(packet: dict) -> list[str]:
    blob = json.dumps(packet, ensure_ascii=False)
    hits = [tok for tok in FORBIDDEN_PACKET_TOKENS if tok in blob]
    return hits


def select_stratified_zero_event_ids(
    eval_rows: list[dict], n_sample: int = STRATIFIED_ZERO_EVENT_SAMPLE, seed: int = STRATIFIED_SEED
) -> set[str]:
    """Deterministic class-stratified sample from the 651 zero-early-event traces."""
    zeros = [r for r in eval_rows if r["event_availability"] == "no_early_event"]
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in zeros:
        by_class[row["accident_class"]].append(row)
    rng = random.Random(seed)
    classes = sorted(by_class)
    total = len(zeros)
    quotas: dict[str, int] = {}
    for cls in classes:
        quotas[cls] = max(1, round(n_sample * len(by_class[cls]) / total))
    # Adjust quotas to hit exact n_sample.
    while sum(quotas.values()) > n_sample:
        largest = max(classes, key=lambda c: (quotas[c], len(by_class[c])))
        quotas[largest] -= 1
    while sum(quotas.values()) < n_sample:
        candidates = [c for c in classes if quotas[c] < len(by_class[c])]
        smallest = min(candidates, key=lambda c: quotas[c] / len(by_class[c]))
        quotas[smallest] += 1
    chosen: set[str] = set()
    for cls in classes:
        pool = sorted(by_class[cls], key=lambda r: r["case_id"])
        picks = rng.sample(pool, min(quotas[cls], len(pool)))
        chosen.update(p["case_id"] for p in picks)
    return chosen


def build_stage6_assets(root: Path, out_dir: Path) -> dict:
    from run_generalization import GRAPH_KEY, R4_MARKER, Spec, Trace, cache_at, monitor, read_checked, read_json, read_rows
    from s4_ranker import load_stage4_scales_and_truth

    frozen_spec_path = root / "src/stage5/protocol.json"
    frozen = read_json(frozen_spec_path)
    for relative, sha in frozen["normalized_sha256"].items():
        if sha256_bytes((root / relative).read_bytes().replace(b"\r\n", b"\n")) != sha:
            raise ValueError(f"Frozen Stage 5 input changed: {relative}")
    spec = Spec(**{name: frozen[name] for name in Spec.__dataclass_fields__})

    variables, _, scales, truths = load_stage4_scales_and_truth()
    truths["FLB"] = {**truths["FLB"], "source_region": "FW_B"}
    floors = [scales[v]["floor"] for v in variables]
    divs = [scales[v]["div"] for v in variables]

    var_meta = load_var_metadata(root / "data/processed/stage4/measurement_registry.csv")
    gates = read_json(root / "data/processed/stage4/s4_2_frozen_graphs.json")
    all_edges = [tuple(pair) for pair in gates["frozen_graphs_600s"][GRAPH_KEY]["directed_edges"]]

    replay_path = root / "outputs/stage5/closeout-full/static_online_replay.json"
    online_records = [r for r in read_json(replay_path) if r.get("split") != "singleton"]
    if len(online_records) != 991:
        raise ValueError(f"Expected 991 main replay trajectories, got {len(online_records)}")

    manifest_rows: dict[str, dict] = {}
    with (root / "data/processed/stage2/sample_manifest_stage2.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            manifest_rows[row["trajectory_id"]] = row

    case_id_map = assign_anonymous_ids([r["trace_id"] for r in online_records])
    raw_root = root / "data/raw/NPPAD"

    eval_manifest: list[dict] = []
    packets: list[dict] = []
    event_type_counts: Counter[str] = Counter()
    class_stats: dict[str, Counter[str]] = defaultdict(Counter)
    split_stats: dict[str, Counter[str]] = defaultdict(Counter)

    for idx, rec in enumerate(online_records, start=1):
        tid = rec["trace_id"]
        cid = case_id_map[tid]
        cls = rec["fault_code"]
        split = rec["split"]
        meta = manifest_rows[tid]
        truth = truths[cls]
        strict_target = truth["strict_single_var"]

        first_alarm = rec["first_alarm"]
        state = first_alarm["state"]
        anchor_s = first_alarm.get("anchor_s")
        confirmed_s = first_alarm.get("confirmed_s")
        cutoff_s = first_alarm.get("rank_available_s")
        arm_data = first_alarm.get("arms", {}).get("a7_600s_r4", {})

        report_bytes = read_checked(raw_root / meta["report_relpath"], meta["report_sha256"])
        report_text = report_bytes.decode("utf-8-sig", errors="replace")
        early_events, late_events = parse_report_events(report_text, cutoff_s)

        if state != "ranked" or cutoff_s is None:
            event_avail = "no_anchor"
            base_packet = {
                "protocol": PROTOCOL_VERSION,
                "case_id": cid,
                "status": "no_anchor",
                "event_availability": event_avail,
                "cutoff_s": None,
                "stage5_online_arm": "a7_600s_r4",
                "top3_initial": [],
            }
            cont_breached = False
            top3 = []
            edges_fired = []
            r4_triggered = False
            online_hit1 = False
            online_in_top3 = False
            onset_times = {}
        else:
            csv_bytes = read_checked(raw_root / meta["csv_relpath"], meta["csv_sha256"])
            times, raw_values = read_rows(csv_bytes, variables)
            scaled_values = [tuple(x / d for x, d in zip(row, divs, strict=True)) for row in raw_values]
            trace = Trace(tid, rec["group_id"], cls, rec["onset_s"], times, scaled_values)
            scores, alarms = monitor(trace, spec, floors)
            if not alarms:
                raise ValueError(f"Expected online alarm for {tid}")
            anchor_idx, confirm_idx = alarms[0]
            if not math.isclose(times[anchor_idx], anchor_s, abs_tol=1e-6):
                raise ValueError(f"Anchor mismatch for {tid}: {times[anchor_idx]} vs {anchor_s}")
            cache = cache_at(scores, anchor_idx, variables, spec)
            if cache is None:
                raise ValueError(f"Window cache missing for {tid}")
            win_times = times[anchor_idx:anchor_idx + spec.rank_window_points]
            if not math.isclose(win_times[-1], cutoff_s, abs_tol=1e-6):
                raise ValueError(f"Cutoff mismatch for {tid}: {win_times[-1]} vs {cutoff_s}")

            top3 = [v for v in arm_data["top3_vars"].split("|") if v]
            edges_fired = [e for e in arm_data["edges_fired"].split("|") if e]
            r4_triggered = bool(arm_data.get("r4_triggered", False))
            online_hit1 = bool(arm_data.get("hit1_strict", False)) and (
                anchor_s > rec["onset_s"] and (confirmed_s - rec["onset_s"] <= spec.alarm_deadline_s)
            )
            online_in_top3 = strict_target in top3

            # Active breached variables in the 6-point online window, ordered by earliest breach then |z|.
            breached_vars = [v for v in variables if cache["onset_step"][v] < len(win_times)]
            breached_vars.sort(key=lambda v: (cache["onset_step"][v], -cache["onset_score"][v], v))
            earliest_step = cache["onset_step"][breached_vars[0]] if breached_vars else None
            earliest_vars = [v for v in breached_vars if cache["onset_step"][v] == earliest_step]

            top3_details = [summarize_var_state(v, cache, win_times, var_meta) for v in top3]
            boundary_details = [
                summarize_var_state(v, cache, win_times, var_meta)
                for v in KEY_BOUNDARY_VARS
                if v in var_meta
            ]
            earliest_details = [
                summarize_var_state(v, cache, win_times, var_meta)
                for v in earliest_vars[:12]
            ]
            local_subgraph = extract_local_subgraph(top3, edges_fired, all_edges, set(breached_vars))
            cont_breached = any(
                cache["onset_step"][v] < len(win_times) for v in CONTAINMENT_RELEASE_VARS
            )
            onset_times = {
                v: (win_times[cache["onset_step"][v]] if cache["onset_step"][v] < len(win_times) else None)
                for v in set(top3) | set(KEY_BOUNDARY_VARS) | {strict_target}
            }
            event_avail = "has_early_events" if early_events else "no_early_event"

            base_packet = {
                "protocol": PROTOCOL_VERSION,
                "case_id": cid,
                "status": "ranked",
                "stage5_online_arm": "a7_600s_r4",
                "alarm_anchor_s": anchor_s,
                "alarm_confirmed_s": confirmed_s,
                "cutoff_s": cutoff_s,
                "window_times_s": win_times,
                "top3_initial": top3,
                "r4_triggered": r4_triggered,
                "r4_marker_present": R4_MARKER in edges_fired,
                "online_edges_fired": edges_fired,
                "top3_measurements": top3_details,
                "earliest_breached_measurements": earliest_details,
                "boundary_measurements": boundary_details,
                "local_subgraph": local_subgraph,
                "n_total_breached_vars": len(breached_vars),
            }

        packet_g1 = {**base_packet, "evidence_group": "G1_meas_only", "event_availability": "not_provided", "early_events": []}
        packet_g2 = {
            **base_packet,
            "evidence_group": "G2_meas_plus_events",
            "event_availability": event_avail,
            "early_events": early_events,
        }

        for pkt in (packet_g1, packet_g2):
            leaks = scan_packet_for_leaks(pkt)
            if leaks:
                raise ValueError(f"Leakage detected in model packet {cid} ({tid}): {leaks}")

        for ev in early_events:
            event_type_counts[ev["event_type"]] += 1

        has_early = event_avail == "has_early_events"
        class_stats[cls]["total"] += 1
        split_stats[split]["total"] += 1
        if has_early:
            class_stats[cls]["with_early_events"] += 1
            split_stats[split]["with_early_events"] += 1
            if not online_hit1:
                class_stats[cls]["early_event_online_miss"] += 1
                split_stats[split]["early_event_online_miss"] += 1
                if online_in_top3:
                    class_stats[cls]["early_event_miss_in_top3"] += 1
                    split_stats[split]["early_event_miss_in_top3"] += 1
            else:
                class_stats[cls]["early_event_online_hit"] += 1
                split_stats[split]["early_event_online_hit"] += 1

        eval_manifest.append({
            "case_id": cid,
            "trace_id": tid,
            "group_id": rec["group_id"],
            "split": split,
            "accident_class": cls,
            "source_region": truth["source_region"],
            "strict_target": strict_target,
            "root_set": truth["root_var_set"],
            "onset_s": rec["onset_s"],
            "alarm_anchor_s": anchor_s,
            "alarm_confirmed_s": confirmed_s,
            "cutoff_s": cutoff_s,
            "online_state": state,
            "online_timely_hit1": online_hit1,
            "online_target_in_top3": online_in_top3,
            "top3_initial": top3,
            "r4_triggered": r4_triggered,
            "event_availability": event_avail,
            "n_early_events": len(early_events),
            "n_late_events": len(late_events),
            "early_events": early_events,
            "late_events_eval_only": late_events,
            "containment_breached_online": cont_breached,
            "key_var_breach_times_s": onset_times,
            "report_relpath": meta["report_relpath"],
        })
        packets.append({
            "case_id": cid,
            "split": split,
            "event_availability": event_avail,
            "G1_meas_only": packet_g1,
            "G2_meas_plus_events": packet_g2,
        })

        if idx % 200 == 0:
            print(f"Built Stage 6 online evidence packets: {idx}/{len(online_records)}", flush=True)

    stratified_zero_ids = select_stratified_zero_event_ids(eval_manifest)
    for row in eval_manifest:
        row["in_stratified_zero_sample"] = row["case_id"] in stratified_zero_ids

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "s6_eval_manifest.json"
    packets_path = out_dir / "s6_evidence_packets.jsonl"
    summary_path = out_dir / "s6_build_summary.json"

    manifest_path.write_text(json.dumps(eval_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with packets_path.open("w", encoding="utf-8") as handle:
        for pkt in packets:
            handle.write(json.dumps(pkt, ensure_ascii=False) + "\n")

    summary = {
        "protocol": PROTOCOL_VERSION,
        "total_cases": len(eval_manifest),
        "n_has_early_events": sum(r["event_availability"] == "has_early_events" for r in eval_manifest),
        "n_no_early_event": sum(r["event_availability"] == "no_early_event" for r in eval_manifest),
        "n_no_anchor": sum(r["event_availability"] == "no_anchor" for r in eval_manifest),
        "no_anchor_traces": [r["trace_id"] for r in eval_manifest if r["event_availability"] == "no_anchor"],
        "n_early_event_online_hit": sum(
            r["event_availability"] == "has_early_events" and r["online_timely_hit1"] for r in eval_manifest
        ),
        "n_early_event_online_miss": sum(
            r["event_availability"] == "has_early_events" and not r["online_timely_hit1"] for r in eval_manifest
        ),
        "n_early_event_miss_in_top3": sum(
            r["event_availability"] == "has_early_events"
            and not r["online_timely_hit1"]
            and r["online_target_in_top3"]
            for r in eval_manifest
        ),
        "stratified_zero_sample_count": len(stratified_zero_ids),
        "early_event_type_counts": dict(event_type_counts.most_common()),
        "by_split": {k: dict(v) for k, v in sorted(split_stats.items())},
        "by_class": {k: dict(v) for k, v in sorted(class_stats.items())},
        "zero_leakage_packet_scan": "PASS",
        "artifacts_sha256": {
            "s6_eval_manifest.json": sha256_bytes(manifest_path.read_bytes()),
            "s6_evidence_packets.jsonl": sha256_bytes(packets_path.read_bytes()),
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbench", type=Path, default=WORKBENCH)
    parser.add_argument("--out", type=Path, default=WORKBENCH / "outputs/stage6")
    args = parser.parse_args()
    summary = build_stage6_assets(args.workbench.resolve(), args.out.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
