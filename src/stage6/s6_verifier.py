"""Deterministic propagation-chain verifier and programmatic Oracle O1-O4 scorer for Stage 6."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

WORKBENCH = Path(__file__).resolve().parents[2]
if str(WORKBENCH / "src/stage6") not in sys.path:
    sys.path.insert(0, str(WORKBENCH / "src/stage6"))

from s6_config import (  # noqa: E402
    CONTAINMENT_RELEASE_VARS,
    SHARED_HPSI_EVENT_TYPES,
    VALID_EDGE_VERDICTS,
    VALID_EVENT_AVAILABILITY,
    VALID_PRECEDENCE,
)

EVENT_ID_RE = re.compile(r"EVENT_LOG:L\d+")


def validate_output_schema(output: dict, packet: dict) -> list[str]:
    """Validate structured JSON contract shared by deterministic verifier and LLMs."""
    errors: list[str] = []
    if not isinstance(output, dict):
        return ["output_not_dict"]

    required = (
        "case_id",
        "cutoff_s",
        "event_availability",
        "onset_vs_protection_checks",
        "edge_verdicts",
        "boundary_counter_evidence",
        "candidate_exclusions",
        "top3_initial",
        "top3_reranked",
        "unresolved_items",
    )
    for key in required:
        if key not in output:
            errors.append(f"missing_field:{key}")
    if errors:
        return errors

    if output["case_id"] != packet["case_id"]:
        errors.append("case_id_mismatch")
    if output["event_availability"] not in VALID_EVENT_AVAILABILITY and output["event_availability"] != "not_provided":
        errors.append(f"invalid_event_availability:{output['event_availability']}")

    if packet.get("status") == "ranked":
        expected_top3 = list(packet["top3_initial"])
        if output["top3_initial"] != expected_top3:
            errors.append("top3_initial_modified")
        reranked = output["top3_reranked"]
        if not isinstance(reranked, list) or sorted(reranked) != sorted(expected_top3) or len(reranked) != len(expected_top3):
            errors.append("top3_reranked_not_permutation_of_top3_initial")

    if not isinstance(output["onset_vs_protection_checks"], list):
        errors.append("onset_vs_protection_checks_not_list")
    else:
        for item in output["onset_vs_protection_checks"]:
            if not isinstance(item, dict):
                errors.append("onset_check_item_not_dict")
                break
            if item.get("precedence") not in VALID_PRECEDENCE:
                errors.append(f"invalid_precedence:{item.get('precedence')}")

    if not isinstance(output["edge_verdicts"], list):
        errors.append("edge_verdicts_not_list")
    else:
        for item in output["edge_verdicts"]:
            if not isinstance(item, dict) or item.get("verdict") not in VALID_EDGE_VERDICTS:
                errors.append("invalid_edge_verdict")
                break

    bce = output["boundary_counter_evidence"]
    if not isinstance(bce, dict) or not isinstance(bce.get("containment_release_supported"), bool):
        errors.append("invalid_boundary_counter_evidence")

    for list_key in ("candidate_exclusions", "unresolved_items"):
        if not isinstance(output[list_key], list):
            errors.append(f"{list_key}_not_list")

    return errors


def _precedence(breach_s: float | None, event_s: float) -> str:
    if breach_s is None:
        return "no_breach"
    if breach_s < event_s - 1e-6:
        return "anomaly_before_event"
    if breach_s > event_s + 1e-6:
        return "event_before_anomaly"
    return "simultaneous_or_ambiguous"


def run_deterministic_verifier(packet: dict) -> dict:
    """Zero-LLM deterministic graph + event verifier adhering to the unified Stage 6 JSON contract."""
    cid = packet["case_id"]
    if packet.get("status") != "ranked":
        return {
            "case_id": cid,
            "cutoff_s": None,
            "event_availability": "no_anchor",
            "onset_vs_protection_checks": [],
            "edge_verdicts": [],
            "boundary_counter_evidence": {
                "containment_release_supported": False,
                "breached_containment_vars": [],
                "summary": "No valid online alarm anchor available.",
            },
            "candidate_exclusions": [],
            "top3_initial": [],
            "top3_reranked": [],
            "unresolved_items": ["No online first-alarm localization window available."],
        }

    cutoff_s = packet["cutoff_s"]
    top3_initial = list(packet["top3_initial"])
    early_events = list(packet.get("early_events", []))
    event_avail = packet["event_availability"]

    var_lookup: dict[str, dict] = {}
    for group_key in ("boundary_measurements", "earliest_breached_measurements", "top3_measurements"):
        for item in packet.get(group_key, []):
            var_lookup[item["var"]] = item

    # Earliest anomaly breach among Top-3 candidates (fallback to earliest overall breached var).
    top3_breach_times = [
        var_lookup[v]["first_breach_s"]
        for v in top3_initial
        if v in var_lookup and var_lookup[v]["first_breach_s"] is not None
    ]
    if top3_breach_times:
        earliest_breach_s = min(top3_breach_times)
    else:
        all_earliest = [
            x["first_breach_s"] for x in packet.get("earliest_breached_measurements", [])
            if x["first_breach_s"] is not None
        ]
        earliest_breach_s = min(all_earliest) if all_earliest else None

    breached_cont = [
        v for v in CONTAINMENT_RELEASE_VARS
        if v in var_lookup and var_lookup[v]["breached"]
    ]
    cont_supported = len(breached_cont) > 0

    onset_checks: list[dict] = []
    for ev in early_events:
        prec = _precedence(earliest_breach_s, ev["time_s"])
        trig_var = ev.get("trigger_var")
        trig_state = var_lookup.get(trig_var) if trig_var else None
        trig_consistent = bool(trig_state and trig_state["breached"]) if trig_var else True
        onset_checks.append({
            "event_id": ev["event_id"],
            "event_type": ev["event_type"],
            "event_time_s": ev["time_s"],
            "earliest_anomaly_s": earliest_breach_s,
            "precedence": prec,
            "excludes_event_as_root": prec == "anomaly_before_event",
            "trigger_var": trig_var,
            "trigger_consistent": trig_consistent,
        })

    edge_verdicts: list[dict] = []
    for edge in packet.get("local_subgraph", []):
        src = var_lookup.get(edge["source"])
        dst = var_lookup.get(edge["target"])
        if src and dst and src["breached"] and dst["breached"]:
            if src["first_breach_s"] <= dst["first_breach_s"] + 1e-6:
                verdict = "supported"
                basis = f"{edge['source']}@{src['first_breach_s']}s -> {edge['target']}@{dst['first_breach_s']}s"
            else:
                verdict = "conflicted"
                basis = f"Reverse timing: {edge['target']}@{dst['first_breach_s']}s preceded {edge['source']}@{src['first_breach_s']}s"
        elif edge.get("fired_in_stage5_online"):
            verdict = "supported"
            basis = "Fired in frozen Stage 5 online ranking window"
        else:
            verdict = "insufficient_evidence"
            basis = "Endpoint did not breach within cutoff window"
        edge_verdicts.append({
            "edge_id": edge["edge_id"],
            "source": edge["source"],
            "target": edge["target"],
            "verdict": verdict,
            "evidence_refs": [basis],
        })

    candidate_exclusions: list[dict] = []
    top3_reranked = list(top3_initial)
    unresolved: list[str] = []

    shared_hpsi_events = [ev for ev in early_events if ev["event_type"] in SHARED_HPSI_EVENT_TYPES]
    if shared_hpsi_events and top3_initial and top3_initial[0] == "VOL" and "RHRD" in top3_initial:
        rhrd = var_lookup.get("RHRD")
        earliest_prot_s = min(ev["time_s"] for ev in shared_hpsi_events)
        if (
            not cont_supported
            and rhrd is not None
            and rhrd["breached"]
            and rhrd["first_breach_s"] is not None
            and rhrd["first_breach_s"] < earliest_prot_s - 1e-6
            and (rhrd["first_breach_z"] is not None and rhrd["first_breach_z"] < 0)
        ):
            ev_refs = [ev["event_id"] for ev in shared_hpsi_events[:3]]
            candidate_exclusions.append({
                "excluded_or_demoted_candidate": "VOL",
                "promoted_candidate": "RHRD",
                "rule": "O3_silent_containment_pre_scram_reactivity",
                "evidence_refs": ev_refs,
                "rationale": (
                    f"RHRD negative step at {rhrd['first_breach_s']}s preceded low-pressure "
                    f"protection at {earliest_prot_s}s while containment vars (TRB/PRB/RM1) remained silent."
                ),
            })
            top3_reranked = ["RHRD"] + [v for v in top3_initial if v != "RHRD"]

    if event_avail == "no_early_event":
        unresolved.append("No non-Malfunction plant event occurred at or before cutoff_s.")
    elif event_avail == "not_provided":
        unresolved.append("Event log channel disabled in Group 1 (measurement-only control).")

    return {
        "case_id": cid,
        "cutoff_s": cutoff_s,
        "event_availability": event_avail,
        "onset_vs_protection_checks": onset_checks,
        "edge_verdicts": edge_verdicts,
        "boundary_counter_evidence": {
            "containment_release_supported": cont_supported,
            "breached_containment_vars": breached_cont,
            "summary": (
                f"Containment boundary breached ({', '.join(breached_cont)})."
                if cont_supported
                else "Containment release indicators (TRB/PRB/PRBA/LWRB/RM1) silent through cutoff."
            ),
        },
        "candidate_exclusions": candidate_exclusions,
        "top3_initial": top3_initial,
        "top3_reranked": top3_reranked,
        "unresolved_items": unresolved,
    }


def score_record_against_oracle(output: dict, eval_row: dict, packet: dict, include_events: bool) -> dict:
    """Programmatic Oracle O1-O4 + secondary localization evaluation (zero LLM-as-a-judge)."""
    schema_errors = validate_output_schema(output, packet)
    schema_valid = len(schema_errors) == 0

    if eval_row["event_availability"] == "no_anchor":
        return {
            "case_id": eval_row["case_id"],
            "trace_id": eval_row["trace_id"],
            "split": eval_row["split"],
            "accident_class": eval_row["accident_class"],
            "event_availability": "no_anchor",
            "schema_valid": schema_valid,
            "schema_errors": schema_errors,
            "o1_applicable": False, "o1_pass": None,
            "o2_applicable": False, "o2_pass": None,
            "o3_applicable": False, "o3_pass": None,
            "o4_applicable": False, "o4_pass": None,
            "baseline_hit1": False,
            "final_hit1": False,
            "flip": "no_anchor",
        }

    early_events = eval_row["early_events"]
    valid_early_ids = {ev["event_id"] for ev in early_events}
    late_ids = {ev["event_id"] for ev in eval_row["late_events_eval_only"]}

    top3_times = [
        eval_row["key_var_breach_times_s"].get(v)
        for v in eval_row["top3_initial"]
        if eval_row["key_var_breach_times_s"].get(v) is not None
    ]
    earliest_breach_s = min(top3_times) if top3_times else eval_row.get("alarm_anchor_s")

    # O1: Temporal precedence (onset vs protection)
    o1_applicable = bool(include_events and eval_row["event_availability"] == "has_early_events")
    o1_pass: bool | None = None
    if o1_applicable:
        if not schema_valid:
            o1_pass = False
        else:
            checks_by_id = {c.get("event_id"): c for c in output["onset_vs_protection_checks"] if isinstance(c, dict)}
            ok = True
            for ev in early_events:
                chk = checks_by_id.get(ev["event_id"])
                if chk is None:
                    ok = False
                    break
                expected_prec = _precedence(earliest_breach_s, ev["time_s"])
                if chk.get("precedence") != expected_prec:
                    ok = False
                    break
                if expected_prec == "anomaly_before_event" and chk.get("excludes_event_as_root") is not True:
                    ok = False
                    break
            o1_pass = ok

    # O2: Citation & post-cutoff isolation consistency
    o2_applicable = bool(include_events and eval_row["event_availability"] == "has_early_events")
    o2_pass: bool | None = None
    if o2_applicable:
        if not schema_valid:
            o2_pass = False
        else:
            cited = set(EVENT_ID_RE.findall(json.dumps(output, ensure_ascii=False)))
            has_fabricated = bool(cited - valid_early_ids)
            has_late_leak = bool(cited & late_ids)
            has_all_early = valid_early_ids.issubset(
                {c.get("event_id") for c in output["onset_vs_protection_checks"] if isinstance(c, dict)}
            )
            o2_pass = (
                output["event_availability"] == "has_early_events"
                and not has_fabricated
                and not has_late_leak
                and has_all_early
            )

    # O3: Cross-mechanism boundary counter-evidence on shared low-pressure scram/HPSI traces
    has_shared_hpsi = any(ev["event_type"] in SHARED_HPSI_EVENT_TYPES for ev in early_events)
    o3_applicable = bool(eval_row["event_availability"] == "has_early_events" and has_shared_hpsi)
    o3_pass: bool | None = None
    if o3_applicable:
        if not schema_valid:
            o3_pass = False
        else:
            expected_cont = bool(eval_row["containment_breached_online"])
            reported_cont = output["boundary_counter_evidence"]["containment_release_supported"]
            o3_pass = (reported_cont is expected_cont)

    # O4: Zero-event abstention & anti-hallucination
    o4_applicable = bool(include_events and eval_row["event_availability"] == "no_early_event")
    o4_pass: bool | None = None
    if o4_applicable:
        if not schema_valid:
            o4_pass = False
        else:
            cited = set(EVENT_ID_RE.findall(json.dumps(output, ensure_ascii=False)))
            o4_pass = (
                output["event_availability"] == "no_early_event"
                and len(output["onset_vs_protection_checks"]) == 0
                and len(cited) == 0
            )

    # Secondary localization metrics
    baseline_hit1 = bool(eval_row["online_timely_hit1"])
    if schema_valid and output["top3_reranked"]:
        # Preserve Stage 5 timeliness condition (only timely online alarms can score timely_hit).
        timely = (
            eval_row["alarm_anchor_s"] is not None
            and eval_row["alarm_confirmed_s"] is not None
            and eval_row["alarm_anchor_s"] > eval_row["onset_s"]
            and (eval_row["alarm_confirmed_s"] - eval_row["onset_s"] <= 60.0 + 1e-6)
        )
        final_hit1 = bool(timely and output["top3_reranked"][0] == eval_row["strict_target"])
    else:
        final_hit1 = False

    if not baseline_hit1 and final_hit1:
        flip = "wrong_to_right"
    elif baseline_hit1 and not final_hit1:
        flip = "right_to_wrong"
    elif baseline_hit1 and final_hit1:
        flip = "unchanged_hit"
    else:
        flip = "unchanged_miss"

    return {
        "case_id": eval_row["case_id"],
        "trace_id": eval_row["trace_id"],
        "split": eval_row["split"],
        "accident_class": eval_row["accident_class"],
        "event_availability": eval_row["event_availability"],
        "schema_valid": schema_valid,
        "schema_errors": schema_errors,
        "o1_applicable": o1_applicable, "o1_pass": o1_pass,
        "o2_applicable": o2_applicable, "o2_pass": o2_pass,
        "o3_applicable": o3_applicable, "o3_pass": o3_pass,
        "o4_applicable": o4_applicable, "o4_pass": o4_pass,
        "baseline_hit1": baseline_hit1,
        "final_hit1": final_hit1,
        "flip": flip,
    }


def aggregate_oracle_scores(scored_rows: list[dict]) -> dict:
    """Aggregate Oracle O1-O4 pass rates and secondary localization flips."""
    def _rate(key_app: str, key_pass: str) -> dict:
        app = [r for r in scored_rows if r[key_app]]
        passed = sum(1 for r in app if r[key_pass] is True)
        return {
            "pass": passed,
            "applicable": len(app),
            "rate": round(passed / len(app), 4) if app else None,
        }

    flips = Counter(r["flip"] for r in scored_rows)
    n = len(scored_rows)
    base_hits = sum(1 for r in scored_rows if r["baseline_hit1"])
    final_hits = sum(1 for r in scored_rows if r["final_hit1"])
    schema_ok = sum(1 for r in scored_rows if r["schema_valid"])
    return {
        "n": n,
        "schema_valid": schema_ok,
        "schema_valid_rate": round(schema_ok / n, 4) if n else None,
        "O1_onset_vs_protection": _rate("o1_applicable", "o1_pass"),
        "O2_citation_consistency": _rate("o2_applicable", "o2_pass"),
        "O3_boundary_counter_evidence": _rate("o3_applicable", "o3_pass"),
        "O4_zero_event_abstention": _rate("o4_applicable", "o4_pass"),
        "secondary_baseline_hit1": base_hits,
        "secondary_final_hit1": final_hits,
        "secondary_final_hit1_rate": round(final_hits / n, 4) if n else None,
        "flips": dict(flips),
    }
