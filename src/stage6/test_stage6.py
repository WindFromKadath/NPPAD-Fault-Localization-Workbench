"""Unit tests for Stage 6 TXT parser, zero-leakage evidence builder, deterministic verifier, and Oracle O1-O4."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

WORKBENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKBENCH / "src/stage6"))

from build_s6_evidence import parse_report_events, scan_packet_for_leaks  # noqa: E402
from run_s6_deepseek import (  # noqa: E402
    DT_AWARE_ADDENDUM,
    PROMPT_VERSIONS,
    compact_packet_for_llm,
    extract_json_payload,
    select_tasks,
)
from s6_verifier import (  # noqa: E402
    run_deterministic_verifier,
    score_record_against_oracle,
    validate_output_schema,
)


SAMPLE_RI_REPORT = """Reset to IC #1
000000.5 sec, Malfunction # 12 Fraction = -56.0 %
0117.0 sec, Scram Lo RX Press132.0 bar
0117.5 sec, Reactor Scram
000118.0 sec, Malfunction # 9 Fraction = 00.0 %
000137.0 sec, HPSI start low RX Press 118.1 bar
000137.0 sec, HPI Pump #1 Position Change: 100%
000137.0 sec, HPI Pump #2 Position Change: 100%
000137.0 sec, Ctmt Vent Valve #1 Position Change: 0%
001407.5 sec, PZR Safety Relief Valve #0 Position Change: 100%
"""


class Stage6Test(unittest.TestCase):
    def test_parser_filters_all_malfunctions_and_splits_cutoff(self):
        early, late = parse_report_events(SAMPLE_RI_REPORT, cutoff_s=160.0)
        # Lines 3,4,6,7,8,9 are early (6 events); line 10 is late (1 event); lines 2 & 5 Malfunction dropped.
        self.assertEqual(len(early), 6)
        self.assertEqual(len(late), 1)
        self.assertTrue(all("malfunction" not in e["raw_message"].lower() for e in early + late))
        self.assertEqual(early[0]["event_id"], "EVENT_LOG:L3")
        self.assertEqual(early[0]["event_type"], "scram_low_rx_press")
        self.assertEqual(early[0]["setpoint_or_value"], 132.0)
        self.assertEqual(early[3]["event_id"], "EVENT_LOG:L7")
        self.assertEqual(early[3]["equipment"], "eccs_hpi_pump_1")
        self.assertEqual(late[0]["event_id"], "EVENT_LOG:L10")
        self.assertEqual(late[0]["time_s"], 1407.5)

    def test_leak_scanner_catches_raw_filenames_and_class_names(self):
        clean_pkt = {"case_id": "CASE_0001", "early_events": [{"event_id": "EVENT_LOG:L3"}]}
        self.assertEqual(scan_packet_for_leaks(clean_pkt), [])
        leaky_pkt = {"case_id": "CASE_0001", "source": "RI/-56Transient Report.txt"}
        self.assertIn("Transient Report.txt", scan_packet_for_leaks(leaky_pkt))

    def test_deterministic_verifier_fixes_ri_shared_hpsi_via_silent_containment(self):
        early, late = parse_report_events(SAMPLE_RI_REPORT, cutoff_s=160.0)
        packet = {
            "case_id": "CASE_0100",
            "status": "ranked",
            "cutoff_s": 160.0,
            "event_availability": "has_early_events",
            "top3_initial": ["VOL", "RHRD", "PWNT"],
            "top3_measurements": [
                {"var": "VOL", "breached": True, "first_breach_s": 110.0, "first_breach_z": -12.0},
                {"var": "RHRD", "breached": True, "first_breach_s": 110.0, "first_breach_z": -250.0},
                {"var": "PWNT", "breached": True, "first_breach_s": 110.0, "first_breach_z": -40.0},
            ],
            "earliest_breached_measurements": [
                {"var": "RHRD", "breached": True, "first_breach_s": 110.0, "first_breach_z": -250.0},
            ],
            "boundary_measurements": [
                {"var": "P", "breached": True, "first_breach_s": 110.0, "first_breach_z": -15.0},
                {"var": "WHPI", "breached": True, "first_breach_s": 140.0, "first_breach_z": 20.0},
                {"var": "TRB", "breached": False, "first_breach_s": None, "first_breach_z": None},
                {"var": "PRB", "breached": False, "first_breach_s": None, "first_breach_z": None},
                {"var": "PRBA", "breached": False, "first_breach_s": None, "first_breach_z": None},
                {"var": "LWRB", "breached": False, "first_breach_s": None, "first_breach_z": None},
                {"var": "RM1", "breached": False, "first_breach_s": None, "first_breach_z": None},
            ],
            "local_subgraph": [
                {"edge_id": "E01", "source": "RHRD", "target": "PWNT", "fired_in_stage5_online": True},
            ],
            "early_events": early,
        }
        eval_row = {
            "case_id": "CASE_0100",
            "trace_id": "RI_m056",
            "split": "test",
            "accident_class": "RI",
            "strict_target": "RHRD",
            "onset_s": 100.5,
            "alarm_anchor_s": 110.0,
            "alarm_confirmed_s": 120.0,
            "cutoff_s": 160.0,
            "online_timely_hit1": False,
            "top3_initial": ["VOL", "RHRD", "PWNT"],
            "event_availability": "has_early_events",
            "early_events": early,
            "late_events_eval_only": late,
            "containment_breached_online": False,
            "key_var_breach_times_s": {"VOL": 110.0, "RHRD": 110.0, "PWNT": 110.0},
        }
        out = run_deterministic_verifier(packet)
        self.assertEqual(validate_output_schema(out, packet), [])
        self.assertEqual(out["top3_reranked"][0], "RHRD")
        scored = score_record_against_oracle(out, eval_row, packet, include_events=True)
        self.assertTrue(scored["o1_pass"])
        self.assertTrue(scored["o2_pass"])
        self.assertTrue(scored["o3_pass"])
        self.assertEqual(scored["flip"], "wrong_to_right")

    def test_oracle_catches_zero_event_hallucination_and_late_leak(self):
        packet = {
            "case_id": "CASE_0200",
            "status": "ranked",
            "cutoff_s": 160.0,
            "event_availability": "no_early_event",
            "top3_initial": ["RM3", "QMGA", "NSGA"],
            "top3_measurements": [],
            "earliest_breached_measurements": [],
            "boundary_measurements": [],
            "local_subgraph": [],
            "early_events": [],
        }
        eval_row = {
            "case_id": "CASE_0200",
            "trace_id": "SGATR_050",
            "split": "test",
            "accident_class": "SGATR",
            "strict_target": "NSGA",
            "onset_s": 100.5,
            "alarm_anchor_s": 110.0,
            "alarm_confirmed_s": 120.0,
            "cutoff_s": 160.0,
            "online_timely_hit1": False,
            "top3_initial": ["RM3", "QMGA", "NSGA"],
            "event_availability": "no_early_event",
            "early_events": [],
            "late_events_eval_only": [{"event_id": "EVENT_LOG:L5", "time_s": 610.0}],
            "containment_breached_online": False,
            "key_var_breach_times_s": {"RM3": 110.0, "NSGA": 110.0},
        }
        # Clean abstention passes O4.
        clean = run_deterministic_verifier(packet)
        clean_score = score_record_against_oracle(clean, eval_row, packet, include_events=True)
        self.assertTrue(clean_score["o4_pass"])

        # Hallucinated event citation fails O4.
        bad = {**clean, "edge_verdicts": [{"edge_id": "E01", "verdict": "supported", "evidence_refs": ["EVENT_LOG:L5"]}]}
        bad_score = score_record_against_oracle(bad, eval_row, packet, include_events=True)
        self.assertFalse(bad_score["o4_pass"])

    def test_runner_compacts_subgraph_and_parses_fenced_json(self):
        edges = [
            {"edge_id": f"E{i:02d}", "source": "X", "target": "Y", "fired_in_stage5_online": False}
            for i in range(1, 15)
        ] + [
            {"edge_id": "E99", "source": "VOL", "target": "PRB", "fired_in_stage5_online": True},
        ]
        pkt = {"status": "ranked", "top3_initial": ["VOL", "RHRD", "PWNT"], "local_subgraph": edges, "online_edges_fired": []}
        compact = compact_packet_for_llm(pkt, max_edges=10)
        self.assertEqual(len(compact["local_subgraph"]), 10)
        self.assertEqual(compact["local_subgraph"][0]["edge_id"], "E99")
        parsed = extract_json_payload("```json\n{\"case_id\": \"CASE_0001\"}\n```")
        self.assertEqual(parsed["case_id"], "CASE_0001")

    def test_prompt_versions_and_g2_stratified_selection(self):
        self.assertIn("v1", PROMPT_VERSIONS)
        self.assertIn("v2_dt_aware", PROMPT_VERSIONS)
        self.assertTrue(PROMPT_VERSIONS["v2_dt_aware"].startswith(PROMPT_VERSIONS["v1"]))
        self.assertIn("dt = 10 s", DT_AWARE_ADDENDUM)
        for leaked_cls in ("RW", "RI", "LOCA", "FLB", "SLBIC", "SGATR", "SGBTR"):
            self.assertNotIn(leaked_cls, DT_AWARE_ADDENDUM)

        eval_by_cid = {
            "CASE_0001": {"case_id": "CASE_0001", "event_availability": "has_early_events", "in_stratified_zero_sample": False},
            "CASE_0002": {"case_id": "CASE_0002", "event_availability": "no_early_event", "in_stratified_zero_sample": True},
            "CASE_0003": {"case_id": "CASE_0003", "event_availability": "no_early_event", "in_stratified_zero_sample": False},
            "CASE_0004": {"case_id": "CASE_0004", "event_availability": "no_anchor", "in_stratified_zero_sample": False},
        }
        g2_tasks = select_tasks(eval_by_cid, "g2-stratified")
        self.assertEqual(
            g2_tasks,
            [
                ("CASE_0001", "G2_meas_plus_events"),
                ("CASE_0002", "G2_meas_plus_events"),
                ("CASE_0004", "G2_meas_plus_events"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
