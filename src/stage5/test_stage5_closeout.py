import unittest

from run_stage5_closeout import aggregate, event_times, first_breach, full_cohort_metrics, summarize_r4_non_flb


class CloseoutTest(unittest.TestCase):
    def test_static_command_delay_and_immediate_turbine_trip(self):
        shared = {"report_command_time_s": "0.5", "report_scram_time_s": "101.5", "csv_scram_time_s": ""}
        self.assertEqual(event_times({**shared, "accident_class": "LOF"}), (100.5, 101.5, None))
        self.assertEqual(event_times({**shared, "accident_class": "TT"}), (0.5, 101.5, None))

    def test_signed_evidence_uses_native_time_and_reports_no_breach(self):
        cache = {"onset_step": {"X": 1, "Y": 10**6}, "z_sgn": {"X": [0.5, -3.14596], "Y": [0.1, 0.3]}}
        self.assertEqual(first_breach(cache, "X", [110.0, 120.0]), (120.0, -3.146))
        self.assertEqual(first_breach(cache, "Y", [110.0, 120.0]), (None, None))

    def test_region_hits_remain_distinct_from_strict_and_online_hits(self):
        common = {"accident_class": "LOF", "arm": "a7_600s", "offline_r4": False}
        rows = [
            {**common, "offline_top1": "RRCA", "offline_strict_hit1": False,
             "offline_strict_hit3": True, "offline_set_hit1": True, "offline_region_hit1": True,
             "first_online_outcome": "pre_fault_alarm"},
            {**common, "offline_top1": "WRCA", "offline_strict_hit1": True,
             "offline_strict_hit3": True, "offline_set_hit1": True, "offline_region_hit1": True,
             "first_online_outcome": "timely_hit"},
        ]
        results = aggregate(rows)["LOF"]["a7_600s"]
        self.assertEqual((results["n"], results["strict_hit1"], results["source_region_hit1"]), (2, 1, 2))
        self.assertEqual(results["online_timely_hit1"], 1)
        self.assertEqual(results["wrong_top1"], {"RRCA": 1})


    def test_r4_error_counts_only_rankable_non_flb_alarms(self):
        alarm = {"anchor_s": 300.0, "ranked": True, "no_graph_r4": True, "a7_600s_r4": True}
        trace = {"trace_id": "case1", "fault_code": "LOCA", "onset_s": 100.5,
                 "alarms": [alarm, {**alarm, "ranked": False}], "first_alarm": {}}
        positive = {**trace, "trace_id": "flb1", "fault_code": "FLB", "alarms": [alarm]}
        result = summarize_r4_non_flb([trace, positive])["a7_600s_r4"]
        self.assertEqual((result["rankable_windows"], result["triggered_windows"]), (1, 1))
        self.assertEqual(result["triggered_trajectories_per_class"], {"LOCA": 1})
        self.assertEqual(result["first_trigger_offset_s"], 199.5)

    def test_full_cohort_counts_separate_split_singletons_and_sichuan_classes(self):
        common = {"arm": "a7", "offline_strict_hit1": True, "offline_strict_hit3": True,
                  "offline_set_hit1": True, "offline_region_hit1": True, "offline_r4": False,
                  "offline_rank_strict_reported": 1, "first_online_outcome": "timely_hit"}
        rows = [
            {**common, "split": "train", "accident_class": "LOCA"},
            {**common, "split": "test", "accident_class": "SLBIC"},
            {**common, "split": "singleton", "accident_class": "TT", "offline_strict_hit1": False,
             "offline_rank_strict_reported": 4, "first_online_outcome": "late_alarm"},
        ]
        totals = {(p["cohort"], p["split"]): p for p in full_cohort_metrics(rows)
                  if p["accident_class"] == "ALL"}
        self.assertEqual(totals["all12", "all"]["n"], 3)
        self.assertEqual(totals["shared11", "all"]["strict_hit1"], 1)
        self.assertEqual(totals["shared9", "all"]["n"], 1)
        self.assertEqual(totals["main10", "test"]["online_timely_hit1"], 1)
        self.assertEqual(totals["shared11", "all"]["offline_mrr_strict"], 0.625)

    def test_mrr_is_omitted_for_an_approximate_r4_deep_rank(self):
        row = {"arm": "a7_r4", "split": "train", "accident_class": "LOCA",
               "offline_strict_hit1": False, "offline_strict_hit3": False,
               "offline_set_hit1": False, "offline_region_hit1": False, "offline_r4": True,
               "offline_rank_strict_reported": 8, "first_online_outcome": "timely_wrong_root"}
        group = next(p for p in full_cohort_metrics([row]) if p["cohort"] == "all12")
        self.assertIsNone(group["offline_mrr_strict"])
        self.assertEqual(group["mrr_omitted_approximate_ranks"], 1)


if __name__ == "__main__":
    unittest.main()
