import unittest

from run_generalization import Spec, Trace, cache_at, monitor, summary


class GeneralizationTest(unittest.TestCase):
    spec = Spec(10, 10, 2, 3.0, 60, 6)

    def test_shift_starts_at_first_of_two_and_confirmation_uses_no_future(self):
        values = [(0.0,)] * 10 + [(10.0,)] + [(20.0,)] * 7
        full = Trace("x", "x", "FLB", 95, list(range(0, 180, 10)), values)
        truncated = Trace("x", "x", "FLB", 95, full.times[:12], values[:12])
        scores, alarms = monitor(full, self.spec, [1.0])
        _, partial_alarms = monitor(truncated, self.spec, [1.0])
        self.assertEqual(alarms[0], (10, 11))
        self.assertEqual(partial_alarms, [(10, 11)])
        self.assertIsNotNone(cache_at(scores, 10, ["X"], self.spec))

    def test_gap_restarts_warmup_and_blocks_incomplete_windows(self):
        times = list(range(0, 120, 10)) + list(range(1000, 1200, 10))
        values = [(0.0,)] * 10 + [(10.0,)] + [(20.0,)] * (len(times) - 11)
        trace = Trace("x", "x", "NORMAL", None, times, values)
        scores, alarms = monitor(trace, self.spec, [0.1])
        self.assertEqual(alarms, [(10, 11)])
        self.assertNotIn(21, scores)
        self.assertIn(22, scores)
        self.assertIsNone(cache_at(scores, 10, ["X"], self.spec))

    def test_first_alarm_before_onset_is_miss_even_with_later_alarm(self):
        case = {
            "fault_code": "OTHER_NON_FLB", "group_id": "a", "onset_s": 200.0,
            "alarms": [{"ranked": True, "no_graph_r4": False, "a7_600s_r4": True}],
            "first_alarm": {"state": "insufficient_contiguous_samples", "anchor_s": 190, "confirmed_s": 210},
            "first_post_onset_alarm": {"state": "insufficient_contiguous_samples", "anchor_s": 220},
            "known_onset": {"state": "no_anchor"},
        }
        result = summary([case], self.spec)
        self.assertEqual(result["detection"]["faults_with_early_first_alarm"], 1)
        self.assertEqual(result["detection"]["faults_with_timely_first_alarm"], 0)
        self.assertEqual(result["r4"]["a7_600s_r4"]["non_flb_traces_triggered"], 1)
        self.assertEqual(result["independent_flb_positive_status"], "no_positive_trajectories")

    def test_ramp_is_not_anomaly_in_linear_signal(self):
        trace = Trace("x", "x", "NORMAL", None, list(range(0, 200, 10)),
                      [(i * 2.0,) for i in range(20)])
        scores, alarms = monitor(trace, self.spec, [1.0])
        self.assertEqual(list(scores.values()), [[0.0]] * 10)
        self.assertEqual(alarms, [])


if __name__ == "__main__":
    unittest.main()
