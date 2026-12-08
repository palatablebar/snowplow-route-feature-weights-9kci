import math
import unittest

from snowplow_route_feats.corridor_welford_stat import (
    CorridorWelfordStatService,
    WelfordAccumulatorState,
    decimal_reference_variance,
)


class TestCorridorWelfordStat(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CorridorWelfordStatService(eps=1e-8)

    def test_high_offset_and_zero_variance_stability(self) -> None:
        obs = [
            {"segment_id": f"SEG-{i}", "moisture_pct": 55.0, "grade_pct": 2.0, "elevation_m": 1e6 + 1e-3 * i}
            for i in range(6)
        ]
        report = self.svc.compute_corridor_stats("G6-JINGZANG", obs)
        elev_summary = report.summaries["elevation_m"]
        ref_mean, ref_var = decimal_reference_variance([1e6 + 1e-3 * i for i in range(6)])
        self.assertGreater(elev_summary.variance, 0.0)
        self.assertAlmostEqual(elev_summary.mean, ref_mean, places=6)
        self.assertAlmostEqual(elev_summary.variance, ref_var, places=9)

        moist_summary = report.summaries["moisture_pct"]
        self.assertTrue(moist_summary.zero_variance)
        self.assertIn("ZERO_VARIANCE_CHANNEL", moist_summary.reason_codes)
        for row in report.standardized_rows:
            self.assertEqual(row["moisture_pct_z"], 0.0)
            self.assertEqual(row["grade_pct_z"], 0.0)

    def test_parallel_welford_merge_matches_single_pass(self) -> None:
        vals = [12.3, 18.7, 15.1, 22.9, 19.4, 14.0, 27.2]
        full = WelfordAccumulatorState()
        for v in vals:
            self.svc.update_state(full, v)

        left = WelfordAccumulatorState()
        right = WelfordAccumulatorState()
        for v in vals[:3]:
            self.svc.update_state(left, v)
        for v in vals[3:]:
            self.svc.update_state(right, v)
        merged = self.svc.merge_states(left, right)

        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=10)
        self.assertAlmostEqual(merged.m2, full.m2, places=10)

    def test_empty_channel_returns_safe_summary(self) -> None:
        obs = [{"segment_id": "SEG-EMPTY", "moisture_pct": None, "grade_pct": None, "elevation_m": None}]
        report = self.svc.compute_corridor_stats("G11-HEDA", obs)
        summary = report.summaries["moisture_pct"]
        self.assertEqual(summary.count, 0)
        self.assertTrue(summary.zero_variance)
        self.assertIn("EMPTY_STAT_CHANNEL", summary.reason_codes)
        self.assertEqual(report.standardized_rows[0]["moisture_pct_z"], 0.0)
        self.assertEqual(report.standardized_rows[0]["missing_channels"], ["moisture_pct", "grade_pct", "elevation_m"])

    def test_matches_decimal_oracle_on_clustered_moisture(self) -> None:
        values = [41.2, 44.8, 39.5, 42.1, 43.0, 40.7]
        obs = [{"segment_id": f"M-{i}", "moisture_pct": v, "grade_pct": 1.5, "elevation_m": 1200.0} for i, v in enumerate(values)]
        report = self.svc.compute_corridor_stats("G30-LIANHUO", obs)
        ref_mean, ref_var = decimal_reference_variance(values)
        self.assertAlmostEqual(report.summaries["moisture_pct"].mean, ref_mean, places=9)
        self.assertAlmostEqual(report.summaries["moisture_pct"].variance, ref_var, places=9)

    def test_rejects_non_finite_values_in_direct_update(self) -> None:
        state = WelfordAccumulatorState()
        with self.assertRaises(ValueError):
            self.svc.update_state(state, math.nan)
        with self.assertRaises(ValueError):
            self.svc.update_state(state, math.inf)

    def test_merge_with_empty_side_preserves_non_empty(self) -> None:
        non_empty = WelfordAccumulatorState()
        self.svc.update_state(non_empty, 10.0)
        self.svc.update_state(non_empty, 20.0)
        empty = WelfordAccumulatorState()
        m1 = self.svc.merge_states(empty, non_empty)
        m2 = self.svc.merge_states(non_empty, empty)
        self.assertAlmostEqual(m1.mean, 15.0)
        self.assertAlmostEqual(m2.m2, 50.0)


if __name__ == "__main__":
    unittest.main()
