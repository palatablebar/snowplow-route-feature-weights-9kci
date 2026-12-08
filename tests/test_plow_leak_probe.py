import unittest

from snowplow_route_feats.plow_leak_probe import PlowLeakProbeService, compute_psi


class TestPlowLeakProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = PlowLeakProbeService(psi_alert_threshold=0.25)

    def test_empty_eval_slice_safe_handling(self) -> None:
        report = self.probe.evaluate_slices(
            [
                {
                    "slice_id": "empty_ramp",
                    "baseline_bins": [],
                    "current_bins": [],
                    "wx_tiers": [],
                    "ood_flags": [],
                }
            ]
        )
        self.assertEqual(report.overall_status, "EMPTY_EVAL_SLICE")
        self.assertEqual(report.empty_slice_count, 1)
        self.assertEqual(report.slice_metrics[0].status, "EMPTY_EVAL_SLICE")
        self.assertEqual(report.slice_metrics[0].psi, 0.0)

    def test_zero_total_bin_counts_return_empty_status_without_zero_division(self) -> None:
        psi, status = compute_psi([0, 0, 0], [10, 20, 30])
        self.assertEqual(psi, 0.0)
        self.assertEqual(status, "EMPTY_EVAL_SLICE")
        empty_report = self.probe.evaluate_slices([])
        self.assertEqual(empty_report.overall_status, "EMPTY_EVAL_SLICE")

    def test_detects_psi_drift_alert_on_shifted_distribution(self) -> None:
        report = self.probe.evaluate_slices(
            [
                {
                    "slice_id": "shifted_corridor",
                    "baseline_bins": [45, 35, 12, 5, 3],
                    "current_bins": [4, 8, 22, 34, 32],
                    "wx_tiers": ["CORRIDOR_BASELINE", "NEIGHBOR_STAKE"],
                    "ood_flags": [True, False],
                }
            ]
        )
        self.assertEqual(report.overall_status, "DRIFT_ALERT")
        self.assertEqual(report.drift_alert_count, 1)
        self.assertGreater(report.slice_metrics[0].psi, 0.25)
        self.assertEqual(report.slice_metrics[0].ood_rejection_rate, 0.5)

    def test_identical_distributions_yield_near_zero_psi(self) -> None:
        psi, status = compute_psi([20, 30, 25, 15, 10], [40, 60, 50, 30, 20])
        self.assertEqual(status, "OK")
        self.assertAlmostEqual(psi, 0.0, places=9)

    def test_temporal_counterfactual_verifies_zero_leakage(self) -> None:
        def safe_builder(records: list[dict]) -> tuple[float, ...]:
            valid = [r for r in records if r["obs_ts"] <= 1000]
            return (float(len(valid)), sum(float(r["salt"]) for r in valid))

        def leaky_builder(records: list[dict]) -> tuple[float, ...]:
            return (float(len(records)), sum(float(r["salt"]) for r in records))

        hist = [{"obs_ts": 900, "salt": 18.0}, {"obs_ts": 950, "salt": 22.0}]
        fut = [{"obs_ts": 1050, "salt": 99.0}]

        safe_res = self.probe.verify_temporal_counterfactual(safe_builder, hist, fut)
        leaky_res = self.probe.verify_temporal_counterfactual(leaky_builder, hist, fut)
        self.assertTrue(safe_res.passed)
        self.assertEqual(safe_res.max_abs_diff, 0.0)
        self.assertFalse(leaky_res.passed)
        self.assertEqual(leaky_res.status, "TEMPORAL_LEAKAGE_DETECTED")

    def test_coverage_ratios_and_leak_blocked_precedence(self) -> None:
        report = self.probe.evaluate_slices(
            [
                {
                    "slice_id": "healthy_slice",
                    "baseline_bins": [25, 25, 25, 25],
                    "current_bins": [24, 26, 25, 25],
                    "wx_tiers": ["LIVE_STATION", "LIVE_STATION", "NEIGHBOR_STAKE", "CORRIDOR_BASELINE"],
                    "ood_flags": [False, False, False, True],
                    "leak_violations": 0,
                },
                {
                    "slice_id": "leaky_slice",
                    "baseline_bins": [25, 25, 25, 25],
                    "current_bins": [25, 25, 25, 25],
                    "wx_tiers": ["LIVE_STATION"],
                    "ood_flags": [False],
                    "leak_violations": 2,
                },
            ]
        )
        self.assertEqual(report.overall_status, "LEAK_BLOCKED")
        self.assertEqual(report.total_leak_violations, 2)
        self.assertAlmostEqual(report.slice_metrics[0].live_coverage_ratio, 0.5)
        self.assertAlmostEqual(report.slice_metrics[0].neighbor_fallback_ratio, 0.25)
        self.assertAlmostEqual(report.slice_metrics[0].baseline_fallback_ratio, 0.25)


if __name__ == "__main__":
    unittest.main()
