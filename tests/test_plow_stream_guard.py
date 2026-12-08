import math
import unittest

from snowplow_route_feats.plow_stream_guard import (
    PlowStreamGuardService,
    parse_utc_timestamp,
)


class TestPlowStreamGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = PlowStreamGuardService()
        self.infer_ts = "2026-01-18T06:30:00+08:00"

    def test_strict_cutoff_blocks_future_melt_feedback(self) -> None:
        historical = [
            {
                "truck_id": "PLOW-01",
                "segment_id": "K102+400",
                "stake_km": 102.4,
                "obs_ts": "2026-01-18T06:24:00+08:00",
                "salt_spread_val": 24.0,
                "ice_thickness_val": 3.5,
                "moisture_pct": 40.0,
                "grade_pct": 2.5,
                "elevation_m": 1500.0,
            }
        ]
        future = [
            {
                "truck_id": "PLOW-01",
                "segment_id": "K102+900",
                "stake_km": 102.9,
                "obs_ts": "2026-01-18T06:30:01+08:00",
                "salt_spread_val": 88.0,
                "ice_thickness_val": 0.1,
                "melt_feedback_2h": 0.99,
            }
        ]
        res_base = self.guard.guard_stream(historical, self.infer_ts)
        res_with_future = self.guard.guard_stream(historical + future, self.infer_ts)
        self.assertEqual(len(res_base.accepted), 1)
        self.assertEqual(res_base.accepted, res_with_future.accepted)
        self.assertEqual(len(res_with_future.quarantined), 1)
        self.assertEqual(res_with_future.quarantined[0].reason_code, "FUTURE_MELT_FEEDBACK_LEAK")

    def test_strips_future_outcome_fields_on_boundary_record(self) -> None:
        packets = [
            {
                "truck_id": "PLOW-02",
                "segment_id": "K200+000",
                "stake_km": 200.0,
                "obs_ts": "2026-01-18T06:30:00+08:00",
                "salt_spread_val": 30.0,
                "ice_thickness_val": 4.2,
                "melt_feedback_2h": 0.85,
                "post_plow_friction": 0.72,
            }
        ]
        res = self.guard.guard_stream(packets, self.infer_ts)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.stripped_future_fields, 2)
        self.assertIn("FUTURE_OUTCOME_FIELD_STRIPPED", res.accepted[0].reason_codes)

    def test_isolates_missing_sentinels_and_non_finite_values(self) -> None:
        packets = [
            {
                "truck_id": "PLOW-03",
                "segment_id": "K301+100",
                "stake_km": 301.1,
                "obs_ts": "2026-01-18T06:20:00+08:00",
                "salt_spread_val": -999.0,
                "ice_thickness_val": "SENSOR_ERR",
                "moisture_pct": float("nan"),
                "grade_pct": "N/A",
                "elevation_m": math.inf,
            }
        ]
        res = self.guard.guard_stream(packets, self.infer_ts)
        self.assertEqual(len(res.accepted), 1)
        rec = res.accepted[0]
        self.assertIsNone(rec.salt_spread_val)
        self.assertIsNone(rec.ice_thickness_val)
        self.assertIsNone(rec.moisture_pct)
        self.assertIsNone(rec.grade_pct)
        self.assertIsNone(rec.elevation_m)
        self.assertEqual(res.sentinel_isolated_count, 5)
        self.assertIn("SENSOR_SENTINEL_ISOLATED", rec.reason_codes)

    def test_timezone_equivalence_utc_z_and_plus8(self) -> None:
        epoch_z = parse_utc_timestamp("2026-01-17T22:30:00Z")
        epoch_bj = parse_utc_timestamp("2026-01-18T06:30:00+08:00")
        self.assertAlmostEqual(epoch_z, epoch_bj, places=6)

    def test_deduplicates_identical_key_by_highest_seq_no(self) -> None:
        packets = [
            {
                "truck_id": "PLOW-04",
                "segment_id": "K410+000",
                "stake_km": 410.0,
                "obs_ts": "2026-01-18T06:25:00+08:00",
                "seq_no": 10,
                "salt_spread_val": 14.0,
            },
            {
                "truck_id": "PLOW-04",
                "segment_id": "K410+000",
                "stake_km": 410.0,
                "obs_ts": "2026-01-17T22:25:00Z",
                "seq_no": 12,
                "salt_spread_val": 26.5,
            },
        ]
        res = self.guard.guard_stream(packets, self.infer_ts)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.dedup_dropped_count, 1)
        self.assertAlmostEqual(res.accepted[0].salt_spread_val or 0.0, 26.5)

    def test_quarantines_malformed_keys_and_expired_window(self) -> None:
        guarded = PlowStreamGuardService(max_lookback_sec=600.0)
        packets = [
            {
                "truck_id": "",
                "segment_id": "K001",
                "stake_km": 1.0,
                "obs_ts": "2026-01-18T06:25:00+08:00",
            },
            {
                "truck_id": "PLOW-05",
                "segment_id": "K002",
                "stake_km": 2.0,
                "obs_ts": "2026-01-18T05:50:00+08:00",
            },
        ]
        res = guarded.guard_stream(packets, self.infer_ts)
        self.assertEqual(len(res.accepted), 0)
        codes = [q.reason_code for q in res.quarantined]
        self.assertEqual(codes, ["MALFORMED_STREAM_KEY", "EXPIRED_TELEMETRY_WINDOW"])


if __name__ == "__main__":
    unittest.main()
