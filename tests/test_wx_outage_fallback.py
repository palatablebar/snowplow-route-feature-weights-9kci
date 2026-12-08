import unittest

from snowplow_route_feats.wx_outage_fallback import (
    TIER_CORRIDOR_BASELINE,
    TIER_LIVE_STATION,
    TIER_NEIGHBOR_STAKE,
    WxOutageFallbackService,
    compute_ece_bins,
    temperature_scaled_sigmoid,
)


class TestWxOutageFallback(unittest.TestCase):
    def setUp(self) -> None:
        self.baselines = {
            "G6-JINGZANG": {
                "seasons": {
                    "deep_winter": {
                        "air_temp_c": -14.5,
                        "air_temp_std": 5.0,
                        "road_temp_c": -16.8,
                        "road_temp_std": 4.8,
                        "humidity_pct": 64.0,
                        "humidity_std": 14.0,
                        "wind_mps": 9.4,
                        "wind_std": 4.1,
                        "precip_mm_h": 2.6,
                        "precip_std": 1.8,
                    }
                }
            }
        }
        self.svc = WxOutageFallbackService(baselines=self.baselines, max_staleness_sec=900.0, max_neighbor_km=18.0)
        self.infer_ts = "2026-01-18T06:30:00+08:00"

    def test_tier1_live_station_selected_when_fresh_and_healthy(self) -> None:
        res = self.svc.resolve_batch(
            queries=[{"segment_id": "K102", "corridor_id": "G6-JINGZANG", "stake_km": 102.0, "elevation_m": 1400.0, "primary_station_id": "WX-102"}],
            stations=[
                {
                    "station_id": "WX-102",
                    "corridor_id": "G6-JINGZANG",
                    "stake_km": 102.0,
                    "elevation_m": 1400.0,
                    "obs_ts": "2026-01-18T06:26:00+08:00",
                    "status": "ONLINE",
                    "air_temp_c": -13.5,
                    "road_temp_c": -15.2,
                    "humidity_pct": 66.0,
                    "wind_mps": 8.2,
                    "precip_mm_h": 2.1,
                }
            ],
            infer_ts=self.infer_ts,
        )
        reading = res.readings[0]
        self.assertEqual(reading.source_tier, TIER_LIVE_STATION)
        self.assertEqual(reading.source_station_id, "WX-102")
        self.assertFalse(reading.baseline_stale_flag)

    def test_tier2_neighbor_stake_with_elevation_lapse_adjustment(self) -> None:
        res = self.svc.resolve_batch(
            queries=[{"segment_id": "K106", "corridor_id": "G6-JINGZANG", "stake_km": 106.0, "elevation_m": 1600.0, "primary_station_id": "WX-106"}],
            stations=[
                {
                    "station_id": "WX-106",
                    "corridor_id": "G6-JINGZANG",
                    "stake_km": 106.0,
                    "elevation_m": 1600.0,
                    "obs_ts": "2026-01-18T05:00:00+08:00",
                    "status": "COMM_TIMEOUT",
                    "air_temp_c": -14.0,
                    "road_temp_c": -16.0,
                    "humidity_pct": 65.0,
                    "wind_mps": 8.0,
                    "precip_mm_h": 2.0,
                },
                {
                    "station_id": "WX-102",
                    "corridor_id": "G6-JINGZANG",
                    "stake_km": 102.0,
                    "elevation_m": 1400.0,
                    "obs_ts": "2026-01-18T06:25:00+08:00",
                    "status": "ONLINE",
                    "air_temp_c": -13.0,
                    "road_temp_c": -15.0,
                    "humidity_pct": 65.0,
                    "wind_mps": 8.0,
                    "precip_mm_h": 2.0,
                },
            ],
            infer_ts=self.infer_ts,
        )
        reading = res.readings[0]
        self.assertEqual(reading.source_tier, TIER_NEIGHBOR_STAKE)
        self.assertAlmostEqual(reading.air_temp_c, -13.0 - 0.0065 * 200.0, places=4)
        self.assertIn("WX_TIER2_NEIGHBOR_FALLBACK", reading.reason_codes)

    def test_ood_weather_reading_rejected_and_falls_back(self) -> None:
        res = self.svc.resolve_batch(
            queries=[{"segment_id": "K108", "corridor_id": "G6-JINGZANG", "stake_km": 108.0, "elevation_m": 1450.0, "primary_station_id": "WX-OOD"}],
            stations=[
                {
                    "station_id": "WX-OOD",
                    "corridor_id": "G6-JINGZANG",
                    "stake_km": 108.0,
                    "elevation_m": 1450.0,
                    "obs_ts": "2026-01-18T06:28:00+08:00",
                    "status": "ONLINE",
                    "air_temp_c": 92.4,
                    "road_temp_c": -16.0,
                    "humidity_pct": 185.0,
                    "wind_mps": 120.0,
                    "precip_mm_h": 2.0,
                }
            ],
            infer_ts=self.infer_ts,
        )
        reading = res.readings[0]
        self.assertEqual(reading.source_tier, TIER_CORRIDOR_BASELINE)
        self.assertEqual(reading.ood_rejected_stations, ("WX-OOD",))
        self.assertIn("OOD_WX_READING_REJECTED", reading.reason_codes)
        self.assertTrue(reading.baseline_stale_flag)

    def test_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        logits = [3.5, 3.2, -3.5, 2.8, -2.5, 2.2]
        labels = [1, 0, 0, 1, 0, 0]
        uncal = [temperature_scaled_sigmoid(x, temperature=0.35) for x in logits]
        cal = [temperature_scaled_sigmoid(x, temperature=1.8) for x in logits]
        self.assertLess(compute_ece_bins(cal, labels), compute_ece_bins(uncal, labels))

    def test_future_station_timestamp_is_never_trusted(self) -> None:
        res = self.svc.resolve_batch(
            queries=[{"segment_id": "K112", "corridor_id": "G6-JINGZANG", "stake_km": 112.0, "elevation_m": 1400.0, "primary_station_id": "WX-FUT"}],
            stations=[
                {
                    "station_id": "WX-FUT",
                    "corridor_id": "G6-JINGZANG",
                    "stake_km": 112.0,
                    "elevation_m": 1400.0,
                    "obs_ts": "2026-01-18T07:00:00+08:00",
                    "status": "ONLINE",
                    "air_temp_c": -14.0,
                    "road_temp_c": -16.0,
                    "humidity_pct": 65.0,
                    "wind_mps": 9.0,
                    "precip_mm_h": 2.0,
                }
            ],
            infer_ts=self.infer_ts,
        )
        self.assertEqual(res.readings[0].source_tier, TIER_CORRIDOR_BASELINE)
        self.assertIn("STATION_FUTURE_TS", res.readings[0].reason_codes)

    def test_cache_invalidation_updates_contract_hash(self) -> None:
        query = [{"segment_id": "K102", "corridor_id": "G6-JINGZANG", "stake_km": 102.0, "elevation_m": 1400.0, "primary_station_id": "WX-MISS"}]
        r1 = self.svc.resolve_batch(query, [], self.infer_ts)
        self.assertEqual(self.svc.cache_size, 1)
        self.svc.invalidate_cache("new_wx_hash", ood_energy_threshold=4.5, temperature_scale=1.6)
        self.assertEqual(self.svc.cache_size, 0)
        self.assertEqual(self.svc.invalidation_count, 1)
        r2 = self.svc.resolve_batch(query, [], self.infer_ts)
        self.assertEqual(r2.contract_hash, "new_wx_hash")
        self.assertNotEqual(r1.contract_hash, r2.contract_hash)


if __name__ == "__main__":
    unittest.main()
