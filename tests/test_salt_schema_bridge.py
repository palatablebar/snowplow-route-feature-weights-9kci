import unittest

from snowplow_route_feats.salt_schema_bridge import SaltSchemaBridgeService


class TestSaltSchemaBridge(unittest.TestCase):
    def test_bridges_v1_units_to_v2_gm2_and_mm(self) -> None:
        bridge = SaltSchemaBridgeService(target_generation="v2")
        res = bridge.bridge_batch(
            [
                {
                    "segment_id": "K100",
                    "source_generation": "v1",
                    "salt_spread_val": 75.0,
                    "salt_unit": "kg/km",
                    "lane_width_m": 3.75,
                    "ice_thickness_val": 0.4,
                    "ice_unit": "cm",
                    "road_temp_c": -10.0,
                }
            ]
        )
        feat = res.items[0]
        self.assertAlmostEqual(feat.salt_rate_gm2, 20.0, places=5)
        self.assertAlmostEqual(feat.ice_film_mm, 4.0, places=5)
        self.assertEqual(feat.brine_prewet_pct, 0.0)
        self.assertTrue(feat.schema_bridged)
        self.assertIn("V1_DRY_SALT_BRIDGED", feat.notes)

    def test_equi_frequency_binning_and_cross_generation_projection(self) -> None:
        bridge = SaltSchemaBridgeService(target_generation="v3")
        res = bridge.bridge_batch(
            [
                {
                    "segment_id": "K101",
                    "source_generation": "v1",
                    "salt_spread_val": 50.0,
                    "salt_unit": "g/m2",
                    "ice_thickness_val": 12.0,
                    "ice_unit": "mm",
                },
                {
                    "segment_id": "K102",
                    "source_generation": "v1",
                    "salt_spread_val": 6.0,
                    "salt_unit": "g/m2",
                    "ice_thickness_val": 0.5,
                    "ice_unit": "mm",
                },
            ]
        )
        high_feat, low_feat = res.items[0], res.items[1]
        self.assertGreater(high_feat.salt_bin, low_feat.salt_bin)
        self.assertGreater(high_feat.ice_bin, low_feat.ice_bin)
        self.assertIn("CROSS_GEN_BRIDGED_v1_TO_v3", high_feat.notes)

    def test_missing_measurements_use_nominal_defaults_with_flags(self) -> None:
        bridge = SaltSchemaBridgeService(target_generation="v2")
        res = bridge.bridge_batch(
            [
                {
                    "segment_id": "K105",
                    "source_generation": "v2",
                    "salt_spread_val": None,
                    "ice_thickness_val": None,
                }
            ]
        )
        feat = res.items[0]
        self.assertTrue(feat.salt_missing)
        self.assertTrue(feat.ice_missing)
        self.assertIn("SALT_FALLBACK_NOMINAL", feat.notes)
        self.assertIn("ICE_FALLBACK_NOMINAL", feat.notes)

    def test_cache_hit_and_invalidation_on_contract_hash_change(self) -> None:
        bridge = SaltSchemaBridgeService(target_generation="v2", contract_hash="hash_v1")
        payload = [{"segment_id": "K200", "source_generation": "v2", "salt_spread_val": 24.0, "ice_thickness_val": 3.0}]
        first = bridge.bridge_batch(payload)
        second = bridge.bridge_batch(payload)
        self.assertEqual(first.cache_misses, 1)
        self.assertEqual(second.cache_hits, 1)
        self.assertEqual(bridge.cache_size, 1)

        bridge.invalidate_cache("hash_v2", target_generation="v3")
        self.assertEqual(bridge.cache_size, 0)
        self.assertEqual(bridge.invalidation_count, 1)
        third = bridge.bridge_batch(payload)
        self.assertEqual(third.cache_misses, 1)
        self.assertEqual(third.items[0].target_generation, "v3")
        self.assertEqual(third.items[0].contract_hash, "hash_v2")

    def test_thermal_salt_demand_increases_with_colder_pavement(self) -> None:
        bridge = SaltSchemaBridgeService(target_generation="v3")
        res = bridge.bridge_batch(
            [
                {"segment_id": "COLD", "source_generation": "v3", "salt_spread_val": 25.0, "ice_thickness_val": 5.0, "road_temp_c": -20.0},
                {"segment_id": "MILD", "source_generation": "v3", "salt_spread_val": 25.0, "ice_thickness_val": 5.0, "road_temp_c": -2.0},
            ]
        )
        self.assertGreater(res.items[0].thermal_salt_demand, res.items[1].thermal_salt_demand)

    def test_rejects_unsupported_generation_and_unknown_unit(self) -> None:
        with self.assertRaises(ValueError):
            SaltSchemaBridgeService(target_generation="v9")
        bridge = SaltSchemaBridgeService(target_generation="v2")
        with self.assertRaises(ValueError):
            bridge.bridge_batch(
                [{"segment_id": "BAD", "source_generation": "v2", "salt_spread_val": 10.0, "salt_unit": "tons/acre"}]
            )


if __name__ == "__main__":
    unittest.main()
