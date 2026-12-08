"""Regression tests for the feature-frame correction requested on 2026-12-08.

Covers the four acceptance invariants:

1. Salt/ice features converted to common units are binned with the active
   recommendation contract edges directly — bins never drift with the
   reporting vehicle generation (old v1 truck vs new v3 truck).
2. The broken ice-probe segment on the coldest corridor stays in the frame and
   participates via weather; its evidence reliability is weather-modulated
   but always ``< 1``, so with identical road condition and thickness the
   missing-measurement segment receives a strictly lower weight than the
   measured segment.
3. Retrying the same feature frame does not append duplicate ledger rows
   (content-derived idempotency key, DB unique constraint).
4. A probe-recovery recompute is recorded as a separate
   ``ICE_PROBE_RECOVERY_RECOMPUTE`` ledger event; retries of that recompute are
   themselves idempotent.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from snowplow_route_feats.api_server import create_http_server
from snowplow_route_feats.feat_pipeline import PipelineSettings, SnowplowFeaturePipeline
from snowplow_route_feats.frame_weighting import (
    IceProbeWeightPolicy,
    gated_softmax_weights,
)
from snowplow_route_feats.salt_schema_bridge import SaltSchemaBridgeService
from snowplow_route_feats.winter_feat_audit import WinterFeatAuditService


REPO_ROOT = Path(__file__).resolve().parents[1]
INFER_TS = "2026-01-18T06:30:00+08:00"


def make_settings(tmp_dir: Path) -> PipelineSettings:
    return PipelineSettings(
        db_path=tmp_dir / "feature_frame.sqlite3",
        policy_path=REPO_ROOT / "configs" / "plow_feat_policy.json",
        baseline_path=REPO_ROOT / "configs" / "corridor_baselines.json",
        audit_export_path=tmp_dir / "audit_snapshot.json",
    )


def equal_value_batches(*, road_temp_c: float, ice_value: float = 2.5,
                         ice_unit: str = "mm", ice_missing: bool = False,
                         schema_version: str = "v2") -> list[dict]:
    """One dispatch with two segments sharing weather and canonical thickness.

    SEG-MEAS reports a real ice reading equal to the bridge nominal fill
    (2.5 mm for the v2 target edges); SEG-MISS carries the broken probe
    sentinel unless ``ice_missing=False`` for the recovery scenario.
    """
    miss_ice = "SENSOR_ERR" if ice_missing else ice_value
    miss_unit = ice_unit if not ice_missing else "cm" if ice_unit == "cm" else "mm"
    return [
        {
            "dispatch_id": "DISP-EQ",
            "corridor_id": "G6-JINGZANG",
            "season_band": "deep_winter",
            "schema_version": schema_version,
            "records": [
                {
                    "truck_id": "PLOW-NEW",
                    "segment_id": "SEG-MEAS",
                    "stake_km": 100.0,
                    "obs_ts": "2026-01-18T06:25:00+08:00",
                    "seq_no": 1,
                    "salt_spread_val": 20.0,
                    "salt_unit": "g/m2",
                    "lane_width_m": 3.75,
                    "ice_thickness_val": ice_value,
                    "ice_unit": ice_unit,
                    "moisture_pct": 50.0,
                    "grade_pct": 2.0,
                    "elevation_m": 1200.0,
                    "station_id": "WX-EQ",
                },
                {
                    "truck_id": "PLOW-OLD",
                    "segment_id": "SEG-MISS",
                    "stake_km": 100.5,
                    "obs_ts": "2026-01-18T06:25:30+08:00",
                    "seq_no": 2,
                    "salt_spread_val": 20.0,
                    "salt_unit": "g/m2",
                    "lane_width_m": 3.75,
                    "ice_thickness_val": miss_ice,
                    "ice_unit": miss_unit,
                    "moisture_pct": 50.0,
                    "grade_pct": 2.0,
                    "elevation_m": 1200.0,
                    "station_id": "WX-EQ",
                },
            ],
        }
    ]


def equal_value_stations(road_temp_c: float) -> list[dict]:
    return [
        {
            "station_id": "WX-EQ",
            "corridor_id": "G6-JINGZANG",
            "stake_km": 100.2,
            "elevation_m": 1200.0,
            "obs_ts": "2026-01-18T06:26:00+08:00",
            "status": "ONLINE",
            "air_temp_c": road_temp_c + 2.0,
            "road_temp_c": road_temp_c,
            "humidity_pct": 64.0,
            "wind_mps": 9.0,
            "precip_mm_h": 2.5,
        }
    ]


def segment_rows(frame: dict) -> dict[str, dict]:
    return {row["segment_id"]: row for row in frame["frame_segments"]}


class TestCanonicalBinsDoNotDriftWithVehicleGeneration(unittest.TestCase):
    def test_same_converted_values_share_target_bins_across_generations(self) -> None:
        bridge = SaltSchemaBridgeService(target_generation="v2")
        result = bridge.bridge_batch(
            [
                {
                    "segment_id": "OLD-V1-TRUCK",
                    "source_generation": "v1",
                    "salt_spread_val": 82.5,
                    "salt_unit": "kg/km",
                    "lane_width_m": 3.75,  # 82.5 / 3.75 = 22.0 g/m2
                    "ice_thickness_val": 2.5,
                    "ice_unit": "cm",  # 25.0 mm
                },
                {
                    "segment_id": "NEW-V2-TRUCK",
                    "source_generation": "v2",
                    "salt_spread_val": 22.0,
                    "salt_unit": "g/m2",
                    "ice_thickness_val": 25.0,
                    "ice_unit": "mm",
                },
                {
                    "segment_id": "NEW-V3-TRUCK",
                    "source_generation": "v3",
                    "salt_spread_val": 0.022,
                    "salt_unit": "kg/m2",  # *1000 = 22.0 g/m2
                    "ice_thickness_val": 25.0,
                    "ice_unit": "mm",
                },
            ]
        )
        for feat in result.items:
            self.assertAlmostEqual(feat.salt_rate_gm2, 22.0, places=6)
            self.assertAlmostEqual(feat.ice_film_mm, 25.0, places=6)
        bin_pairs = {(f.salt_bin, f.ice_bin) for f in result.items}
        self.assertEqual(bin_pairs, {(2, 4)})
        # Canonical v2 edges: salt (0,10,18,28,...) -> 22 is bin 2;
        # ice (0,1,2.5,5,9,20) -> 25 is above the last edge -> bin 4.
        self.assertEqual(result.items[0].salt_bin, result.items[1].salt_bin)
        self.assertEqual(result.items[0].ice_bin, result.items[2].ice_bin)

    def test_boundary_values_binned_directly_on_target_edges(self) -> None:
        bridge = SaltSchemaBridgeService(target_generation="v2")
        result = bridge.bridge_batch(
            [
                {
                    "segment_id": "v1-boundary",
                    "source_generation": "v1",
                    "salt_spread_val": 82.5,
                    "salt_unit": "kg/km",
                    "lane_width_m": 3.75,
                    "ice_thickness_val": 0.25,
                    "ice_unit": "cm",  # exactly 2.5 mm = a v2 ice edge
                },
                {
                    "segment_id": "v2-boundary",
                    "source_generation": "v2",
                    "salt_spread_val": 22.0,
                    "salt_unit": "g/m2",
                    "ice_thickness_val": 2.5,
                    "ice_unit": "mm",
                },
            ]
        )
        old, new = result.items
        self.assertEqual((old.salt_bin, old.ice_bin), (2, 2))
        self.assertEqual((new.salt_bin, new.ice_bin), (2, 2))
        self.assertEqual(old.salt_bin, new.salt_bin)
        self.assertEqual(old.ice_bin, new.ice_bin)
        # Source-edge quantiles remain available as diagnostics only.
        self.assertIsNotNone(old.source_quantile_position_salt)
        self.assertIn("CROSS_GEN_BRIDGED_v1_TO_v2", old.notes)

    def test_frame_interface_compares_old_and_new_truck_segments_on_same_bins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=make_settings(Path(tmp)))
            old_batch = equal_value_batches(road_temp_c=-12.0, schema_version="v1")
            # Old v1 truck reports native kg/km and cm; converted values are
            # 82.5/3.75 = 22.0 g/m2 and 0.25 cm = 2.5 mm.
            old_batch[0]["dispatch_id"] = "DISP-OLD-V1"
            old_batch[0]["records"][0].update(
                salt_spread_val=82.5, salt_unit="kg/km",
                ice_thickness_val=0.25, ice_unit="cm",
            )
            old_batch[0]["records"][1].update(
                salt_spread_val=82.5, salt_unit="kg/km",
                ice_thickness_val="SENSOR_ERR", ice_unit="cm",
            )
            new_batch = equal_value_batches(road_temp_c=-12.0, schema_version="v3")
            # New v3 truck reports the same physical values natively.
            new_batch[0]["dispatch_id"] = "DISP-NEW-V3"
            new_batch[0]["records"][0].update(
                salt_spread_val=22.0, salt_unit="g/m2",
                ice_thickness_val=2.5, ice_unit="mm",
            )
            new_batch[0]["records"][1].update(
                salt_spread_val=22.0, salt_unit="g/m2",
                ice_thickness_val=2.5, ice_unit="mm",
            )
            stations = equal_value_stations(-12.0)
            frame = pipeline.build_feature_frames(
                route_batches=[old_batch[0], new_batch[0]],
                stations=stations,
                infer_ts=INFER_TS,
            )
            old_rows = [r for r in frame["frame_segments"] if r["dispatch_id"] == "DISP-OLD-V1"]
            new_rows = [r for r in frame["frame_segments"] if r["dispatch_id"] == "DISP-NEW-V3"]
            old_meas = next(r for r in old_rows if r["segment_id"] == "SEG-MEAS")
            new_meas = next(r for r in new_rows if r["segment_id"] == "SEG-MEAS")
            self.assertAlmostEqual(old_meas["salt_rate_gm2"], 22.0, places=6)
            self.assertAlmostEqual(new_meas["salt_rate_gm2"], 22.0, places=6)
            self.assertAlmostEqual(old_meas["ice_film_mm"], 2.5, places=6)
            self.assertAlmostEqual(new_meas["ice_film_mm"], 2.5, places=6)
            self.assertEqual(old_meas["salt_bin"], new_meas["salt_bin"])
            self.assertEqual(old_meas["ice_bin"], new_meas["ice_bin"])
            self.assertEqual(old_meas["vehicle_schema_generation"], "v1")
            self.assertEqual(new_meas["vehicle_schema_generation"], "v3")
            self.assertEqual(frame["schema_generation"], "v2")


class TestMissingIceWeatherWeighting(unittest.TestCase):
    def test_missing_probe_segment_weighed_below_equal_measured_segment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=make_settings(Path(tmp)))
            batches = equal_value_batches(road_temp_c=-12.0, ice_missing=True)
            frame = pipeline.build_feature_frames(
                route_batches=batches,
                stations=equal_value_stations(-12.0),
                infer_ts=INFER_TS,
            )
            rows = segment_rows(frame)
            measured = rows["SEG-MEAS"]
            missing = rows["SEG-MISS"]

            # The broken segment is retained (no whole-segment masking).
            route_result = frame["packed_batch"]["route_results"][0]
            self.assertEqual(route_result["valid_segments"], 2)
            self.assertFalse(route_result["all_masked"])
            self.assertTrue(missing["ice_missing"])
            self.assertFalse(measured["ice_missing"])

            # Evidence reliability: measured full, missing strictly discounted.
            self.assertEqual(measured["measurement_reliability"], 1.0)
            self.assertLess(missing["measurement_reliability"], 1.0)
            self.assertGreater(missing["measurement_reliability"], 0.0)

            # Equal road condition + equal canonical thickness -> equal risk
            # logits; the reliability gate makes the missing weight strictly lower.
            self.assertAlmostEqual(
                measured["risk_priority_logit"], missing["risk_priority_logit"], places=6
            )
            self.assertLess(missing["weight"], measured["weight"])
            self.assertLess(
                route_result["attention_weights"][1],
                route_result["attention_weights"][0],
            )
            # Route-level plain weight list agrees with the packed attention.
            route_detail = frame["routes"][0]
            self.assertEqual(route_detail["segment_weights"], [measured["weight"], missing["weight"]])
            self.assertIn("ICE_PROBE_MISSING_WEIGHT_DISCOUNTED", missing["reason_codes"])
            # Weights form a distribution over the two active segments.
            self.assertAlmostEqual(
                route_result["attention_weights"][0] + route_result["attention_weights"][1],
                1.0,
                places=8,
            )

    def test_weather_participates_in_missing_reliability_and_weight(self) -> None:
        def build_at(temp_c: float) -> tuple[dict, dict]:
            with tempfile.TemporaryDirectory() as tmp:
                pipeline = SnowplowFeaturePipeline(settings=make_settings(Path(tmp)))
                frame = pipeline.build_feature_frames(
                    route_batches=equal_value_batches(road_temp_c=temp_c, ice_missing=True),
                    stations=equal_value_stations(temp_c),
                    infer_ts=INFER_TS,
                )
                rows = segment_rows(frame)
                return rows["SEG-MEAS"], rows["SEG-MISS"]

            # The TemporaryDirectory context exits here; values are plain dicts.

        cold_meas, cold_miss = build_at(-30.0)
        mild_meas, mild_miss = build_at(-2.0)

        # Ordering invariant holds at every weather severity.
        self.assertLess(cold_miss["weight"], cold_meas["weight"])
        self.assertLess(mild_miss["weight"], mild_meas["weight"])

        # Colder weather + high-confidence resolved weather lifts the missing
        # segment's reliability and its normalized share (dark-ice risk kept
        # audible), without ever reaching the measured segment's weight.
        self.assertGreater(
            cold_miss["measurement_reliability"], mild_miss["measurement_reliability"]
        )
        self.assertGreater(cold_miss["weight"], mild_miss["weight"])
        self.assertGreater(cold_miss["weather_ice_risk_mm"], mild_miss["weather_ice_risk_mm"])
        self.assertAlmostEqual(cold_miss["cold_severity"], 1.0, places=4)
        self.assertLess(mild_miss["cold_severity"], 0.2)
        # The configured cap is a hard bound below full measurement reliability.
        self.assertLessEqual(cold_miss["measurement_reliability"], 0.8 + 1e-9)

    def test_reliability_policy_rejects_cap_at_or_above_full(self) -> None:
        with self.assertRaises(ValueError):
            IceProbeWeightPolicy(missing_reliability_cap=1.0)
        with self.assertRaises(ValueError):
            IceProbeWeightPolicy(missing_reliability_floor=0.9, missing_reliability_cap=0.8)

    def test_gated_softmax_reference_matches_ordering_identity(self) -> None:
        weights = gated_softmax_weights([2.0, 2.0], [1.0, 0.5], temperature=1.35)
        self.assertAlmostEqual(sum(weights), 1.0, places=9)
        self.assertGreater(weights[0], weights[1])
        self.assertAlmostEqual(weights[1] / weights[0], 0.5, places=9)


class TestLedgerIdempotencyAndProbeRecovery(unittest.TestCase):
    def test_audit_service_idempotent_key_returns_original_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "audit.sqlite3"
            audit = WinterFeatAuditService(db_path, contract_hash="h1")
            first = audit.record_event(
                "FEATURE_FRAME_BUILT", "D1", "G6", 1, "h1",
                idempotency_key="FRAME:abc:D1:G6", payload={"n": 1},
            )
            second = audit.record_event(
                "FEATURE_FRAME_BUILT", "D1", "G6", 1, "h1",
                idempotency_key="FRAME:abc:D1:G6", payload={"n": 1},
            )
            self.assertEqual(audit.summarize().total_entries, 1)
            self.assertEqual(second.seq_id, first.seq_id)
            self.assertEqual(second.entry_hash, first.entry_hash)
            self.assertEqual(second.idempotency_key, "FRAME:abc:D1:G6")
            # A different key is a genuine new link.
            audit.record_event(
                "FEATURE_FRAME_BUILT", "D1", "G6", 1, "h1",
                idempotency_key="FRAME:def:D1:G6",
            )
            self.assertEqual(audit.summarize().total_entries, 2)
            self.assertTrue(audit.verify_chain().valid)

    def test_audit_schema_migration_adds_idempotency_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_audit.sqlite3"
            # Simulate a ledger database created by the previous release.
            with sqlite3.connect(str(db_path)) as conn:
                conn.execute(
                    """
                    CREATE TABLE winter_audit_ledger (
                        seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_type TEXT NOT NULL,
                        dispatch_id TEXT NOT NULL,
                        corridor_id TEXT NOT NULL,
                        contract_version INTEGER NOT NULL,
                        contract_hash TEXT NOT NULL,
                        wx_tier TEXT NOT NULL,
                        reason_codes_json TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            audit = WinterFeatAuditService(db_path, contract_hash="h1")
            entry = audit.record_event(
                "FEATURE_FRAME_BUILT", "D-LEGACY", "G6", 1, "h1",
                idempotency_key="FRAME:legacy:D:G6",
            )
            self.assertEqual(entry.idempotency_key, "FRAME:legacy:D:G6")
            self.assertTrue(audit.verify_chain().valid)

    def test_same_frame_retry_does_not_duplicate_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            pipeline = SnowplowFeaturePipeline(settings=settings)
            batches = equal_value_batches(road_temp_c=-12.0, ice_missing=True)
            stations = equal_value_stations(-12.0)

            first = pipeline.build_feature_frames(batches, stations, INFER_TS)
            self.assertEqual(first["audit_events"][0]["deduped"], False)
            self.assertEqual(pipeline.feat_audit.summarize().total_entries, 1)

            retry = pipeline.build_feature_frames(batches, stations, INFER_TS)
            self.assertEqual(retry["audit_events"][0]["deduped"], True)
            self.assertEqual(retry["audit_events"][0]["seq_id"], first["audit_events"][0]["seq_id"])
            self.assertEqual(pipeline.feat_audit.summarize().total_entries, 1)
            self.assertTrue(pipeline.feat_audit.verify_chain().valid)
            # The recomputed frame content is identical on retry.
            self.assertEqual(
                retry["packed_batch"]["route_results"][0]["pooled_vector"],
                first["packed_batch"]["route_results"][0]["pooled_vector"],
            )

            # A retry from a fresh pipeline instance (e.g. process/API restart)
            # must still hit the persisted idempotency key.
            pipeline_restarted = SnowplowFeaturePipeline(settings=settings)
            retry_other_instance = pipeline_restarted.build_feature_frames(
                batches, stations, INFER_TS
            )
            self.assertEqual(retry_other_instance["audit_events"][0]["deduped"], True)
            self.assertEqual(pipeline_restarted.feat_audit.summarize().total_entries, 1)
            self.assertTrue(pipeline_restarted.feat_audit.verify_chain().valid)

    def test_probe_recovery_recompute_is_recorded_separately_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=make_settings(Path(tmp)))
            broken_batches = equal_value_batches(road_temp_c=-30.0, ice_missing=True)
            stations = equal_value_stations(-30.0)

            initial = pipeline.build_feature_frames(broken_batches, stations, INFER_TS)
            self.assertEqual(initial["frame_kind"], "FEATURE_FRAME_BUILT")

            # Probe recovers: the same segment now reports a real 3.1 mm film.
            recovered_batches = equal_value_batches(
                road_temp_c=-30.0, ice_value=3.1, ice_unit="mm", ice_missing=False
            )
            recomputed = pipeline.recompute_feature_frame_after_probe_recovery(
                recovered_batches,
                stations,
                INFER_TS,
                recovered_segments=["SEG-MISS"],
            )
            self.assertEqual(recomputed["frame_kind"], "ICE_PROBE_RECOVERY_RECOMPUTE")
            recovered_rows = segment_rows(recomputed)
            self.assertFalse(recovered_rows["SEG-MISS"]["ice_missing"])
            self.assertEqual(recovered_rows["SEG-MISS"]["measurement_reliability"], 1.0)

            entries = pipeline.feat_audit.list_entries(limit=50)
            event_types = [e.event_type for e in entries]
            self.assertEqual(
                event_types,
                ["FEATURE_FRAME_BUILT", "ICE_PROBE_RECOVERY_RECOMPUTE"],
            )
            self.assertTrue(pipeline.feat_audit.verify_chain().valid)
            self.assertEqual(pipeline.feat_audit.summarize().total_entries, 2)

            # Retrying the same recovery recompute must not add another link.
            retry = pipeline.recompute_feature_frame_after_probe_recovery(
                recovered_batches,
                stations,
                INFER_TS,
                recovered_segments=["SEG-MISS"],
            )
            self.assertEqual(retry["audit_events"][0]["deduped"], True)
            self.assertEqual(
                retry["audit_events"][0]["seq_id"],
                recomputed["audit_events"][0]["seq_id"],
            )
            self.assertEqual(pipeline.feat_audit.summarize().total_entries, 2)
            self.assertTrue(pipeline.feat_audit.verify_chain().valid)

    def test_http_frame_retry_and_recovery_endpoint_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            server = create_http_server(host="127.0.0.1", port=0, settings=settings)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                stations = equal_value_stations(-30.0)
                broken = equal_value_batches(road_temp_c=-30.0, ice_missing=True)
                recovered = equal_value_batches(
                    road_temp_c=-30.0, ice_value=3.1, ice_missing=False
                )

                def post(path: str, payload: dict) -> dict:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                frame1 = post(
                    "/api/features/frame",
                    {"route_batches": broken, "stations": stations, "infer_ts": INFER_TS},
                )
                self.assertEqual(frame1["packed_batch"]["batch_size"], 1)
                # Exact retry through the generic frame endpoint.
                frame2 = post(
                    "/api/features/frame",
                    {"route_batches": broken, "stations": stations, "infer_ts": INFER_TS},
                )
                self.assertTrue(frame2["audit_events"][0]["deduped"])

                rec1 = post(
                    "/api/features/frame/recompute",
                    {
                        "route_batches": recovered,
                        "stations": stations,
                        "infer_ts": INFER_TS,
                        "probe_recovered_segments": ["SEG-MISS"],
                    },
                )
                self.assertEqual(rec1["frame_kind"], "ICE_PROBE_RECOVERY_RECOMPUTE")
                rec2 = post(
                    "/api/features/frame/recompute",
                    {
                        "route_batches": recovered,
                        "stations": stations,
                        "infer_ts": INFER_TS,
                        "probe_recovered_segments": ["SEG-MISS"],
                    },
                )
                self.assertTrue(rec2["audit_events"][0]["deduped"])

                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/audit/entries", timeout=5
                ) as resp:
                    audit_doc = json.loads(resp.read().decode("utf-8"))
                types = [e["event_type"] for e in audit_doc["entries"]]
                self.assertEqual(
                    sorted(types),
                    ["FEATURE_FRAME_BUILT", "ICE_PROBE_RECOVERY_RECOMPUTE"],
                )
                self.assertTrue(audit_doc["chain_verification"]["valid"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
