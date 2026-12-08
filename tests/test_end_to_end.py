import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from snowplow_route_feats.api_server import create_http_server
from snowplow_route_feats.cli import main as cli_main
from snowplow_route_feats.feat_pipeline import PipelineSettings, SnowplowFeaturePipeline
from snowplow_route_feats.plow_contract_vault import ContractPublishRequest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _make_settings(tmp_dir: Path) -> PipelineSettings:
    root = _repo_root()
    return PipelineSettings(
        db_path=tmp_dir / "snowplow.sqlite3",
        policy_path=root / "configs/plow_feat_policy.json",
        baseline_path=root / "configs/corridor_baselines.json",
        audit_export_path=tmp_dir / "audit_snapshot.json",
    )


class TestEndToEndSnowplowPipeline(unittest.TestCase):
    def test_contract_broadcast_invalidates_downstream_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_make_settings(Path(tmp)))
            root = _repo_root()
            telemetry = json.loads((root / "sample_data/plow_telemetry_dirty.json").read_text(encoding="utf-8"))
            stations = json.loads((root / "sample_data/wx_station_outages.json").read_text(encoding="utf-8"))

            pipeline.build_feature_frames(
                route_batches=telemetry["route_batches"],
                stations=stations["stations"],
                infer_ts=telemetry["infer_ts"],
            )
            pipeline.feat_audit.summarize()
            self.assertGreater(pipeline.salt_bridge.cache_size, 0)
            self.assertGreater(pipeline.wx_fallback.cache_size, 0)
            self.assertGreater(pipeline.feat_audit.cache_size, 0)

            old_salt_inv = pipeline.salt_bridge.invalidation_count
            old_wx_inv = pipeline.wx_fallback.invalidation_count
            old_audit_inv = pipeline.feat_audit.invalidation_count

            active = pipeline.get_active_contract()
            receipt = pipeline.publish_contract(
                ContractPublishRequest(
                    expected_version=active.version,
                    schema_generation="v3",
                    ood_energy_threshold=5.2,
                    temperature_scale=1.5,
                    bin_edges={g: {k: list(v) for k, v in f.items()} for g, f in active.bin_edges.items()},
                    operator_dag={k: list(v) for k, v in active.operator_dag.items()},
                    note="promote v3 schema",
                )
            )
            self.assertEqual(
                receipt.invalidated_targets,
                ("salt_schema_bridge", "wx_outage_fallback", "winter_feat_audit"),
            )
            self.assertEqual(pipeline.salt_bridge.cache_size, 0)
            self.assertEqual(pipeline.wx_fallback.cache_size, 0)
            self.assertEqual(pipeline.feat_audit.cache_size, 0)
            self.assertEqual(pipeline.salt_bridge.invalidation_count, old_salt_inv + 1)
            self.assertEqual(pipeline.wx_fallback.invalidation_count, old_wx_inv + 1)
            self.assertEqual(pipeline.feat_audit.invalidation_count, old_audit_inv + 1)
            self.assertEqual(pipeline.salt_bridge.target_generation, "v3")

    def test_end_to_end_demo_and_degraded_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_make_settings(Path(tmp)))
            demo_out = pipeline.run_demo()
            self.assertEqual(demo_out["wal_health"]["journal_mode"], "wal")
            self.assertEqual(demo_out["frame_summary"]["routes_quarantined"], 1)
            self.assertTrue(demo_out["audit_export"]["chain_valid"])

            deg_out = pipeline.run_degraded_scenario()
            self.assertTrue(deg_out["temporal_counterfactual"]["passed"])
            self.assertEqual(deg_out["temporal_counterfactual"]["max_abs_diff"], 0.0)
            tiers = {row["segment_id"]: row["source_tier"] for row in deg_out["wx_fallback_tiers"]}
            self.assertEqual(tiers["K102+400"], "LIVE_STATION")
            self.assertEqual(tiers["K106+800"], "NEIGHBOR_STAKE")
            self.assertEqual(tiers["K318+000"], "CORRIDOR_BASELINE")
            self.assertEqual(tiers["K321+500"], "CORRIDOR_BASELINE")

    def test_future_telemetry_mutation_leaves_pipeline_batch_vector_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_make_settings(Path(tmp)))
            root = _repo_root()
            telemetry = json.loads((root / "sample_data/plow_telemetry_dirty.json").read_text(encoding="utf-8"))
            stations = json.loads((root / "sample_data/wx_station_outages.json").read_text(encoding="utf-8"))

            base_batches = [
                {
                    **telemetry["route_batches"][0],
                    "records": telemetry["route_batches"][0]["records"][:2],
                }
            ]
            mutated_batches = [
                {
                    **telemetry["route_batches"][0],
                    "records": telemetry["route_batches"][0]["records"][:2]
                    + [
                        {
                            "truck_id": "PLOW-01",
                            "segment_id": "K999+000",
                            "stake_km": 999.0,
                            "obs_ts": "2026-01-18T08:00:00+08:00",
                            "salt_spread_val": 500.0,
                            "ice_thickness_val": 50.0,
                            "melt_feedback_2h": 1.0,
                        }
                    ],
                }
            ]
            res1 = pipeline.build_feature_frames(base_batches, stations["stations"], telemetry["infer_ts"])
            res2 = pipeline.build_feature_frames(mutated_batches, stations["stations"], telemetry["infer_ts"])
            vec1 = res1["packed_batch"]["route_results"][0]["pooled_vector"]
            vec2 = res2["packed_batch"]["route_results"][0]["pooled_vector"]
            self.assertEqual(vec1, vec2)

    def test_http_api_routes_and_conflict_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            server = create_http_server(host="127.0.0.1", port=0, settings=settings)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                    routes_doc = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(routes_doc["routes"]), 10)

                root = _repo_root()
                telemetry = json.loads((root / "sample_data/plow_telemetry_dirty.json").read_text(encoding="utf-8"))
                stations = json.loads((root / "sample_data/wx_station_outages.json").read_text(encoding="utf-8"))
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/features/frame",
                    data=json.dumps({
                        "route_batches": telemetry["route_batches"],
                        "stations": stations["stations"],
                        "infer_ts": telemetry["infer_ts"],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    frame_doc = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(frame_doc["packed_batch"]["batch_size"], 2)

                stale_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/contracts/publish",
                    data=json.dumps({"expected_version": 0, "schema_generation": "v3"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(stale_req, timeout=3)
                self.assertEqual(http_err.exception.code, 409)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_cli_demo_and_degraded_exit_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli.sqlite3"
            rc_demo = cli_main(["--db-path", str(db_path), "demo"])
            rc_deg = cli_main(["--db-path", str(db_path), "degraded"])
            self.assertEqual(rc_demo, 0)
            self.assertEqual(rc_deg, 0)

    def test_rollback_restores_previous_schema_and_audit_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_make_settings(Path(tmp)))
            v1 = pipeline.get_active_contract()
            pipeline.publish_contract(
                ContractPublishRequest(
                    expected_version=v1.version,
                    schema_generation="v3",
                    ood_energy_threshold=5.0,
                    temperature_scale=1.5,
                    bin_edges={g: {k: list(v) for k, v in f.items()} for g, f in v1.bin_edges.items()},
                    operator_dag={k: list(v) for k, v in v1.operator_dag.items()},
                )
            )
            rb = pipeline.rollback_contract(target_version=1, expected_version=2)
            self.assertEqual(rb.active_contract.version, 3)
            self.assertEqual(rb.active_contract.config_hash, v1.config_hash)
            self.assertEqual(pipeline.salt_bridge.target_generation, "v2")
            export_receipt = pipeline.feat_audit.export_snapshot(pipeline.settings.audit_export_path)
            self.assertTrue(export_receipt.chain_valid)
            self.assertGreaterEqual(export_receipt.entries_exported, 2)


if __name__ == "__main__":
    unittest.main()
