import tempfile
import unittest
from pathlib import Path

from snowplow_route_feats.plow_contract_vault import (
    ContractCycleError,
    ContractPublishRequest,
    PlowContractVaultService,
    StaleContractVersionError,
    validate_operator_dag,
)


def _sample_bins() -> dict[str, dict[str, list[float]]]:
    return {
        "v1": {"salt_rate_gm2": [0.0, 12.0, 22.0, 35.0, 60.0], "ice_film_mm": [0.0, 1.5, 4.0, 8.0, 18.0]},
        "v2": {"salt_rate_gm2": [0.0, 10.0, 18.0, 28.0, 42.0, 65.0], "ice_film_mm": [0.0, 1.0, 2.5, 5.0, 9.0, 20.0]},
        "v3": {"salt_rate_gm2": [0.0, 8.0, 15.0, 24.0, 34.0, 48.0, 70.0], "ice_film_mm": [0.0, 0.8, 2.0, 3.8, 6.5, 11.0, 24.0]},
    }


def _sample_dag() -> dict[str, list[str]]:
    return {
        "plow_stream_guard": [],
        "salt_schema_bridge": ["plow_stream_guard"],
        "corridor_welford_stat": ["plow_stream_guard"],
        "wx_outage_fallback": ["corridor_welford_stat"],
        "plow_batch_packer": ["salt_schema_bridge", "wx_outage_fallback"],
    }


class TestPlowContractVault(unittest.TestCase):
    def test_optimistic_lock_and_cycle_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = PlowContractVaultService(Path(tmp) / "vault.sqlite3")
            vault.seed_initial_contract(
                ContractPublishRequest(
                    expected_version=0,
                    schema_generation="v2",
                    ood_energy_threshold=6.5,
                    temperature_scale=1.35,
                    bin_edges=_sample_bins(),
                    operator_dag=_sample_dag(),
                )
            )
            r2 = vault.publish_contract(
                ContractPublishRequest(
                    expected_version=1,
                    schema_generation="v3",
                    ood_energy_threshold=5.8,
                    temperature_scale=1.4,
                    bin_edges=_sample_bins(),
                    operator_dag=_sample_dag(),
                    note="upgrade to v3",
                )
            )
            self.assertEqual(r2.active_contract.version, 2)

            with self.assertRaises(StaleContractVersionError) as ctx:
                vault.publish_contract(
                    ContractPublishRequest(
                        expected_version=1,
                        schema_generation="v1",
                        ood_energy_threshold=7.0,
                        temperature_scale=1.2,
                        bin_edges=_sample_bins(),
                        operator_dag=_sample_dag(),
                    )
                )
            self.assertEqual(ctx.exception.reason_code, "STALE_CONTRACT_VERSION")
            self.assertEqual(ctx.exception.actual_version, 2)

            cyclic_dag = dict(_sample_dag())
            cyclic_dag["plow_stream_guard"] = ["plow_batch_packer"]
            with self.assertRaises(ContractCycleError) as cyc_ctx:
                vault.publish_contract(
                    ContractPublishRequest(
                        expected_version=2,
                        schema_generation="v3",
                        ood_energy_threshold=5.8,
                        temperature_scale=1.4,
                        bin_edges=_sample_bins(),
                        operator_dag=cyclic_dag,
                    )
                )
            self.assertEqual(cyc_ctx.exception.reason_code, "CONTRACT_DAG_CYCLE")
            self.assertGreaterEqual(len(cyc_ctx.exception.cycle_path), 2)

    def test_self_reference_dag_cycle_detected(self) -> None:
        with self.assertRaises(ContractCycleError) as ctx:
            validate_operator_dag({"salt_schema_bridge": ["salt_schema_bridge"]})
        self.assertEqual(ctx.exception.cycle_path, ("salt_schema_bridge", "salt_schema_bridge"))

    def test_topological_order_respects_dependencies(self) -> None:
        report = validate_operator_dag(_sample_dag())
        self.assertTrue(report.acyclic)
        idx = {name: pos for pos, name in enumerate(report.topo_order)}
        self.assertLess(idx["plow_stream_guard"], idx["salt_schema_bridge"])
        self.assertLess(idx["corridor_welford_stat"], idx["wx_outage_fallback"])
        self.assertLess(idx["wx_outage_fallback"], idx["plow_batch_packer"])

    def test_broadcast_invalidation_notifies_all_registered_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = PlowContractVaultService(Path(tmp) / "vault.sqlite3")
            seen: dict[str, list[str]] = {"salt": [], "wx": [], "audit": []}
            vault.register_invalidation_listener("salt_schema_bridge", lambda c: seen["salt"].append(c.config_hash))
            vault.register_invalidation_listener("wx_outage_fallback", lambda c: seen["wx"].append(c.config_hash))
            vault.register_invalidation_listener("winter_feat_audit", lambda c: seen["audit"].append(c.config_hash))

            vault.seed_initial_contract(
                ContractPublishRequest(
                    expected_version=0,
                    schema_generation="v2",
                    ood_energy_threshold=6.5,
                    temperature_scale=1.35,
                    bin_edges=_sample_bins(),
                    operator_dag=_sample_dag(),
                )
            )
            receipt = vault.publish_contract(
                ContractPublishRequest(
                    expected_version=1,
                    schema_generation="v3",
                    ood_energy_threshold=5.5,
                    temperature_scale=1.5,
                    bin_edges=_sample_bins(),
                    operator_dag=_sample_dag(),
                )
            )
            self.assertEqual(
                receipt.invalidated_targets,
                ("salt_schema_bridge", "wx_outage_fallback", "winter_feat_audit"),
            )
            self.assertEqual(len(seen["salt"]), 2)
            self.assertEqual(seen["salt"][-1], receipt.active_contract.config_hash)
            self.assertNotEqual(seen["salt"][0], seen["salt"][1])

    def test_rollback_creates_monotonic_version_with_target_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = PlowContractVaultService(Path(tmp) / "vault.sqlite3")
            v1 = vault.seed_initial_contract(
                ContractPublishRequest(
                    expected_version=0,
                    schema_generation="v2",
                    ood_energy_threshold=6.5,
                    temperature_scale=1.35,
                    bin_edges=_sample_bins(),
                    operator_dag=_sample_dag(),
                )
            )
            vault.publish_contract(
                ContractPublishRequest(
                    expected_version=1,
                    schema_generation="v3",
                    ood_energy_threshold=5.0,
                    temperature_scale=1.6,
                    bin_edges=_sample_bins(),
                    operator_dag=_sample_dag(),
                )
            )
            rb = vault.rollback_contract(target_version=1, expected_version=2, note="revert ood cutoff")
            self.assertEqual(rb.active_contract.version, 3)
            self.assertEqual(rb.active_contract.config_hash, v1.config_hash)
            self.assertEqual(rb.active_contract.schema_generation, "v2")

    def test_rollback_rejects_missing_version_and_stale_expected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = PlowContractVaultService(Path(tmp) / "vault.sqlite3")
            vault.seed_initial_contract(
                ContractPublishRequest(
                    expected_version=0,
                    schema_generation="v2",
                    ood_energy_threshold=6.5,
                    temperature_scale=1.35,
                    bin_edges=_sample_bins(),
                    operator_dag=_sample_dag(),
                )
            )
            with self.assertRaises(KeyError):
                vault.rollback_contract(target_version=99, expected_version=1)
            with self.assertRaises(StaleContractVersionError):
                vault.rollback_contract(target_version=1, expected_version=0)


if __name__ == "__main__":
    unittest.main()
