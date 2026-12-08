from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ContractCycleError(ValueError):
    def __init__(self, cycle_path: tuple[str, ...]) -> None:
        self.reason_code = "CONTRACT_DAG_CYCLE"
        self.cycle_path = cycle_path
        super().__init__(f"CONTRACT_DAG_CYCLE: {' -> '.join(cycle_path)}")


class StaleContractVersionError(RuntimeError):
    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.reason_code = "STALE_CONTRACT_VERSION"
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"STALE_CONTRACT_VERSION: expected={expected_version}, actual={actual_version}"
        )


@dataclass(frozen=True)
class ContractDagReport:
    acyclic: bool
    topo_order: tuple[str, ...]
    cycle_path: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "acyclic": self.acyclic,
            "topo_order": list(self.topo_order),
            "cycle_path": list(self.cycle_path),
        }


@dataclass(frozen=True)
class FeatureContractVersion:
    version: int
    schema_generation: str
    ood_energy_threshold: float
    temperature_scale: float
    bin_edges: dict[str, dict[str, tuple[float, ...]]]
    operator_dag: dict[str, tuple[str, ...]]
    config_hash: str
    is_active: bool
    author: str
    note: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "schema_generation": self.schema_generation,
            "ood_energy_threshold": self.ood_energy_threshold,
            "temperature_scale": self.temperature_scale,
            "bin_edges": {
                gen: {k: list(v) for k, v in fields.items()}
                for gen, fields in self.bin_edges.items()
            },
            "operator_dag": {k: list(v) for k, v in self.operator_dag.items()},
            "config_hash": self.config_hash,
            "is_active": self.is_active,
            "author": self.author,
            "note": self.note,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ContractPublishRequest:
    expected_version: int
    schema_generation: str
    ood_energy_threshold: float
    temperature_scale: float
    bin_edges: dict[str, dict[str, list[float] | tuple[float, ...]]]
    operator_dag: dict[str, list[str] | tuple[str, ...]]
    author: str = "station_ops"
    note: str = ""


@dataclass(frozen=True)
class ContractMutationReceipt:
    action: str
    previous_version: int
    active_contract: FeatureContractVersion
    topo_order: tuple[str, ...]
    invalidated_targets: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "previous_version": self.previous_version,
            "active_contract": self.active_contract.to_dict(),
            "topo_order": list(self.topo_order),
            "invalidated_targets": list(self.invalidated_targets),
        }
