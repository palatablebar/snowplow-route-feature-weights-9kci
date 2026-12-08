from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable

from .contracts import (
    ContractCycleError,
    ContractDagReport,
    ContractMutationReceipt,
    ContractPublishRequest,
    FeatureContractVersion,
    StaleContractVersionError,
)


def _normalize_dag(
    raw_dag: dict[str, list[str] | tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    normalized: dict[str, tuple[str, ...]] = {}
    for node in sorted(raw_dag):
        deps = tuple(str(d).strip() for d in raw_dag[node] if str(d).strip())
        normalized[str(node).strip()] = deps
    return normalized


def _normalize_bins(
    raw_bins: dict[str, dict[str, list[float] | tuple[float, ...]]],
) -> dict[str, dict[str, tuple[float, ...]]]:
    out: dict[str, dict[str, tuple[float, ...]]] = {}
    for gen in sorted(raw_bins):
        out[gen] = {
            fname: tuple(float(v) for v in edges)
            for fname, edges in sorted(raw_bins[gen].items())
        }
    return out


def validate_operator_dag(
    raw_dag: dict[str, list[str] | tuple[str, ...]],
) -> ContractDagReport:
    dag = _normalize_dag(raw_dag)
    all_nodes = sorted(set(dag.keys()) | {dep for deps in dag.values() for dep in deps})
    for node in all_nodes:
        dag.setdefault(node, ())

    state: dict[str, int] = {}
    stack: list[str] = []
    topo: list[str] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for dep in dag.get(node, ()):
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                cycle = tuple(stack[idx:] + [dep])
                raise ContractCycleError(cycle)
            if dep_state == 0:
                dfs(dep)
        stack.pop()
        state[node] = 2
        topo.append(node)

    for node in all_nodes:
        if state.get(node, 0) == 0:
            dfs(node)

    return ContractDagReport(acyclic=True, topo_order=tuple(topo), cycle_path=())


def compute_contract_hash(
    schema_generation: str,
    ood_energy_threshold: float,
    temperature_scale: float,
    bin_edges: dict[str, dict[str, tuple[float, ...]]],
    operator_dag: dict[str, tuple[str, ...]],
) -> str:
    payload = {
        "schema_generation": schema_generation,
        "ood_energy_threshold": round(float(ood_energy_threshold), 6),
        "temperature_scale": round(float(temperature_scale), 6),
        "bin_edges": {
            gen: {k: list(v) for k, v in fields.items()}
            for gen, fields in sorted(bin_edges.items())
        },
        "operator_dag": {k: list(v) for k, v in sorted(operator_dag.items())},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class PlowContractVaultService:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._listeners: list[tuple[str, Callable[[FeatureContractVersion], None]]] = []
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), isolation_level=None, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS plow_contract_versions (
                    version INTEGER PRIMARY KEY,
                    schema_generation TEXT NOT NULL,
                    ood_energy_threshold REAL NOT NULL,
                    temperature_scale REAL NOT NULL,
                    bin_edges_json TEXT NOT NULL,
                    operator_dag_json TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    is_active INTEGER NOT NULL,
                    author TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contract_invalidation_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    target_name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def register_invalidation_listener(
        self,
        target_name: str,
        callback: Callable[[FeatureContractVersion], None],
    ) -> None:
        self._listeners = [(n, cb) for n, cb in self._listeners if n != target_name]
        self._listeners.append((target_name, callback))

    @staticmethod
    def _row_to_contract(row: sqlite3.Row) -> FeatureContractVersion:
        raw_bins = json.loads(row["bin_edges_json"])
        raw_dag = json.loads(row["operator_dag_json"])
        return FeatureContractVersion(
            version=int(row["version"]),
            schema_generation=str(row["schema_generation"]),
            ood_energy_threshold=float(row["ood_energy_threshold"]),
            temperature_scale=float(row["temperature_scale"]),
            bin_edges=_normalize_bins(raw_bins),
            operator_dag=_normalize_dag(raw_dag),
            config_hash=str(row["config_hash"]),
            is_active=bool(row["is_active"]),
            author=str(row["author"]),
            note=str(row["note"]),
            created_at=str(row["created_at"]),
        )

    def seed_initial_contract(self, request: ContractPublishRequest) -> FeatureContractVersion:
        existing = self.get_active_contract()
        if existing is not None:
            return existing
        dag = _normalize_dag(request.operator_dag)
        validate_operator_dag(dag)
        bins = _normalize_bins(request.bin_edges)
        cfg_hash = compute_contract_hash(
            request.schema_generation,
            request.ood_energy_threshold,
            request.temperature_scale,
            bins,
            dag,
        )
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT version FROM plow_contract_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                if row is not None:
                    conn.execute("ROLLBACK")
                    return self.get_active_contract()  # type: ignore[return-value]
                conn.execute(
                    """
                    INSERT INTO plow_contract_versions (
                        version, schema_generation, ood_energy_threshold, temperature_scale,
                        bin_edges_json, operator_dag_json, config_hash, is_active,
                        author, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        1,
                        request.schema_generation,
                        float(request.ood_energy_threshold),
                        float(request.temperature_scale),
                        json.dumps({g: {k: list(v) for k, v in f.items()} for g, f in bins.items()}),
                        json.dumps({k: list(v) for k, v in dag.items()}),
                        cfg_hash,
                        request.author,
                        request.note or "initial seeded contract",
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        seeded = self.get_active_contract()
        assert seeded is not None
        self._broadcast_invalidation(seeded)
        return seeded

    def get_active_contract(self) -> FeatureContractVersion | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM plow_contract_versions WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
        return None if row is None else self._row_to_contract(row)

    def list_versions(self) -> tuple[FeatureContractVersion, ...]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM plow_contract_versions ORDER BY version ASC").fetchall()
        return tuple(self._row_to_contract(r) for r in rows)

    def _broadcast_invalidation(self, active: FeatureContractVersion) -> tuple[str, ...]:
        invalidated: list[str] = []
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for target_name, callback in self._listeners:
                    callback(active)
                    invalidated.append(target_name)
                    conn.execute(
                        """
                        INSERT INTO contract_invalidation_log (version, config_hash, target_name, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (active.version, active.config_hash, target_name, now),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return tuple(invalidated)

    def publish_contract(self, request: ContractPublishRequest) -> ContractMutationReceipt:
        dag = _normalize_dag(request.operator_dag)
        dag_report = validate_operator_dag(dag)
        bins = _normalize_bins(request.bin_edges)
        cfg_hash = compute_contract_hash(
            request.schema_generation,
            request.ood_energy_threshold,
            request.temperature_scale,
            bins,
            dag,
        )
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                active_row = conn.execute(
                    "SELECT version FROM plow_contract_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                actual_active = 0 if active_row is None else int(active_row["version"])
                if request.expected_version != actual_active:
                    conn.execute("ROLLBACK")
                    raise StaleContractVersionError(request.expected_version, actual_active)
                max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS mv FROM plow_contract_versions").fetchone()
                next_ver = int(max_row["mv"]) + 1
                conn.execute("UPDATE plow_contract_versions SET is_active = 0 WHERE is_active = 1")
                conn.execute(
                    """
                    INSERT INTO plow_contract_versions (
                        version, schema_generation, ood_energy_threshold, temperature_scale,
                        bin_edges_json, operator_dag_json, config_hash, is_active,
                        author, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        next_ver,
                        request.schema_generation,
                        float(request.ood_energy_threshold),
                        float(request.temperature_scale),
                        json.dumps({g: {k: list(v) for k, v in f.items()} for g, f in bins.items()}),
                        json.dumps({k: list(v) for k, v in dag.items()}),
                        cfg_hash,
                        request.author,
                        request.note,
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

        active = self.get_active_contract()
        assert active is not None
        invalidated = self._broadcast_invalidation(active)
        return ContractMutationReceipt(
            action="PUBLISH",
            previous_version=actual_active,
            active_contract=active,
            topo_order=dag_report.topo_order,
            invalidated_targets=invalidated,
        )

    def rollback_contract(
        self,
        target_version: int,
        expected_version: int,
        author: str = "station_ops",
        note: str = "",
    ) -> ContractMutationReceipt:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                active_row = conn.execute(
                    "SELECT version FROM plow_contract_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                actual_active = 0 if active_row is None else int(active_row["version"])
                if expected_version != actual_active:
                    conn.execute("ROLLBACK")
                    raise StaleContractVersionError(expected_version, actual_active)
                target_row = conn.execute(
                    "SELECT * FROM plow_contract_versions WHERE version = ?",
                    (int(target_version),),
                ).fetchone()
                if target_row is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Contract version {target_version} does not exist")
                target_contract = self._row_to_contract(target_row)
                dag_report = validate_operator_dag(target_contract.operator_dag)
                max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS mv FROM plow_contract_versions").fetchone()
                next_ver = int(max_row["mv"]) + 1
                now = datetime.now(timezone.utc).isoformat()
                conn.execute("UPDATE plow_contract_versions SET is_active = 0 WHERE is_active = 1")
                conn.execute(
                    """
                    INSERT INTO plow_contract_versions (
                        version, schema_generation, ood_energy_threshold, temperature_scale,
                        bin_edges_json, operator_dag_json, config_hash, is_active,
                        author, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        next_ver,
                        target_contract.schema_generation,
                        target_contract.ood_energy_threshold,
                        target_contract.temperature_scale,
                        target_row["bin_edges_json"],
                        target_row["operator_dag_json"],
                        target_contract.config_hash,
                        author,
                        note or f"rollback to v{target_version}",
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

        active = self.get_active_contract()
        assert active is not None
        invalidated = self._broadcast_invalidation(active)
        return ContractMutationReceipt(
            action="ROLLBACK",
            previous_version=actual_active,
            active_contract=active,
            topo_order=dag_report.topo_order,
            invalidated_targets=invalidated,
        )
