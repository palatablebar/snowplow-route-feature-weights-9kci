from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Any, Iterator


@dataclass(frozen=True)
class WalHealthSnapshot:
    db_path: str
    journal_mode: str
    synchronous_mode: int
    busy_timeout_ms: int
    table_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "journal_mode": self.journal_mode,
            "synchronous_mode": self.synchronous_mode,
            "busy_timeout_ms": self.busy_timeout_ms,
            "table_counts": dict(self.table_counts),
        }


class WalDatabaseManager:
    def __init__(self, db_path: str | Path, busy_timeout_ms: int = 5000) -> None:
        self._db_path = Path(db_path)
        self._busy_timeout_ms = int(busy_timeout_ms)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self._db_path

    def open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self._db_path),
            isolation_level=None,
            timeout=max(1.0, self._busy_timeout_ms / 1000.0),
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self.open_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def bootstrap_metadata(self) -> None:
        with self.immediate_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS corridor_runtime_meta (
                    meta_key TEXT PRIMARY KEY,
                    meta_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def inspect_wal_health(self) -> WalHealthSnapshot:
        with self.open_connection() as conn:
            jm_row = conn.execute("PRAGMA journal_mode").fetchone()
            sync_row = conn.execute("PRAGMA synchronous").fetchone()
            busy_row = conn.execute("PRAGMA busy_timeout").fetchone()
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            counts: dict[str, int] = {}
            for tbl in tables:
                tname = str(tbl["name"])
                cnt_row = conn.execute(f'SELECT COUNT(*) AS cnt FROM "{tname}"').fetchone()
                counts[tname] = int(cnt_row["cnt"]) if cnt_row is not None else 0
        return WalHealthSnapshot(
            db_path=str(self._db_path),
            journal_mode=str(jm_row[0]) if jm_row else "unknown",
            synchronous_mode=int(sync_row[0]) if sync_row else -1,
            busy_timeout_ms=int(busy_row[0]) if busy_row else -1,
            table_counts=counts,
        )
