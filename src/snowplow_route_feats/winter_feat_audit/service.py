from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any

from .contracts import (
    GENESIS_LEDGER_HASH,
    AuditChainVerification,
    AuditExportReceipt,
    WinterAuditEntry,
    WinterAuditSummary,
)


def _compute_entry_hash(
    prev_hash: str,
    event_type: str,
    dispatch_id: str,
    corridor_id: str,
    contract_version: int,
    contract_hash: str,
    wx_tier: str,
    reason_codes: tuple[str, ...],
    payload_json: str,
    created_at: str,
) -> str:
    canonical = json.dumps(
        {
            "prev_hash": prev_hash,
            "event_type": event_type,
            "dispatch_id": dispatch_id,
            "corridor_id": corridor_id,
            "contract_version": int(contract_version),
            "contract_hash": contract_hash,
            "wx_tier": wx_tier,
            "reason_codes": list(reason_codes),
            "payload_json": payload_json,
            "created_at": created_at,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class WinterFeatAuditService:
    def __init__(self, db_path: str | Path, contract_hash: str = "unseeded") -> None:
        self._db_path = Path(db_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._contract_hash = contract_hash
        self._summary_cache: dict[str, WinterAuditSummary] = {}
        self.invalidation_count: int = 0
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
                CREATE TABLE IF NOT EXISTS winter_audit_ledger (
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
                    created_at TEXT NOT NULL,
                    idempotency_key TEXT
                )
                """
            )
            # Lightweight migration for ledgers created before replay keys existed.
            columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(winter_audit_ledger)")}
            if "idempotency_key" not in columns:
                conn.execute("ALTER TABLE winter_audit_ledger ADD COLUMN idempotency_key TEXT")
            # Partial unique index: NULL keys (append-only lifecycle events) do
            # not conflict; a replayed frame key maps to exactly one ledger row.
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_winter_audit_idempotency_key
                ON winter_audit_ledger(idempotency_key)
                WHERE idempotency_key IS NOT NULL
                """
            )

    @property
    def contract_hash(self) -> str:
        return self._contract_hash

    @property
    def cache_size(self) -> int:
        return len(self._summary_cache)

    def invalidate_cache(self, new_contract_hash: str) -> None:
        self._summary_cache.clear()
        self._contract_hash = new_contract_hash
        self.invalidation_count += 1

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> WinterAuditEntry:
        return WinterAuditEntry(
            seq_id=int(row["seq_id"]),
            event_type=str(row["event_type"]),
            dispatch_id=str(row["dispatch_id"]),
            corridor_id=str(row["corridor_id"]),
            contract_version=int(row["contract_version"]),
            contract_hash=str(row["contract_hash"]),
            wx_tier=str(row["wx_tier"]),
            reason_codes=tuple(json.loads(row["reason_codes_json"])),
            payload_json=str(row["payload_json"]),
            prev_hash=str(row["prev_hash"]),
            entry_hash=str(row["entry_hash"]),
            created_at=str(row["created_at"]),
            idempotency_key=(str(row["idempotency_key"]) if row["idempotency_key"] is not None else None),
        )

    def record_event(
        self,
        event_type: str,
        dispatch_id: str,
        corridor_id: str,
        contract_version: int,
        contract_hash: str,
        wx_tier: str = "NONE",
        reason_codes: tuple[str, ...] | list[str] = (),
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> WinterAuditEntry:
        entry, _inserted = self.record_event_once(
            event_type=event_type,
            dispatch_id=dispatch_id,
            corridor_id=corridor_id,
            contract_version=contract_version,
            contract_hash=contract_hash,
            wx_tier=wx_tier,
            reason_codes=reason_codes,
            payload=payload,
            idempotency_key=idempotency_key,
        )
        return entry

    def record_event_once(
        self,
        event_type: str,
        dispatch_id: str,
        corridor_id: str,
        contract_version: int,
        contract_hash: str,
        wx_tier: str = "NONE",
        reason_codes: tuple[str, ...] | list[str] = (),
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[WinterAuditEntry, bool]:
        """Append a ledger event.

        When ``idempotency_key`` is provided and a row with that key already
        exists, the original entry is returned with ``inserted=False`` and no
        new chain link is written — retries of the same feature frame therefore
        never duplicate the ledger.  A probe-recovery recompute uses a distinct
        key namespace/event type so it is always recorded as its own entry.
        """
        clean_reasons = tuple(str(r) for r in reason_codes)
        payload_json = json.dumps(payload or {}, sort_keys=True, ensure_ascii=False)
        created_at = datetime.now(timezone.utc).isoformat()
        inserted = True
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if idempotency_key is not None:
                    existing = conn.execute(
                        "SELECT * FROM winter_audit_ledger WHERE idempotency_key = ?",
                        (idempotency_key,),
                    ).fetchone()
                    if existing is not None:
                        conn.execute("COMMIT")
                        return self._row_to_entry(existing), False

                head = conn.execute(
                    "SELECT entry_hash FROM winter_audit_ledger ORDER BY seq_id DESC LIMIT 1"
                ).fetchone()
                prev_hash = GENESIS_LEDGER_HASH if head is None else str(head["entry_hash"])
                entry_hash = _compute_entry_hash(
                    prev_hash=prev_hash,
                    event_type=event_type,
                    dispatch_id=dispatch_id,
                    corridor_id=corridor_id,
                    contract_version=contract_version,
                    contract_hash=contract_hash,
                    wx_tier=wx_tier,
                    reason_codes=clean_reasons,
                    payload_json=payload_json,
                    created_at=created_at,
                )
                cur = conn.execute(
                    """
                    INSERT INTO winter_audit_ledger (
                        event_type, dispatch_id, corridor_id, contract_version,
                        contract_hash, wx_tier, reason_codes_json, payload_json,
                        prev_hash, entry_hash, created_at, idempotency_key
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_type,
                        dispatch_id,
                        corridor_id,
                        int(contract_version),
                        contract_hash,
                        wx_tier,
                        json.dumps(list(clean_reasons), ensure_ascii=False),
                        payload_json,
                        prev_hash,
                        entry_hash,
                        created_at,
                        idempotency_key,
                    ),
                )
                seq_id = int(cur.lastrowid)
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

        self._summary_cache.clear()
        entry = WinterAuditEntry(
            seq_id=seq_id,
            event_type=event_type,
            dispatch_id=dispatch_id,
            corridor_id=corridor_id,
            contract_version=int(contract_version),
            contract_hash=contract_hash,
            wx_tier=wx_tier,
            reason_codes=clean_reasons,
            payload_json=payload_json,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at=created_at,
            idempotency_key=idempotency_key,
        )
        return entry, inserted

    def list_entries(self, limit: int = 100) -> tuple[WinterAuditEntry, ...]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM winter_audit_ledger ORDER BY seq_id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return tuple(self._row_to_entry(r) for r in reversed(rows))

    def verify_chain(self) -> AuditChainVerification:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM winter_audit_ledger ORDER BY seq_id ASC").fetchall()
        expected_prev = GENESIS_LEDGER_HASH
        for row in rows:
            entry = self._row_to_entry(row)
            if entry.prev_hash != expected_prev:
                return AuditChainVerification(
                    valid=False,
                    total_entries=len(rows),
                    broken_seq_id=entry.seq_id,
                    detail=f"prev_hash mismatch at seq_id={entry.seq_id}",
                )
            recomputed = _compute_entry_hash(
                prev_hash=entry.prev_hash,
                event_type=entry.event_type,
                dispatch_id=entry.dispatch_id,
                corridor_id=entry.corridor_id,
                contract_version=entry.contract_version,
                contract_hash=entry.contract_hash,
                wx_tier=entry.wx_tier,
                reason_codes=entry.reason_codes,
                payload_json=entry.payload_json,
                created_at=entry.created_at,
            )
            if recomputed != entry.entry_hash:
                return AuditChainVerification(
                    valid=False,
                    total_entries=len(rows),
                    broken_seq_id=entry.seq_id,
                    detail=f"entry_hash mismatch at seq_id={entry.seq_id}",
                )
            expected_prev = entry.entry_hash
        return AuditChainVerification(
            valid=True,
            total_entries=len(rows),
            broken_seq_id=None,
            detail="OK" if rows else "EMPTY_LEDGER_VALID",
        )

    def summarize(self) -> WinterAuditSummary:
        cached = self._summary_cache.get(self._contract_hash)
        if cached is not None:
            return WinterAuditSummary(
                contract_hash=cached.contract_hash,
                total_entries=cached.total_entries,
                event_counts=cached.event_counts,
                wx_tier_counts=cached.wx_tier_counts,
                cache_hit=True,
            )
        with self._connect() as conn:
            rows = conn.execute("SELECT event_type, wx_tier FROM winter_audit_ledger").fetchall()
        event_counts: dict[str, int] = {}
        wx_tier_counts: dict[str, int] = {}
        for row in rows:
            et = str(row["event_type"])
            wt = str(row["wx_tier"])
            event_counts[et] = event_counts.get(et, 0) + 1
            wx_tier_counts[wt] = wx_tier_counts.get(wt, 0) + 1
        summary = WinterAuditSummary(
            contract_hash=self._contract_hash,
            total_entries=len(rows),
            event_counts=event_counts,
            wx_tier_counts=wx_tier_counts,
            cache_hit=False,
        )
        self._summary_cache[self._contract_hash] = summary
        return summary

    def export_snapshot(self, output_path: str | Path) -> AuditExportReceipt:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        verification = self.verify_chain()
        entries = self.list_entries(limit=10000)
        head_hash = entries[-1].entry_hash if entries else GENESIS_LEDGER_HASH
        snapshot = {
            "contract_hash": self._contract_hash,
            "chain_verification": verification.to_dict(),
            "summary": self.summarize().to_dict(),
            "entries": [e.to_dict() for e in entries],
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".winter_audit_", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(snapshot, fh, ensure_ascii=False, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return AuditExportReceipt(
            output_path=str(target),
            entries_exported=len(entries),
            chain_valid=verification.valid,
            contract_hash=self._contract_hash,
            head_hash=head_hash,
        )
