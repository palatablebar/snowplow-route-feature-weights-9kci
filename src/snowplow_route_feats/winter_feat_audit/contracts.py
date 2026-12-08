from __future__ import annotations

from dataclasses import dataclass
from typing import Any


GENESIS_LEDGER_HASH = "GENESIS_WINTER_LEDGER"


@dataclass(frozen=True)
class WinterAuditEntry:
    seq_id: int
    event_type: str
    dispatch_id: str
    corridor_id: str
    contract_version: int
    contract_hash: str
    wx_tier: str
    reason_codes: tuple[str, ...]
    payload_json: str
    prev_hash: str
    entry_hash: str
    created_at: str
    #: Deterministic replay key for idempotent frame retries; ``None`` for
    #: append-only contract lifecycle events.
    idempotency_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "event_type": self.event_type,
            "dispatch_id": self.dispatch_id,
            "corridor_id": self.corridor_id,
            "contract_version": self.contract_version,
            "contract_hash": self.contract_hash,
            "wx_tier": self.wx_tier,
            "reason_codes": list(self.reason_codes),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "created_at": self.created_at,
            "idempotency_key": self.idempotency_key,
        }


@dataclass(frozen=True)
class AuditChainVerification:
    valid: bool
    total_entries: int
    broken_seq_id: int | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_entries": self.total_entries,
            "broken_seq_id": self.broken_seq_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class WinterAuditSummary:
    contract_hash: str
    total_entries: int
    event_counts: dict[str, int]
    wx_tier_counts: dict[str, int]
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_hash": self.contract_hash,
            "total_entries": self.total_entries,
            "event_counts": dict(self.event_counts),
            "wx_tier_counts": dict(self.wx_tier_counts),
            "cache_hit": self.cache_hit,
        }


@dataclass(frozen=True)
class AuditExportReceipt:
    output_path: str
    entries_exported: int
    chain_valid: bool
    contract_hash: str
    head_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "entries_exported": self.entries_exported,
            "chain_valid": self.chain_valid,
            "contract_hash": self.contract_hash,
            "head_hash": self.head_hash,
        }
