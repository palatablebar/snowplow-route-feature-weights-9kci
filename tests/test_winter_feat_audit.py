import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from snowplow_route_feats.winter_feat_audit import (
    GENESIS_LEDGER_HASH,
    WinterFeatAuditService,
)


class TestWinterFeatAudit(unittest.TestCase):
    def test_hash_chain_links_from_genesis_and_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit = WinterFeatAuditService(Path(tmp) / "audit.sqlite3", contract_hash="cfg_v1")
            e1 = audit.record_event(
                event_type="FEATURE_FRAME_BUILT",
                dispatch_id="DISP-1",
                corridor_id="G6-JINGZANG",
                contract_version=1,
                contract_hash="cfg_v1",
                wx_tier="LIVE_STATION",
                reason_codes=("WX_TIER1_LIVE_OK",),
                payload={"segments": 3},
            )
            e2 = audit.record_event(
                event_type="FEATURE_FRAME_BUILT",
                dispatch_id="DISP-2",
                corridor_id="G11-HEDA",
                contract_version=1,
                contract_hash="cfg_v1",
                wx_tier="CORRIDOR_BASELINE",
                reason_codes=("WX_TIER3_BASELINE_FALLBACK",),
                payload={"segments": 2},
            )
            self.assertEqual(e1.prev_hash, GENESIS_LEDGER_HASH)
            self.assertEqual(e2.prev_hash, e1.entry_hash)
            check = audit.verify_chain()
            self.assertTrue(check.valid)
            self.assertEqual(check.total_entries, 2)

    def test_detects_tampered_ledger_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "audit.sqlite3"
            audit = WinterFeatAuditService(db_path, contract_hash="cfg_v1")
            audit.record_event(
                event_type="FEATURE_FRAME_BUILT",
                dispatch_id="DISP-1",
                corridor_id="G6-JINGZANG",
                contract_version=1,
                contract_hash="cfg_v1",
                wx_tier="LIVE_STATION",
            )
            with sqlite3.connect(str(db_path)) as conn:
                conn.execute("UPDATE winter_audit_ledger SET wx_tier = 'TAMPERED' WHERE seq_id = 1")
                conn.commit()
            check = audit.verify_chain()
            self.assertFalse(check.valid)
            self.assertEqual(check.broken_seq_id, 1)

    def test_atomic_os_replace_snapshot_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = WinterFeatAuditService(root / "audit.sqlite3", contract_hash="cfg_v2")
            audit.record_event(
                event_type="CONTRACT_PUBLISHED",
                dispatch_id="CONTRACT-V2",
                corridor_id="ALL",
                contract_version=2,
                contract_hash="cfg_v2",
            )
            out_path = root / "exports/snapshot.json"
            receipt = audit.export_snapshot(out_path)
            self.assertTrue(out_path.is_file())
            self.assertTrue(receipt.chain_valid)
            self.assertEqual(receipt.entries_exported, 1)
            leftover = [p for p in out_path.parent.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftover, [])
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["contract_hash"], "cfg_v2")
            self.assertEqual(len(data["entries"]), 1)

    def test_summary_cache_hit_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit = WinterFeatAuditService(Path(tmp) / "audit.sqlite3", contract_hash="h1")
            audit.record_event("FEATURE_FRAME_BUILT", "D1", "G6", 1, "h1", wx_tier="LIVE_STATION")
            s1 = audit.summarize()
            s2 = audit.summarize()
            self.assertFalse(s1.cache_hit)
            self.assertTrue(s2.cache_hit)
            audit.invalidate_cache("h2")
            self.assertEqual(audit.cache_size, 0)
            self.assertEqual(audit.invalidation_count, 1)
            s3 = audit.summarize()
            self.assertFalse(s3.cache_hit)
            self.assertEqual(s3.contract_hash, "h2")

    def test_empty_ledger_verification_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = WinterFeatAuditService(root / "audit.sqlite3", contract_hash="empty_h")
            check = audit.verify_chain()
            self.assertTrue(check.valid)
            self.assertEqual(check.detail, "EMPTY_LEDGER_VALID")
            receipt = audit.export_snapshot(root / "empty.json")
            self.assertEqual(receipt.head_hash, GENESIS_LEDGER_HASH)

    def test_list_entries_respects_limit_and_chronological_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit = WinterFeatAuditService(Path(tmp) / "audit.sqlite3", contract_hash="h1")
            for idx in range(5):
                audit.record_event("FEATURE_FRAME_BUILT", f"D-{idx}", "G6", 1, "h1")
            recent = audit.list_entries(limit=3)
            self.assertEqual([e.dispatch_id for e in recent], ["D-2", "D-3", "D-4"])


if __name__ == "__main__":
    unittest.main()
