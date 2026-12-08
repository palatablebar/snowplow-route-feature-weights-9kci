from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

from .corridor_welford_stat import CorridorWelfordStatService
from .frame_weighting import (
    EVENT_FRAME_BUILT,
    EVENT_PROBE_RECOVERY_RECOMPUTE,
    IceProbeWeightPolicy,
    evaluate_segment_weighting,
    reliability_adjusted_logit,
    REASON_ICE_PROBE_MISSING,
)
from .plow_batch_packer import PlowBatchPackerService, RoutePackInput
from .plow_contract_vault import (
    ContractMutationReceipt,
    ContractPublishRequest,
    FeatureContractVersion,
    PlowContractVaultService,
)
from .plow_leak_probe import PlowLeakProbeService
from .plow_stream_guard import PlowStreamGuardService
from .salt_schema_bridge import SaltSchemaBridgeService, SchemaBridgeInput
from .sqlite_wal import WalDatabaseManager
from .winter_feat_audit import WinterFeatAuditService
from .wx_outage_fallback import StationSnapshot, WeatherSegmentQuery, WxOutageFallbackService


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelineSettings:
    db_path: Path
    policy_path: Path
    baseline_path: Path
    audit_export_path: Path

    @classmethod
    def from_env(cls, root: Path | None = None) -> PipelineSettings:
        base = root or _default_repo_root()
        return cls(
            db_path=Path(os.environ.get("SNOWPLOW_DB_PATH", "/tmp/snowplow_route_feats.sqlite3")),
            policy_path=Path(os.environ.get("SNOWPLOW_POLICY_PATH", str(base / "configs/plow_feat_policy.json"))),
            baseline_path=Path(
                os.environ.get("SNOWPLOW_BASELINE_PATH", str(base / "configs/corridor_baselines.json"))
            ),
            audit_export_path=Path(
                os.environ.get("SNOWPLOW_AUDIT_EXPORT_PATH", "/tmp/snowplow_audit_snapshot.json")
            ),
        )


class SnowplowFeaturePipeline:
    def __init__(self, settings: PipelineSettings | None = None) -> None:
        self._settings = settings or PipelineSettings.from_env()
        self._policy = self._load_json(self._settings.policy_path)
        self._baselines = self._load_json(self._settings.baseline_path)
        self._wal = WalDatabaseManager(self._settings.db_path)
        self._wal.bootstrap_metadata()

        self.stream_guard = PlowStreamGuardService()
        self.welford_stat = CorridorWelfordStatService(
            eps=float(self._policy.get("welford_eps", 1e-8)),
        )
        self.batch_packer = PlowBatchPackerService(feature_dim=6)
        self.leak_probe = PlowLeakProbeService(
            psi_alert_threshold=float(self._policy.get("psi_alert_threshold", 0.25)),
        )
        self.contract_vault = PlowContractVaultService(self._settings.db_path)
        self.salt_bridge = SaltSchemaBridgeService(
            target_generation=str(self._policy.get("default_schema_generation", "v2")),
            bin_edges=self._policy.get("bin_edges"),
        )
        self.weight_policy = IceProbeWeightPolicy.from_mapping(
            self._policy.get("ice_probe_weighting")
        )
        self.wx_fallback = WxOutageFallbackService(
            baselines=self._baselines.get("corridors", {}),
            max_staleness_sec=float(self._policy.get("max_staleness_sec", 900)),
            max_neighbor_km=float(self._policy.get("max_neighbor_km", 18.0)),
            ood_energy_threshold=float(self._policy.get("ood_energy_threshold", 6.5)),
            temperature_scale=float(self._policy.get("temperature_scale", 1.35)),
            physical_bounds={
                k: (float(v[0]), float(v[1]))
                for k, v in (self._policy.get("physical_bounds") or {}).items()
            }
            or None,
        )
        self.feat_audit = WinterFeatAuditService(self._settings.db_path)

        self.contract_vault.register_invalidation_listener(
            "salt_schema_bridge",
            lambda c: self.salt_bridge.invalidate_cache(
                c.config_hash,
                target_generation=c.schema_generation,
                bin_edges=c.bin_edges,
            ),
        )
        self.contract_vault.register_invalidation_listener(
            "wx_outage_fallback",
            lambda c: self.wx_fallback.invalidate_cache(
                c.config_hash,
                ood_energy_threshold=c.ood_energy_threshold,
                temperature_scale=c.temperature_scale,
            ),
        )
        self.contract_vault.register_invalidation_listener(
            "winter_feat_audit",
            lambda c: self.feat_audit.invalidate_cache(c.config_hash),
        )

        seed_req = ContractPublishRequest(
            expected_version=0,
            schema_generation=str(self._policy.get("default_schema_generation", "v2")),
            ood_energy_threshold=float(self._policy.get("ood_energy_threshold", 6.5)),
            temperature_scale=float(self._policy.get("temperature_scale", 1.35)),
            bin_edges=self._policy.get("bin_edges", {}),
            operator_dag=self._policy.get("default_operator_dag", {}),
            author="bootstrap",
            note="initial policy bootstrap",
        )
        active = self.contract_vault.seed_initial_contract(seed_req)
        self.salt_bridge.invalidate_cache(
            active.config_hash,
            target_generation=active.schema_generation,
            bin_edges=active.bin_edges,
        )
        self.wx_fallback.invalidate_cache(
            active.config_hash,
            ood_energy_threshold=active.ood_energy_threshold,
            temperature_scale=active.temperature_scale,
        )
        self.feat_audit.invalidate_cache(active.config_hash)

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    @property
    def settings(self) -> PipelineSettings:
        return self._settings

    def get_active_contract(self) -> FeatureContractVersion:
        active = self.contract_vault.get_active_contract()
        assert active is not None
        return active

    @staticmethod
    def compute_frame_fingerprint(
        route_batches: list[dict[str, Any]],
        stations: list[dict[str, Any]],
        infer_ts: str | float | int,
        contract_version: int,
        contract_hash: str,
    ) -> str:
        """Deterministic content fingerprint for one feature-frame request.

        Identical frame inputs together with the active contract produce the
        same fingerprint; the audit ledger uses it to make frame retries
        idempotent.  Serving-only parameters such as ``pad_value`` are excluded.
        """
        canonical = json.dumps(
            {
                "infer_ts": infer_ts,
                "route_batches": route_batches,
                "stations": stations,
                "contract_version": int(contract_version),
                "contract_hash": contract_hash,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _resolve_frame_event_type(
        recompute_reason: str | None,
        audit_event_type: str | None,
    ) -> str:
        if audit_event_type:
            return str(audit_event_type)
        if recompute_reason:
            tag = str(recompute_reason).strip().upper()
            if any(token in tag for token in ("PROBE", "ICE", "RECOVER")):
                return EVENT_PROBE_RECOVERY_RECOMPUTE
            return f"FEATURE_FRAME_RECOMPUTE_{tag}"
        return EVENT_FRAME_BUILT

    def build_feature_frames(
        self,
        route_batches: list[dict[str, Any]],
        stations: list[dict[str, Any]],
        infer_ts: str | float | int,
        pad_value: float = 0.0,
        recompute_reason: str | None = None,
        probe_recovered_segments: Sequence[str] | None = None,
        audit_event_type: str | None = None,
    ) -> dict[str, Any]:
        active = self.get_active_contract()
        frame_fingerprint = self.compute_frame_fingerprint(
            route_batches, stations, infer_ts, active.version, active.config_hash
        )
        frame_id = frame_fingerprint[:16]
        recovered_segments = tuple(
            str(s).strip() for s in (probe_recovered_segments or ()) if str(s).strip()
        )
        event_type = self._resolve_frame_event_type(recompute_reason, audit_event_type)
        is_recompute = event_type != EVENT_FRAME_BUILT or bool(recompute_reason)
        recovered_digest = hashlib.sha256(
            json.dumps(sorted(recovered_segments), sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]

        station_objs = [StationSnapshot.from_mapping(s) for s in stations]
        route_pack_inputs: list[RoutePackInput] = []
        route_details: list[dict[str, Any]] = []
        weight_row_batches: list[list[dict[str, Any]]] = []
        audit_receipts: list[dict[str, Any]] = []

        for batch in route_batches:
            dispatch_id = str(batch.get("dispatch_id", "DISP-UNKNOWN"))
            corridor_id = str(batch.get("corridor_id", "G6-JINGZANG"))
            season_band = str(batch.get("season_band", "deep_winter"))
            source_gen = str(batch.get("schema_version", active.schema_generation))

            guard_res = self.stream_guard.guard_stream(batch.get("records", []), infer_ts)
            welford_res = self.welford_stat.compute_corridor_stats(
                corridor_id=corridor_id,
                observations=[
                    {
                        "segment_id": rec.segment_id,
                        "moisture_pct": rec.moisture_pct,
                        "grade_pct": rec.grade_pct,
                        "elevation_m": rec.elevation_m,
                    }
                    for rec in guard_res.accepted
                ],
            )
            wx_queries = [
                WeatherSegmentQuery(
                    segment_id=rec.segment_id,
                    corridor_id=corridor_id,
                    stake_km=rec.stake_km,
                    elevation_m=rec.elevation_m if rec.elevation_m is not None else 1200.0,
                    season_band=season_band,
                    primary_station_id=rec.station_id,
                )
                for rec in guard_res.accepted
            ]
            wx_res = self.wx_fallback.resolve_batch(wx_queries, station_objs, infer_ts)
            wx_by_seg = {r.segment_id: r for r in wx_res.readings}
            z_by_seg = {row["segment_id"]: row for row in welford_res.standardized_rows}

            bridge_inputs = [
                SchemaBridgeInput(
                    segment_id=rec.segment_id,
                    source_generation=source_gen,
                    salt_spread_val=rec.salt_spread_val,
                    salt_unit=rec.salt_unit,
                    lane_width_m=rec.lane_width_m,
                    ice_thickness_val=rec.ice_thickness_val,
                    ice_unit=rec.ice_unit,
                    brine_prewet_pct=rec.brine_prewet_pct,
                    road_temp_c=wx_by_seg[rec.segment_id].road_temp_c,
                )
                for rec in guard_res.accepted
            ]
            bridge_res = self.salt_bridge.bridge_batch(bridge_inputs)

            seg_vectors: list[tuple[float, ...]] = []
            seg_priorities: list[float] = []
            weight_rows: list[dict[str, Any]] = []
            ice_missing_count = 0
            for seg_idx, b_feat in enumerate(bridge_res.items):
                # bridge inputs / wx queries / accepted records share order.
                wx = wx_res.readings[seg_idx]
                guard_rec = (
                    guard_res.accepted[seg_idx]
                    if seg_idx < len(guard_res.accepted)
                    else None
                )
                z_row = z_by_seg.get(b_feat.segment_id, {})
                vec = (
                    b_feat.salt_rate_gm2 / 50.0,
                    b_feat.ice_film_mm / 10.0,
                    float(z_row.get("moisture_pct_z", 0.0)),
                    float(z_row.get("grade_pct_z", 0.0)),
                    wx.road_temp_c / 30.0,
                    wx.calibrated_confidence,
                )
                seg_vectors.append(vec)
                # Risk logit: canonical ice thickness + weather cold term.  It is
                # identical for two segments whose converted thickness and road
                # condition match, independent of the probe measurement mask.
                risk_logit = b_feat.ice_film_mm * 0.45 + max(0.0, -wx.road_temp_c) * 0.08
                weighting = evaluate_segment_weighting(
                    ice_missing=bool(b_feat.ice_missing),
                    road_temp_c=float(wx.road_temp_c),
                    weather_confidence=float(wx.calibrated_confidence),
                    weather_tier=wx.source_tier,
                    policy=self.weight_policy,
                )
                # Fold the evidence reliability into the packer logit so the
                # softmax attention weight is reliability-gated.
                effective_logit = reliability_adjusted_logit(
                    risk_logit, weighting.reliability, active.temperature_scale
                )
                seg_priorities.append(effective_logit)
                if b_feat.ice_missing:
                    ice_missing_count += 1
                truck_id = (
                    guard_rec.truck_id
                    if guard_rec is not None and guard_rec.truck_id
                    else str(batch.get("truck_id", ""))
                )
                weight_rows.append(
                    {
                        "segment_id": b_feat.segment_id,
                        "truck_id": truck_id,
                        "dispatch_id": dispatch_id,
                        "corridor_id": corridor_id,
                        "vehicle_schema_generation": source_gen,
                        "recommendation_schema_generation": active.schema_generation,
                        "salt_rate_gm2": round(b_feat.salt_rate_gm2, 6),
                        "ice_film_mm": round(b_feat.ice_film_mm, 6),
                        "salt_bin": b_feat.salt_bin,
                        "ice_bin": b_feat.ice_bin,
                        "salt_missing": bool(b_feat.salt_missing),
                        "ice_missing": bool(b_feat.ice_missing),
                        "weather_tier": wx.source_tier,
                        "weather_station_id": wx.source_station_id,
                        "road_temp_c": round(float(wx.road_temp_c), 4),
                        "weather_confidence": round(float(wx.calibrated_confidence), 6),
                        "cold_severity": round(weighting.cold_severity, 6),
                        "weather_evidence_score": round(weighting.weather_evidence_score, 6),
                        "weather_ice_risk_mm": round(weighting.weather_ice_risk_mm, 4),
                        "measurement_reliability": round(weighting.reliability, 6),
                        "risk_priority_logit": round(risk_logit, 6),
                        "effective_priority_logit": round(effective_logit, 6),
                        "weight": 0.0,
                        "weight_basis": weighting.weight_basis,
                        "reason_codes": list(weighting.reason_codes),
                    }
                )

            route_pack_inputs.append(
                RoutePackInput(
                    dispatch_id=dispatch_id,
                    segment_vectors=tuple(seg_vectors),
                    segment_priorities=tuple(seg_priorities),
                )
            )
            weight_row_batches.append(weight_rows)
            tiers = [r.source_tier for r in wx_res.readings]
            dominant_tier = tiers[0] if tiers else "NONE"
            all_reasons = sorted(
                {q.reason_code for q in guard_res.quarantined}
                | {c for r in guard_res.accepted for c in r.reason_codes}
                | {c for r in wx_res.readings for c in r.reason_codes}
                | ({REASON_ICE_PROBE_MISSING} if ice_missing_count else set())
            )

            idem_namespace = (
                EVENT_PROBE_RECOVERY_RECOMPUTE if is_recompute else EVENT_FRAME_BUILT
            )
            idem_key = f"{idem_namespace}:{frame_fingerprint}:{dispatch_id}:{corridor_id}"
            if is_recompute:
                idem_key = (
                    f"{idem_key}:{str(recompute_reason or event_type).strip().upper()}"
                    f":{recovered_digest}"
                )
            audit_entry, audit_inserted = self.feat_audit.record_event_once(
                event_type=event_type,
                dispatch_id=dispatch_id,
                corridor_id=corridor_id,
                contract_version=active.version,
                contract_hash=active.config_hash,
                wx_tier=dominant_tier,
                reason_codes=list(all_reasons) + ([event_type] if is_recompute else []),
                payload={
                    "frame_id": frame_id,
                    "frame_kind": event_type,
                    "idempotency_key": idem_key,
                    "audit_deduped": False,
                    "recompute_reason": (str(recompute_reason) if recompute_reason else None),
                    "probe_recovered_segments": list(recovered_segments),
                    "accepted_segments": len(guard_res.accepted),
                    "quarantined_segments": len(guard_res.quarantined),
                    "ood_rejections": wx_res.ood_rejection_count,
                    "ice_missing_segments": ice_missing_count,
                    "weighted_segments": len(weight_rows),
                },
                idempotency_key=idem_key,
            )
            audit_receipt = {
                "seq_id": audit_entry.seq_id,
                "event_type": audit_entry.event_type,
                "deduped": not audit_inserted,
                "idempotency_key": idem_key,
            }
            audit_receipts.append(audit_receipt)
            route_details.append(
                {
                    "dispatch_id": dispatch_id,
                    "corridor_id": corridor_id,
                    "frame_id": frame_id,
                    "audit_event": audit_receipt,
                    "segment_weighting": weight_rows,
                    "segment_weights": [],
                    "guard": guard_res.to_dict(),
                    "welford": welford_res.to_dict(),
                    "weather": wx_res.to_dict(),
                    "salt_bridge": bridge_res.to_dict(),
                    "reason_codes": all_reasons,
                }
            )

        packed = self.batch_packer.pack_and_reduce(
            route_pack_inputs,
            pad_value=pad_value,
            temperature=active.temperature_scale,
        )

        # Publish the packer's reliability-gated softmax weights back onto the
        # per-segment comparison rows (same ordering as accepted segments).
        frame_segments: list[dict[str, Any]] = []
        for b_idx, route_result in enumerate(packed.route_results):
            rows = weight_row_batches[b_idx] if b_idx < len(weight_row_batches) else []
            weights = route_result.attention_weights
            plain_weights: list[float] = []
            for i, row in enumerate(rows):
                w = float(weights[i]) if i < len(weights) else 0.0
                row["weight"] = round(w, 8)
                plain_weights.append(row["weight"])
            if b_idx < len(route_details):
                route_details[b_idx]["segment_weights"] = plain_weights
            frame_segments.extend(rows)

        return {
            "contract_version": active.version,
            "contract_hash": active.config_hash,
            "schema_generation": active.schema_generation,
            "frame_id": frame_id,
            "frame_kind": event_type,
            "packed_batch": packed.to_dict(),
            "frame_segments": frame_segments,
            "audit_events": audit_receipts,
            "routes": route_details,
        }

    def recompute_feature_frame_after_probe_recovery(
        self,
        route_batches: list[dict[str, Any]],
        stations: list[dict[str, Any]],
        infer_ts: str | float | int,
        recovered_segments: Sequence[str] | None = None,
        reason: str = "ICE_PROBE_RECOVERY",
        pad_value: float = 0.0,
    ) -> dict[str, Any]:
        """Rebuild a frame after an ice-film probe recovers.

        The recompute is recorded under the distinct
        ``ICE_PROBE_RECOVERY_RECOMPUTE`` ledger event with its own replay-key
        namespace, so the recovery recomputation is never folded into the
        original ``FEATURE_FRAME_BUILT`` link; retrying the same recompute is
        still idempotent and writes no duplicate ledger rows.
        """
        return self.build_feature_frames(
            route_batches=route_batches,
            stations=stations,
            infer_ts=infer_ts,
            pad_value=pad_value,
            recompute_reason=reason,
            probe_recovered_segments=recovered_segments,
        )

    def publish_contract(self, request: ContractPublishRequest) -> ContractMutationReceipt:
        receipt = self.contract_vault.publish_contract(request)
        self.feat_audit.record_event(
            event_type="CONTRACT_PUBLISHED",
            dispatch_id=f"CONTRACT-V{receipt.active_contract.version}",
            corridor_id="ALL",
            contract_version=receipt.active_contract.version,
            contract_hash=receipt.active_contract.config_hash,
            wx_tier="NONE",
            reason_codes=("CONFIG_HASH_BROADCAST",),
            payload={
                "previous_version": receipt.previous_version,
                "invalidated_targets": list(receipt.invalidated_targets),
            },
        )
        return receipt

    def rollback_contract(
        self,
        target_version: int,
        expected_version: int,
        author: str = "station_ops",
        note: str = "",
    ) -> ContractMutationReceipt:
        receipt = self.contract_vault.rollback_contract(
            target_version=target_version,
            expected_version=expected_version,
            author=author,
            note=note,
        )
        self.feat_audit.record_event(
            event_type="CONTRACT_ROLLED_BACK",
            dispatch_id=f"CONTRACT-V{receipt.active_contract.version}",
            corridor_id="ALL",
            contract_version=receipt.active_contract.version,
            contract_hash=receipt.active_contract.config_hash,
            wx_tier="NONE",
            reason_codes=("CONFIG_HASH_BROADCAST",),
            payload={
                "target_version": target_version,
                "invalidated_targets": list(receipt.invalidated_targets),
            },
        )
        return receipt

    def run_demo(self) -> dict[str, Any]:
        root = _default_repo_root()
        telemetry = self._load_json(root / "sample_data/plow_telemetry_dirty.json")
        wx_data = self._load_json(root / "sample_data/wx_station_outages.json")
        slices = self._load_json(root / "sample_data/corridor_eval_slices.json")

        frame_res = self.build_feature_frames(
            route_batches=telemetry.get("route_batches", []),
            stations=wx_data.get("stations", []),
            infer_ts=telemetry.get("infer_ts", "2026-01-18T06:30:00+08:00"),
        )
        probe_res = self.leak_probe.evaluate_slices(slices.get("slices", []))
        audit_receipt = self.feat_audit.export_snapshot(self._settings.audit_export_path)
        return {
            "mode": "demo",
            "wal_health": self._wal.inspect_wal_health().to_dict(),
            "frame_summary": {
                "contract_version": frame_res["contract_version"],
                "contract_hash": frame_res["contract_hash"],
                "batch_size": frame_res["packed_batch"]["batch_size"],
                "max_seq_len": frame_res["packed_batch"]["max_seq_len"],
                "routes_quarantined": sum(
                    r["guard"]["quarantined_count"] for r in frame_res["routes"]
                ),
            },
            "probe_report": probe_res.to_dict(),
            "audit_export": audit_receipt.to_dict(),
        }

    def run_degraded_scenario(self) -> dict[str, Any]:
        root = _default_repo_root()
        telemetry = self._load_json(root / "sample_data/plow_telemetry_dirty.json")
        wx_data = self._load_json(root / "sample_data/wx_station_outages.json")
        slices = self._load_json(root / "sample_data/corridor_eval_slices.json")

        frame_res = self.build_feature_frames(
            route_batches=telemetry.get("route_batches", []),
            stations=wx_data.get("stations", []),
            infer_ts=telemetry.get("infer_ts", "2026-01-18T06:30:00+08:00"),
            pad_value=1e9,
        )
        probe_res = self.leak_probe.evaluate_slices(slices.get("slices", []))

        def _guarded_builder(records: list[dict[str, Any]]) -> tuple[float, ...]:
            guarded = self.stream_guard.guard_stream(
                records,
                telemetry.get("infer_ts", "2026-01-18T06:30:00+08:00"),
            )
            stats = self.welford_stat.compute_corridor_stats(
                "G6-JINGZANG",
                [
                    {
                        "segment_id": r.segment_id,
                        "moisture_pct": r.moisture_pct,
                        "grade_pct": r.grade_pct,
                        "elevation_m": r.elevation_m,
                    }
                    for r in guarded.accepted
                ],
            )
            return (
                float(len(guarded.accepted)),
                stats.summaries["moisture_pct"].mean,
                stats.summaries["elevation_m"].variance,
            )

        hist_recs = telemetry["route_batches"][0]["records"][:2]
        fut_recs = telemetry["route_batches"][0]["records"][2:]
        leak_check = self.leak_probe.verify_temporal_counterfactual(
            _guarded_builder,
            hist_recs,
            fut_recs,
        )
        return {
            "mode": "degraded",
            "quarantined_events": [
                q
                for r in frame_res["routes"]
                for q in r["guard"]["quarantined"]
            ],
            "wx_fallback_tiers": [
                {
                    "segment_id": wx["segment_id"],
                    "source_tier": wx["source_tier"],
                    "ood_rejected_stations": wx["ood_rejected_stations"],
                    "reason_codes": wx["reason_codes"],
                }
                for r in frame_res["routes"]
                for wx in r["weather"]["readings"]
            ],
            "zero_variance_diagnostics": [
                r["welford"]["diagnostics"] for r in frame_res["routes"] if r["welford"]["diagnostics"]
            ],
            "temporal_counterfactual": leak_check.to_dict(),
            "probe_report": probe_res.to_dict(),
        }
