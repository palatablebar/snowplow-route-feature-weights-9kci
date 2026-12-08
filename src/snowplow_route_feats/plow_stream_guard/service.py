from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable

from .contracts import (
    FUTURE_OUTCOME_FIELDS,
    MISSING_SENTINEL_NUMS,
    MISSING_SENTINEL_STRS,
    NUMERIC_OBSERVATION_FIELDS,
    GuardedTelemetryRecord,
    QuarantinedTelemetryEntry,
    StreamGuardResult,
    TelemetryPacket,
)


def parse_utc_timestamp(value: str | float | int) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid timestamp")
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num):
            raise ValueError(f"Non-finite numeric timestamp: {value}")
        return num
    text = str(value).strip()
    if not text:
        raise ValueError("Empty timestamp string")
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return float(int(text))
    normalized = text.replace("Z", "+00:00") if text.endswith("Z") else text
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


def _sanitize_numeric_observation(raw: Any) -> tuple[float | None, bool]:
    if raw is None or isinstance(raw, bool):
        return None, raw is not None
    if isinstance(raw, str):
        token = raw.strip().upper()
        if token in MISSING_SENTINEL_STRS:
            return None, True
        cleaned = raw.strip().replace(",", "")
        try:
            num = float(cleaned)
        except ValueError:
            return None, True
    elif isinstance(raw, (int, float)):
        num = float(raw)
    else:
        return None, True
    if not math.isfinite(num):
        return None, True
    if num in MISSING_SENTINEL_NUMS or num <= -900.0:
        return None, True
    return num, False


class PlowStreamGuardService:
    def __init__(self, max_lookback_sec: float | None = None) -> None:
        self._max_lookback_sec = max_lookback_sec

    def guard_stream(
        self,
        packets: Iterable[TelemetryPacket | dict[str, Any]],
        infer_ts: str | float | int,
    ) -> StreamGuardResult:
        infer_epoch = parse_utc_timestamp(infer_ts)
        quarantined: list[QuarantinedTelemetryEntry] = []
        dedup_map: dict[tuple[str, str, float], tuple[GuardedTelemetryRecord, int]] = {}
        stripped_future_fields = 0
        sentinel_isolated_count = 0
        dedup_dropped_count = 0

        for item in packets:
            pkt = item if isinstance(item, TelemetryPacket) else TelemetryPacket.from_mapping(item)
            if not pkt.truck_id or not pkt.segment_id:
                quarantined.append(
                    QuarantinedTelemetryEntry(
                        truck_id=pkt.truck_id,
                        segment_id=pkt.segment_id,
                        obs_ts_raw=str(pkt.obs_ts),
                        obs_epoch_sec=None,
                        infer_epoch_sec=infer_epoch,
                        reason_code="MALFORMED_STREAM_KEY",
                        detail="Missing truck_id or segment_id",
                    )
                )
                continue
            try:
                obs_epoch = parse_utc_timestamp(pkt.obs_ts)
            except ValueError as exc:
                quarantined.append(
                    QuarantinedTelemetryEntry(
                        truck_id=pkt.truck_id,
                        segment_id=pkt.segment_id,
                        obs_ts_raw=str(pkt.obs_ts),
                        obs_epoch_sec=None,
                        infer_epoch_sec=infer_epoch,
                        reason_code="INVALID_OBSERVATION_TS",
                        detail=str(exc),
                    )
                )
                continue

            if obs_epoch > infer_epoch:
                quarantined.append(
                    QuarantinedTelemetryEntry(
                        truck_id=pkt.truck_id,
                        segment_id=pkt.segment_id,
                        obs_ts_raw=str(pkt.obs_ts),
                        obs_epoch_sec=obs_epoch,
                        infer_epoch_sec=infer_epoch,
                        reason_code="FUTURE_MELT_FEEDBACK_LEAK",
                        detail=f"obs_epoch={obs_epoch:.3f} exceeds infer_epoch={infer_epoch:.3f}",
                    )
                )
                continue

            if self._max_lookback_sec is not None and (infer_epoch - obs_epoch) > self._max_lookback_sec:
                quarantined.append(
                    QuarantinedTelemetryEntry(
                        truck_id=pkt.truck_id,
                        segment_id=pkt.segment_id,
                        obs_ts_raw=str(pkt.obs_ts),
                        obs_epoch_sec=obs_epoch,
                        infer_epoch_sec=infer_epoch,
                        reason_code="EXPIRED_TELEMETRY_WINDOW",
                        detail=f"Age {(infer_epoch - obs_epoch):.1f}s exceeds lookback limit",
                    )
                )
                continue

            future_hits = [k for k in FUTURE_OUTCOME_FIELDS if k in pkt.extra_fields and pkt.extra_fields[k] is not None]
            reason_codes: list[str] = []
            if future_hits:
                stripped_future_fields += len(future_hits)
                reason_codes.append("FUTURE_OUTCOME_FIELD_STRIPPED")

            cleaned_values: dict[str, float | None] = {}
            missing_fields: list[str] = []
            has_sentinel = False
            for fname in NUMERIC_OBSERVATION_FIELDS:
                raw_val = getattr(pkt, fname)
                clean_val, is_sentinel = _sanitize_numeric_observation(raw_val)
                cleaned_values[fname] = clean_val
                if clean_val is None:
                    missing_fields.append(fname)
                if is_sentinel:
                    has_sentinel = True
                    sentinel_isolated_count += 1
            if has_sentinel:
                reason_codes.append("SENSOR_SENTINEL_ISOLATED")

            lane_width = pkt.lane_width_m if math.isfinite(pkt.lane_width_m) and pkt.lane_width_m > 0.5 else 3.75
            record = GuardedTelemetryRecord(
                truck_id=pkt.truck_id,
                segment_id=pkt.segment_id,
                stake_km=float(pkt.stake_km),
                obs_epoch_sec=obs_epoch,
                seq_no=pkt.seq_no,
                salt_spread_val=cleaned_values["salt_spread_val"],
                salt_unit=pkt.salt_unit or "g/m2",
                lane_width_m=lane_width,
                ice_thickness_val=cleaned_values["ice_thickness_val"],
                ice_unit=pkt.ice_unit or "mm",
                moisture_pct=cleaned_values["moisture_pct"],
                grade_pct=cleaned_values["grade_pct"],
                elevation_m=cleaned_values["elevation_m"],
                brine_prewet_pct=cleaned_values["brine_prewet_pct"],
                station_id=pkt.station_id,
                missing_fields=tuple(missing_fields),
                reason_codes=tuple(reason_codes),
            )
            dedup_key = (record.truck_id, record.segment_id, record.obs_epoch_sec)
            existing = dedup_map.get(dedup_key)
            if existing is None:
                dedup_map[dedup_key] = (record, record.seq_no)
            else:
                dedup_dropped_count += 1
                prev_rec, prev_seq = existing
                if (record.seq_no, record.station_id) >= (prev_seq, prev_rec.station_id):
                    dedup_map[dedup_key] = (record, record.seq_no)

        ordered = tuple(
            rec
            for _, (rec, _) in sorted(
                dedup_map.items(),
                key=lambda kv: (kv[0][2], kv[0][0], kv[0][1]),
            )
        )
        return StreamGuardResult(
            infer_epoch_sec=infer_epoch,
            accepted=ordered,
            quarantined=tuple(quarantined),
            stripped_future_fields=stripped_future_fields,
            sentinel_isolated_count=sentinel_isolated_count,
            dedup_dropped_count=dedup_dropped_count,
        )
