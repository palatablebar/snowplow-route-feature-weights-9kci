from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


MISSING_SENTINEL_NUMS: frozenset[float] = frozenset({-999.0, -9999.0, -99999.0})
MISSING_SENTINEL_STRS: frozenset[str] = frozenset({
    "",
    "-",
    "N/A",
    "NA",
    "NULL",
    "NONE",
    "ERR",
    "SENSOR_ERR",
    "OFFLINE",
    "UNKNOWN",
    "NAN",
})
FUTURE_OUTCOME_FIELDS: tuple[str, ...] = (
    "melt_feedback_2h",
    "post_plow_friction",
    "accident_after_dispatch",
    "residual_snow_label_1h",
)
NUMERIC_OBSERVATION_FIELDS: tuple[str, ...] = (
    "salt_spread_val",
    "ice_thickness_val",
    "moisture_pct",
    "grade_pct",
    "elevation_m",
    "brine_prewet_pct",
)


@dataclass(frozen=True)
class TelemetryPacket:
    truck_id: str
    segment_id: str
    stake_km: float
    obs_ts: str | float | int
    seq_no: int = 0
    salt_spread_val: Any = None
    salt_unit: str = "g/m2"
    lane_width_m: float = 3.75
    ice_thickness_val: Any = None
    ice_unit: str = "mm"
    moisture_pct: Any = None
    grade_pct: Any = None
    elevation_m: Any = None
    brine_prewet_pct: Any = None
    station_id: str = ""
    extra_fields: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> TelemetryPacket:
        known = {
            "truck_id",
            "segment_id",
            "stake_km",
            "obs_ts",
            "seq_no",
            "salt_spread_val",
            "salt_unit",
            "lane_width_m",
            "ice_thickness_val",
            "ice_unit",
            "moisture_pct",
            "grade_pct",
            "elevation_m",
            "brine_prewet_pct",
            "station_id",
        }
        extras = {k: v for k, v in raw.items() if k not in known}
        return cls(
            truck_id=str(raw.get("truck_id", "")).strip(),
            segment_id=str(raw.get("segment_id", "")).strip(),
            stake_km=float(raw.get("stake_km", 0.0)),
            obs_ts=raw.get("obs_ts", ""),
            seq_no=int(raw.get("seq_no", 0)),
            salt_spread_val=raw.get("salt_spread_val"),
            salt_unit=str(raw.get("salt_unit", "g/m2")).strip(),
            lane_width_m=float(raw.get("lane_width_m", 3.75)),
            ice_thickness_val=raw.get("ice_thickness_val"),
            ice_unit=str(raw.get("ice_unit", "mm")).strip(),
            moisture_pct=raw.get("moisture_pct"),
            grade_pct=raw.get("grade_pct"),
            elevation_m=raw.get("elevation_m"),
            brine_prewet_pct=raw.get("brine_prewet_pct"),
            station_id=str(raw.get("station_id", "")).strip(),
            extra_fields=extras,
        )


@dataclass(frozen=True)
class GuardedTelemetryRecord:
    truck_id: str
    segment_id: str
    stake_km: float
    obs_epoch_sec: float
    seq_no: int
    salt_spread_val: float | None
    salt_unit: str
    lane_width_m: float
    ice_thickness_val: float | None
    ice_unit: str
    moisture_pct: float | None
    grade_pct: float | None
    elevation_m: float | None
    brine_prewet_pct: float | None
    station_id: str
    missing_fields: tuple[str, ...]
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "truck_id": self.truck_id,
            "segment_id": self.segment_id,
            "stake_km": self.stake_km,
            "obs_epoch_sec": self.obs_epoch_sec,
            "seq_no": self.seq_no,
            "salt_spread_val": self.salt_spread_val,
            "salt_unit": self.salt_unit,
            "lane_width_m": self.lane_width_m,
            "ice_thickness_val": self.ice_thickness_val,
            "ice_unit": self.ice_unit,
            "moisture_pct": self.moisture_pct,
            "grade_pct": self.grade_pct,
            "elevation_m": self.elevation_m,
            "brine_prewet_pct": self.brine_prewet_pct,
            "station_id": self.station_id,
            "missing_fields": list(self.missing_fields),
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class QuarantinedTelemetryEntry:
    truck_id: str
    segment_id: str
    obs_ts_raw: str
    obs_epoch_sec: float | None
    infer_epoch_sec: float
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "truck_id": self.truck_id,
            "segment_id": self.segment_id,
            "obs_ts_raw": self.obs_ts_raw,
            "obs_epoch_sec": self.obs_epoch_sec,
            "infer_epoch_sec": self.infer_epoch_sec,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class StreamGuardResult:
    infer_epoch_sec: float
    accepted: tuple[GuardedTelemetryRecord, ...]
    quarantined: tuple[QuarantinedTelemetryEntry, ...]
    stripped_future_fields: int
    sentinel_isolated_count: int
    dedup_dropped_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "infer_epoch_sec": self.infer_epoch_sec,
            "accepted_count": len(self.accepted),
            "quarantined_count": len(self.quarantined),
            "stripped_future_fields": self.stripped_future_fields,
            "sentinel_isolated_count": self.sentinel_isolated_count,
            "dedup_dropped_count": self.dedup_dropped_count,
            "accepted": [r.to_dict() for r in self.accepted],
            "quarantined": [q.to_dict() for q in self.quarantined],
        }
