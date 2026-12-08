from __future__ import annotations

from dataclasses import dataclass
from typing import Any


TIER_LIVE_STATION = "LIVE_STATION"
TIER_NEIGHBOR_STAKE = "NEIGHBOR_STAKE"
TIER_CORRIDOR_BASELINE = "CORRIDOR_BASELINE"

DEFAULT_PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "air_temp_c": (-48.0, 42.0),
    "road_temp_c": (-52.0, 55.0),
    "humidity_pct": (4.0, 100.0),
    "wind_mps": (0.0, 58.0),
    "precip_mm_h": (0.0, 110.0),
}


@dataclass(frozen=True)
class StationSnapshot:
    station_id: str
    corridor_id: str
    stake_km: float
    elevation_m: float
    obs_ts: str | float | int
    status: str
    air_temp_c: float | None
    road_temp_c: float | None
    humidity_pct: float | None
    wind_mps: float | None
    precip_mm_h: float | None

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> StationSnapshot:
        def _opt_float(key: str) -> float | None:
            val = raw.get(key)
            if val is None or isinstance(val, bool):
                return None
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            return None if f <= -900.0 else f

        return cls(
            station_id=str(raw.get("station_id", "")).strip(),
            corridor_id=str(raw.get("corridor_id", "")).strip(),
            stake_km=float(raw.get("stake_km", 0.0)),
            elevation_m=float(raw.get("elevation_m", 0.0)),
            obs_ts=raw.get("obs_ts", 0.0),
            status=str(raw.get("status", "ONLINE")).strip().upper(),
            air_temp_c=_opt_float("air_temp_c"),
            road_temp_c=_opt_float("road_temp_c"),
            humidity_pct=_opt_float("humidity_pct"),
            wind_mps=_opt_float("wind_mps"),
            precip_mm_h=_opt_float("precip_mm_h"),
        )


@dataclass(frozen=True)
class CorridorBaselineProfile:
    corridor_id: str
    season_band: str
    air_temp_c: float
    air_temp_std: float
    road_temp_c: float
    road_temp_std: float
    humidity_pct: float
    humidity_std: float
    wind_mps: float
    wind_std: float
    precip_mm_h: float
    precip_std: float


@dataclass(frozen=True)
class WeatherSegmentQuery:
    segment_id: str
    corridor_id: str
    stake_km: float
    elevation_m: float
    season_band: str
    primary_station_id: str


@dataclass(frozen=True)
class OodCheckOutcome:
    is_ood: bool
    energy_score: float
    calibrated_confidence: float
    violated_bounds: tuple[str, ...]
    reason_code: str


@dataclass(frozen=True)
class ResolvedWeatherReading:
    segment_id: str
    corridor_id: str
    source_tier: str
    source_station_id: str
    air_temp_c: float
    road_temp_c: float
    humidity_pct: float
    wind_mps: float
    precip_mm_h: float
    energy_score: float
    calibrated_confidence: float
    ood_rejected_stations: tuple[str, ...]
    baseline_stale_flag: bool
    reason_codes: tuple[str, ...]
    contract_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "corridor_id": self.corridor_id,
            "source_tier": self.source_tier,
            "source_station_id": self.source_station_id,
            "air_temp_c": round(self.air_temp_c, 4),
            "road_temp_c": round(self.road_temp_c, 4),
            "humidity_pct": round(self.humidity_pct, 4),
            "wind_mps": round(self.wind_mps, 4),
            "precip_mm_h": round(self.precip_mm_h, 4),
            "energy_score": round(self.energy_score, 4),
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "ood_rejected_stations": list(self.ood_rejected_stations),
            "baseline_stale_flag": self.baseline_stale_flag,
            "reason_codes": list(self.reason_codes),
            "contract_hash": self.contract_hash,
        }


@dataclass(frozen=True)
class WeatherResolveBatchResult:
    contract_hash: str
    readings: tuple[ResolvedWeatherReading, ...]
    tier_counts: dict[str, int]
    ood_rejection_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_hash": self.contract_hash,
            "count": len(self.readings),
            "tier_counts": dict(self.tier_counts),
            "ood_rejection_count": self.ood_rejection_count,
            "readings": [r.to_dict() for r in self.readings],
        }
