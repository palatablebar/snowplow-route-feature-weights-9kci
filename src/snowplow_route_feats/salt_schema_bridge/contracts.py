from __future__ import annotations

from dataclasses import dataclass
from typing import Any


SUPPORTED_GENERATIONS: tuple[str, ...] = ("v1", "v2", "v3")

DEFAULT_BIN_EDGES: dict[str, dict[str, tuple[float, ...]]] = {
    "v1": {
        "salt_rate_gm2": (0.0, 12.0, 22.0, 35.0, 60.0),
        "ice_film_mm": (0.0, 1.5, 4.0, 8.0, 18.0),
    },
    "v2": {
        "salt_rate_gm2": (0.0, 10.0, 18.0, 28.0, 42.0, 65.0),
        "ice_film_mm": (0.0, 1.0, 2.5, 5.0, 9.0, 20.0),
    },
    "v3": {
        "salt_rate_gm2": (0.0, 8.0, 15.0, 24.0, 34.0, 48.0, 70.0),
        "ice_film_mm": (0.0, 0.8, 2.0, 3.8, 6.5, 11.0, 24.0),
    },
}


@dataclass(frozen=True)
class SchemaBridgeInput:
    segment_id: str
    source_generation: str
    salt_spread_val: float | None
    salt_unit: str = "g/m2"
    lane_width_m: float = 3.75
    ice_thickness_val: float | None = None
    ice_unit: str = "mm"
    brine_prewet_pct: float | None = None
    road_temp_c: float = -8.0

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], default_gen: str = "v2") -> SchemaBridgeInput:
        return cls(
            segment_id=str(raw.get("segment_id", "")).strip(),
            source_generation=str(raw.get("source_generation") or raw.get("schema_version") or default_gen).strip().lower(),
            salt_spread_val=None if raw.get("salt_spread_val") is None else float(raw["salt_spread_val"]),
            salt_unit=str(raw.get("salt_unit", "g/m2")).strip(),
            lane_width_m=float(raw.get("lane_width_m", 3.75)),
            ice_thickness_val=None if raw.get("ice_thickness_val") is None else float(raw["ice_thickness_val"]),
            ice_unit=str(raw.get("ice_unit", "mm")).strip(),
            brine_prewet_pct=None if raw.get("brine_prewet_pct") is None else float(raw["brine_prewet_pct"]),
            road_temp_c=float(raw.get("road_temp_c", -8.0)),
        )


@dataclass(frozen=True)
class BridgedSaltFeature:
    segment_id: str
    source_generation: str
    target_generation: str
    salt_rate_gm2: float
    ice_film_mm: float
    brine_prewet_pct: float
    salt_bin: int
    ice_bin: int
    quantile_position_salt: float
    quantile_position_ice: float
    thermal_salt_demand: float
    salt_missing: bool
    ice_missing: bool
    schema_bridged: bool
    contract_hash: str
    cache_hit: bool
    notes: tuple[str, ...]
    #: Source-generation edge quantile positions retained as bridge diagnostics.
    #: The recommendation-facing ``salt_bin``/``ice_bin`` are always computed on
    #: the converted physical value against the active target contract edges, so
    #: equal converted values never drift with the reporting vehicle generation.
    source_quantile_position_salt: float | None = None
    source_quantile_position_ice: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "source_generation": self.source_generation,
            "target_generation": self.target_generation,
            "salt_rate_gm2": round(self.salt_rate_gm2, 6),
            "ice_film_mm": round(self.ice_film_mm, 6),
            "brine_prewet_pct": round(self.brine_prewet_pct, 6),
            "salt_bin": self.salt_bin,
            "ice_bin": self.ice_bin,
            "quantile_position_salt": round(self.quantile_position_salt, 6),
            "quantile_position_ice": round(self.quantile_position_ice, 6),
            "source_quantile_position_salt": (
                None
                if self.source_quantile_position_salt is None
                else round(self.source_quantile_position_salt, 6)
            ),
            "source_quantile_position_ice": (
                None
                if self.source_quantile_position_ice is None
                else round(self.source_quantile_position_ice, 6)
            ),
            "thermal_salt_demand": round(self.thermal_salt_demand, 6),
            "salt_missing": self.salt_missing,
            "ice_missing": self.ice_missing,
            "schema_bridged": self.schema_bridged,
            "contract_hash": self.contract_hash,
            "cache_hit": self.cache_hit,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class SchemaBridgeResult:
    target_generation: str
    contract_hash: str
    items: tuple[BridgedSaltFeature, ...]
    cache_hits: int
    cache_misses: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_generation": self.target_generation,
            "contract_hash": self.contract_hash,
            "count": len(self.items),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "items": [item.to_dict() for item in self.items],
        }
