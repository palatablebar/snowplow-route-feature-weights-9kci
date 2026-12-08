from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CORRIDOR_STAT_CHANNELS: tuple[str, ...] = ("moisture_pct", "grade_pct", "elevation_m")


@dataclass(frozen=True)
class CorridorObservation:
    segment_id: str
    moisture_pct: float | None = None
    grade_pct: float | None = None
    elevation_m: float | None = None

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> CorridorObservation:
        return cls(
            segment_id=str(raw.get("segment_id", "")).strip(),
            moisture_pct=None if raw.get("moisture_pct") is None else float(raw["moisture_pct"]),
            grade_pct=None if raw.get("grade_pct") is None else float(raw["grade_pct"]),
            elevation_m=None if raw.get("elevation_m") is None else float(raw["elevation_m"]),
        )


@dataclass
class WelfordAccumulatorState:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_val: float | None = None
    max_val: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "min_val": self.min_val,
            "max_val": self.max_val,
        }


@dataclass(frozen=True)
class ChannelWelfordSummary:
    channel: str
    count: int
    mean: float
    variance: float
    std: float
    min_val: float | None
    max_val: float | None
    zero_variance: bool
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "zero_variance": self.zero_variance,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class CorridorStatReport:
    corridor_id: str
    summaries: dict[str, ChannelWelfordSummary]
    standardized_rows: tuple[dict[str, Any], ...]
    diagnostics: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor_id": self.corridor_id,
            "summaries": {k: v.to_dict() for k, v in self.summaries.items()},
            "standardized_rows": [dict(row) for row in self.standardized_rows],
            "diagnostics": list(self.diagnostics),
        }
