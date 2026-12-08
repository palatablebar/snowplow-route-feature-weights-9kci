from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalSliceInput:
    slice_id: str
    baseline_bins: tuple[int, ...]
    current_bins: tuple[int, ...]
    wx_tiers: tuple[str, ...]
    ood_flags: tuple[bool, ...]
    leak_violations: int = 0

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> EvalSliceInput:
        return cls(
            slice_id=str(raw.get("slice_id", "default")).strip(),
            baseline_bins=tuple(int(x) for x in raw.get("baseline_bins", ())),
            current_bins=tuple(int(x) for x in raw.get("current_bins", ())),
            wx_tiers=tuple(str(t) for t in raw.get("wx_tiers", ())),
            ood_flags=tuple(bool(f) for f in raw.get("ood_flags", ())),
            leak_violations=int(raw.get("leak_violations", 0)),
        )


@dataclass(frozen=True)
class SliceProbeMetrics:
    slice_id: str
    status: str
    sample_count: int
    psi: float
    psi_drift_alert: bool
    live_coverage_ratio: float
    neighbor_fallback_ratio: float
    baseline_fallback_ratio: float
    ood_rejection_rate: float
    leak_violations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "status": self.status,
            "sample_count": self.sample_count,
            "psi": round(self.psi, 6),
            "psi_drift_alert": self.psi_drift_alert,
            "live_coverage_ratio": round(self.live_coverage_ratio, 6),
            "neighbor_fallback_ratio": round(self.neighbor_fallback_ratio, 6),
            "baseline_fallback_ratio": round(self.baseline_fallback_ratio, 6),
            "ood_rejection_rate": round(self.ood_rejection_rate, 6),
            "leak_violations": self.leak_violations,
        }


@dataclass(frozen=True)
class LeakCounterfactualResult:
    passed: bool
    max_abs_diff: float
    base_vector: tuple[float, ...]
    perturbed_vector: tuple[float, ...]
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "max_abs_diff": self.max_abs_diff,
            "base_vector": [round(x, 8) for x in self.base_vector],
            "perturbed_vector": [round(x, 8) for x in self.perturbed_vector],
            "status": self.status,
        }


@dataclass(frozen=True)
class ProbeEvaluationReport:
    slice_metrics: tuple[SliceProbeMetrics, ...]
    empty_slice_count: int
    drift_alert_count: int
    total_leak_violations: int
    mean_psi: float
    overall_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "empty_slice_count": self.empty_slice_count,
            "drift_alert_count": self.drift_alert_count,
            "total_leak_violations": self.total_leak_violations,
            "mean_psi": round(self.mean_psi, 6),
            "slice_metrics": [s.to_dict() for s in self.slice_metrics],
        }
