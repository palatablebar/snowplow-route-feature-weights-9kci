"""Feature-frame segment evidence weighting.

The recommendation frame compares road segments collected by different
generations of snowplow vehicles (v1 old trucks vs v3 new trucks).  A broken
ice-film probe must not cause the whole segment to be dropped (that would hide
black ice on the coldest corridor), but a nominal default thickness must not be
treated as a measured reading and crowd out genuinely measured segments.

The weighting contract implemented here is:

* The risk priority logit stays a pure function of the canonical physical
  features (converted salt ``g/m2``, ice ``mm``) plus the weather cold term,
  so equal road-condition / thickness values produce equal risk logits.
* Each segment carries an evidence reliability ``r``: measured ice probes get
  ``r = 1.0``; probe-missing segments get a weather-modulated factor bounded by
  ``missing_reliability_cap < 1.0``.  Weather participates through the resolved
  weather confidence (tier1 live > tier2 neighbor > tier3 baseline) and the
  cold-severity of the road temperature (dark-ice plausibility).
* The reliability is folded into the attention logit as
  ``logit_eff = logit + T * ln(r)``; the packer's temperature softmax then
  yields weights proportional to ``r * exp(logit / T)``.  For two segments
  with identical road condition and thickness the risk logits are equal, hence
  ``w_missing / w_measured = r_missing < 1`` — the missing segment is always
  weighted lower than the measured one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

#: Reason codes surfaced on frame segments / ledger when evidence is discounted.
REASON_SEGMENT_MEASURED = "SEGMENT_MEASURED_FULL_WEIGHT"
REASON_ICE_PROBE_MISSING = "ICE_PROBE_MISSING_WEIGHT_DISCOUNTED"
REASON_WEATHER_WEIGHTED = "WEATHER_PARTICIPATED_SEGMENT_WEIGHT"

#: Audit event types for the feature-frame ledger.
EVENT_FRAME_BUILT = "FEATURE_FRAME_BUILT"
EVENT_PROBE_RECOVERY_RECOMPUTE = "ICE_PROBE_RECOVERY_RECOMPUTE"


def clip_unit(value: float) -> float:
    """Clip a finite scalar into ``[0.0, 1.0]``."""
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


def cold_severity(
    road_temp_c: float,
    cold_reference_c: float = 0.0,
    severity_span_c: float = 30.0,
) -> float:
    """Normalized cold severity: ``0`` at/above the reference, ``1`` at span below.

    Cold pavement is the physical driver of black-ice formation; the default
    span of 30 C maps the sample corridor's lapse-corrected -30.8 C segment to
    essentially full severity.
    """
    span = max(float(severity_span_c), 1e-6)
    temp = float(road_temp_c) if math.isfinite(road_temp_c) else float(cold_reference_c)
    return clip_unit((float(cold_reference_c) - temp) / span)


def weather_ice_risk_mm(
    road_temp_c: float,
    base_mm: float = 1.0,
    mm_per_cold_degree: float = 0.15,
    max_mm: float = 10.0,
    cold_reference_c: float = 0.0,
) -> float:
    """Weather-informed potential ice-film risk proxy (mm-equivalent).

    This is a decision-support risk signal for probe-missing segments, never a
    replacement measurement: it is reported alongside the canonical nominal
    thickness and the missing mask, and it modulates the evidence weight rather
    than overwriting the converted feature value.
    """
    temp = float(road_temp_c) if math.isfinite(road_temp_c) else float(cold_reference_c)
    cold_degrees = max(0.0, float(cold_reference_c) - temp)
    estimate = float(base_mm) + cold_degrees * float(mm_per_cold_degree)
    return min(float(max_mm), max(0.0, estimate))


@dataclass(frozen=True)
class IceProbeWeightPolicy:
    """Configuration for weather-participated missing-ice reliability."""

    #: Reliability range for an ice-probe-missing segment.  The cap is always
    #: strictly below 1.0 so the equal-feature ordering invariant holds.
    missing_reliability_floor: float = 0.35
    missing_reliability_cap: float = 0.80
    #: Blend weights for weather confidence vs cold severity (normalized).
    weather_confidence_weight: float = 0.60
    cold_severity_weight: float = 0.40
    cold_reference_c: float = 0.0
    cold_severity_span_c: float = 30.0
    weather_ice_risk_base_mm: float = 1.0
    weather_ice_risk_mm_per_c: float = 0.15
    weather_ice_risk_max_mm: float = 10.0

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "IceProbeWeightPolicy":
        if not raw:
            return cls()
        fields = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        kwargs: dict[str, float] = {}
        for key, value in raw.items():
            if key in fields and value is not None:
                kwargs[str(key)] = float(value)
        return cls(**kwargs)

    def validate(self) -> None:
        if not (0.0 <= self.missing_reliability_floor <= 1.0):
            raise ValueError("missing_reliability_floor must be within [0, 1]")
        if not (0.0 < self.missing_reliability_cap <= 1.0):
            raise ValueError("missing_reliability_cap must be in (0, 1]")
        if self.missing_reliability_cap >= 1.0:
            raise ValueError(
                "missing_reliability_cap must be strictly below 1.0 so that "
                "equal-feature missing segments weigh less than measured ones"
            )
        if self.missing_reliability_floor > self.missing_reliability_cap:
            raise ValueError("missing_reliability_floor must not exceed cap")
        if self.cold_severity_span_c <= 0.0:
            raise ValueError("cold_severity_span_c must be positive")
        if self.weather_ice_risk_max_mm < 0.0 or self.weather_ice_risk_base_mm < 0.0:
            raise ValueError("ice risk mm bounds must be non-negative")

    @property
    def weather_blend_denominator(self) -> float:
        return max(0.0, self.weather_confidence_weight + self.cold_severity_weight)


@dataclass(frozen=True)
class SegmentWeighting:
    """Per-segment evidence weighting result."""

    reliability: float
    weather_evidence_score: float
    cold_severity: float
    weather_ice_risk_mm: float
    weight_basis: str
    reason_codes: tuple[str, ...]


def evaluate_segment_weighting(
    *,
    ice_missing: bool,
    road_temp_c: float,
    weather_confidence: float,
    weather_tier: str = "",
    policy: IceProbeWeightPolicy | None = None,
) -> SegmentWeighting:
    """Compute the evidence reliability and weather diagnostics for one segment.

    Measured ice probes are full-reliability.  Missing probes receive a
    weather-modulated discount in ``[floor, cap]`` with ``cap < 1``.
    """
    pol = policy or IceProbeWeightPolicy()
    cold = cold_severity(
        road_temp_c,
        cold_reference_c=pol.cold_reference_c,
        severity_span_c=pol.cold_severity_span_c,
    )
    confidence = clip_unit(weather_confidence)
    denom = pol.weather_blend_denominator
    if denom <= 0.0:
        evidence_score = cold
    else:
        evidence_score = clip_unit(
            (
                pol.weather_confidence_weight * confidence
                + pol.cold_severity_weight * cold
            )
            / denom
        )
    risk_mm = weather_ice_risk_mm(
        road_temp_c,
        base_mm=pol.weather_ice_risk_base_mm,
        mm_per_cold_degree=pol.weather_ice_risk_mm_per_c,
        max_mm=pol.weather_ice_risk_max_mm,
        cold_reference_c=pol.cold_reference_c,
    )

    if not ice_missing:
        return SegmentWeighting(
            reliability=1.0,
            weather_evidence_score=evidence_score,
            cold_severity=cold,
            weather_ice_risk_mm=risk_mm,
            weight_basis="MEASURED_ICE_FULL_RELIABILITY",
            reason_codes=(REASON_SEGMENT_MEASURED,),
        )

    reliability = (
        pol.missing_reliability_floor
        + (pol.missing_reliability_cap - pol.missing_reliability_floor) * evidence_score
    )
    reliability = min(pol.missing_reliability_cap, max(pol.missing_reliability_floor, reliability))
    reasons = [REASON_ICE_PROBE_MISSING]
    if weather_tier:
        reasons.append(REASON_WEATHER_WEIGHTED)
    return SegmentWeighting(
        reliability=reliability,
        weather_evidence_score=evidence_score,
        cold_severity=cold,
        weather_ice_risk_mm=risk_mm,
        weight_basis="WEATHER_MODULATED_MISSING_RELIABILITY",
        reason_codes=tuple(reasons),
    )


def reliability_adjusted_logit(priority_logit: float, reliability: float, temperature: float) -> float:
    """Fold an evidence reliability into a softmax logit.

    With packer temperature ``T`` the softmax of ``logit + T*ln(r)`` is
    proportional to ``r * exp(logit / T)`` — the reliability-gated attention.
    """
    temp = max(float(temperature), 1e-6)
    r = min(1.0, max(float(reliability), 1e-9))
    if not math.isfinite(float(priority_logit)):
        return float(priority_logit)
    return float(priority_logit) + temp * math.log(r)


def gated_softmax_weights(
    priorities: tuple[float, ...] | list[float],
    reliabilities: tuple[float, ...] | list[float],
    temperature: float = 1.0,
    mask: tuple[int, ...] | list[int] | None = None,
) -> tuple[float, ...]:
    """Reference implementation of reliability-gated masked softmax weights.

    ``w_i = r_i * exp(p_i / T) / sum_j r_j * exp(p_j / T)`` over active,
    finite positions.  The pipeline obtains the same numbers from the batch
    packer by passing :func:`reliability_adjusted_logit` as the priority.
    """
    if len(priorities) != len(reliabilities):
        raise ValueError("priorities and reliabilities length mismatch")
    temp = max(float(temperature), 1e-6)
    active = [
        i
        for i, (p, r) in enumerate(zip(priorities, reliabilities))
        if (mask is None or int(mask[i]) == 1)
        and math.isfinite(float(p))
        and math.isfinite(float(r))
        and r > 0.0
    ]
    if not active:
        return tuple(0.0 for _ in priorities)
    max_logit = max(float(priorities[i]) / temp for i in active)
    raw = {
        i: float(reliabilities[i]) * math.exp(float(priorities[i]) / temp - max_logit)
        for i in active
    }
    denom = sum(raw.values())
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(active)
        return tuple(uniform if i in active else 0.0 for i in range(len(priorities)))
    return tuple((raw[i] / denom) if i in raw else 0.0 for i in range(len(priorities)))
