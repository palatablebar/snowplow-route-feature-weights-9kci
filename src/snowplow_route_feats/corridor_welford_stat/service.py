from __future__ import annotations

from decimal import Decimal, getcontext
import math
from typing import Any, Iterable

from .contracts import (
    CORRIDOR_STAT_CHANNELS,
    ChannelWelfordSummary,
    CorridorObservation,
    CorridorStatReport,
    WelfordAccumulatorState,
)


def decimal_reference_variance(values: Iterable[float]) -> tuple[float, float]:
    getcontext().prec = 64
    items = [Decimal(str(v)) for v in values]
    if not items:
        return 0.0, 0.0
    n = Decimal(len(items))
    mean = sum(items) / n
    m2 = sum((x - mean) * (x - mean) for x in items)
    return float(mean), float(m2 / n)


class CorridorWelfordStatService:
    def __init__(self, eps: float = 1e-8, zero_var_tol: float = 1e-12) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        self._eps = float(eps)
        self._zero_var_tol = float(zero_var_tol)

    @property
    def eps(self) -> float:
        return self._eps

    def update_state(self, state: WelfordAccumulatorState, value: float) -> WelfordAccumulatorState:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value in Welford update: {value}")
        state.count += 1
        delta = value - state.mean
        state.mean += delta / float(state.count)
        delta2 = value - state.mean
        state.m2 += delta * delta2
        if state.m2 < 0.0:
            state.m2 = 0.0
        state.min_val = value if state.min_val is None else min(state.min_val, value)
        state.max_val = value if state.max_val is None else max(state.max_val, value)
        return state

    def merge_states(
        self,
        left: WelfordAccumulatorState,
        right: WelfordAccumulatorState,
    ) -> WelfordAccumulatorState:
        if left.count == 0:
            return WelfordAccumulatorState(
                count=right.count,
                mean=right.mean,
                m2=right.m2,
                min_val=right.min_val,
                max_val=right.max_val,
            )
        if right.count == 0:
            return WelfordAccumulatorState(
                count=left.count,
                mean=left.mean,
                m2=left.m2,
                min_val=left.min_val,
                max_val=left.max_val,
            )
        total = left.count + right.count
        delta = right.mean - left.mean
        combined_mean = left.mean + delta * (float(right.count) / float(total))
        combined_m2 = left.m2 + right.m2 + (delta * delta) * (float(left.count) * float(right.count) / float(total))
        min_v = left.min_val if right.min_val is None else (
            right.min_val if left.min_val is None else min(left.min_val, right.min_val)
        )
        max_v = left.max_val if right.max_val is None else (
            right.max_val if left.max_val is None else max(left.max_val, right.max_val)
        )
        return WelfordAccumulatorState(
            count=total,
            mean=combined_mean,
            m2=max(0.0, combined_m2),
            min_val=min_v,
            max_val=max_v,
        )

    def summarize_state(self, channel: str, state: WelfordAccumulatorState) -> ChannelWelfordSummary:
        if state.count == 0:
            return ChannelWelfordSummary(
                channel=channel,
                count=0,
                mean=0.0,
                variance=0.0,
                std=math.sqrt(self._eps),
                min_val=None,
                max_val=None,
                zero_variance=True,
                reason_codes=("EMPTY_STAT_CHANNEL",),
            )
        variance = max(0.0, state.m2 / float(state.count))
        std = math.sqrt(variance + self._eps)
        is_zero_var = variance <= self._zero_var_tol
        codes = ("ZERO_VARIANCE_CHANNEL",) if is_zero_var else ()
        return ChannelWelfordSummary(
            channel=channel,
            count=state.count,
            mean=state.mean,
            variance=variance,
            std=std,
            min_val=state.min_val,
            max_val=state.max_val,
            zero_variance=is_zero_var,
            reason_codes=codes,
        )

    def standardize_value(self, value: float | None, summary: ChannelWelfordSummary) -> tuple[float, bool]:
        if value is None or not math.isfinite(value) or summary.count == 0:
            return 0.0, True
        if summary.zero_variance:
            return 0.0, False
        z = (value - summary.mean) / summary.std
        return z, False

    def compute_corridor_stats(
        self,
        corridor_id: str,
        observations: Iterable[CorridorObservation | dict[str, Any]],
        channels: tuple[str, ...] = CORRIDOR_STAT_CHANNELS,
    ) -> CorridorStatReport:
        obs_list = [
            item if isinstance(item, CorridorObservation) else CorridorObservation.from_mapping(item)
            for item in observations
        ]
        accumulators = {ch: WelfordAccumulatorState() for ch in channels}
        for obs in obs_list:
            for ch in channels:
                raw_val = getattr(obs, ch, None)
                if raw_val is not None and math.isfinite(float(raw_val)):
                    self.update_state(accumulators[ch], float(raw_val))

        summaries: dict[str, ChannelWelfordSummary] = {}
        diagnostics: list[str] = []
        for ch in channels:
            summary = self.summarize_state(ch, accumulators[ch])
            summaries[ch] = summary
            for code in summary.reason_codes:
                diagnostics.append(f"{ch}:{code}")

        standardized_rows: list[dict[str, Any]] = []
        for obs in obs_list:
            row: dict[str, Any] = {"segment_id": obs.segment_id}
            missing_channels: list[str] = []
            for ch in channels:
                raw_val = getattr(obs, ch, None)
                z_val, was_missing = self.standardize_value(
                    None if raw_val is None else float(raw_val),
                    summaries[ch],
                )
                row[f"{ch}_z"] = round(z_val, 8)
                if was_missing:
                    missing_channels.append(ch)
            row["missing_channels"] = missing_channels
            standardized_rows.append(row)

        return CorridorStatReport(
            corridor_id=corridor_id,
            summaries=summaries,
            standardized_rows=tuple(standardized_rows),
            diagnostics=tuple(diagnostics),
        )
