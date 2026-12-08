from __future__ import annotations

import math
from typing import Any, Callable, Iterable

from .contracts import (
    EvalSliceInput,
    LeakCounterfactualResult,
    ProbeEvaluationReport,
    SliceProbeMetrics,
)


def compute_psi(
    baseline_bins: tuple[int, ...] | list[int],
    current_bins: tuple[int, ...] | list[int],
    eps: float = 1e-6,
) -> tuple[float, str]:
    if not baseline_bins or not current_bins:
        return 0.0, "EMPTY_EVAL_SLICE"
    if len(baseline_bins) != len(current_bins):
        raise ValueError("baseline_bins and current_bins must have equal bin count")
    base_total = sum(max(0, int(c)) for c in baseline_bins)
    curr_total = sum(max(0, int(c)) for c in current_bins)
    if base_total == 0 or curr_total == 0:
        return 0.0, "EMPTY_EVAL_SLICE"

    psi = 0.0
    for b_cnt, c_cnt in zip(baseline_bins, current_bins):
        p = max(float(max(0, int(b_cnt))) / float(base_total), eps)
        q = max(float(max(0, int(c_cnt))) / float(curr_total), eps)
        psi += (q - p) * math.log(q / p)
    return max(0.0, psi), "OK"


class PlowLeakProbeService:
    def __init__(self, psi_alert_threshold: float = 0.25, eps: float = 1e-6) -> None:
        self._psi_alert_threshold = float(psi_alert_threshold)
        self._eps = float(eps)

    @property
    def psi_alert_threshold(self) -> float:
        return self._psi_alert_threshold

    def evaluate_slice(self, slice_input: EvalSliceInput | dict[str, Any]) -> SliceProbeMetrics:
        item = (
            slice_input
            if isinstance(slice_input, EvalSliceInput)
            else EvalSliceInput.from_mapping(slice_input)
        )
        psi_val, psi_status = compute_psi(item.baseline_bins, item.current_bins, eps=self._eps)
        tier_total = len(item.wx_tiers)
        ood_total = len(item.ood_flags)
        sample_count = max(sum(max(0, c) for c in item.current_bins), tier_total)

        if psi_status == "EMPTY_EVAL_SLICE" and tier_total == 0 and ood_total == 0:
            return SliceProbeMetrics(
                slice_id=item.slice_id,
                status="EMPTY_EVAL_SLICE",
                sample_count=0,
                psi=0.0,
                psi_drift_alert=False,
                live_coverage_ratio=0.0,
                neighbor_fallback_ratio=0.0,
                baseline_fallback_ratio=0.0,
                ood_rejection_rate=0.0,
                leak_violations=item.leak_violations,
            )

        if tier_total > 0:
            live_cnt = sum(1 for t in item.wx_tiers if t == "LIVE_STATION")
            neigh_cnt = sum(1 for t in item.wx_tiers if t == "NEIGHBOR_STAKE")
            base_cnt = sum(1 for t in item.wx_tiers if t == "CORRIDOR_BASELINE")
            live_ratio = live_cnt / float(tier_total)
            neigh_ratio = neigh_cnt / float(tier_total)
            base_ratio = base_cnt / float(tier_total)
        else:
            live_ratio = 0.0
            neigh_ratio = 0.0
            base_ratio = 0.0

        ood_rate = (
            sum(1 for flag in item.ood_flags if flag) / float(ood_total)
            if ood_total > 0
            else 0.0
        )
        drift_alert = psi_val >= self._psi_alert_threshold
        if psi_status == "EMPTY_EVAL_SLICE":
            status = "EMPTY_BIN_DISTRIBUTION"
        elif item.leak_violations > 0:
            status = "LEAK_VIOLATION_DETECTED"
        elif drift_alert:
            status = "PSI_DRIFT_ALERT"
        else:
            status = "PASS"

        return SliceProbeMetrics(
            slice_id=item.slice_id,
            status=status,
            sample_count=sample_count,
            psi=psi_val,
            psi_drift_alert=drift_alert,
            live_coverage_ratio=live_ratio,
            neighbor_fallback_ratio=neigh_ratio,
            baseline_fallback_ratio=base_ratio,
            ood_rejection_rate=ood_rate,
            leak_violations=item.leak_violations,
        )

    def evaluate_slices(
        self,
        slices: Iterable[EvalSliceInput | dict[str, Any]],
    ) -> ProbeEvaluationReport:
        slice_list = [self.evaluate_slice(s) for s in slices]
        if not slice_list:
            return ProbeEvaluationReport(
                slice_metrics=(),
                empty_slice_count=1,
                drift_alert_count=0,
                total_leak_violations=0,
                mean_psi=0.0,
                overall_status="EMPTY_EVAL_SLICE",
            )
        empty_count = sum(1 for s in slice_list if s.status in {"EMPTY_EVAL_SLICE", "EMPTY_BIN_DISTRIBUTION"})
        drift_count = sum(1 for s in slice_list if s.psi_drift_alert)
        total_leaks = sum(s.leak_violations for s in slice_list)
        non_empty_psis = [s.psi for s in slice_list if s.status not in {"EMPTY_EVAL_SLICE", "EMPTY_BIN_DISTRIBUTION"}]
        mean_psi = (sum(non_empty_psis) / float(len(non_empty_psis))) if non_empty_psis else 0.0

        if total_leaks > 0:
            overall = "LEAK_BLOCKED"
        elif empty_count == len(slice_list):
            overall = "EMPTY_EVAL_SLICE"
        elif drift_count > 0:
            overall = "DRIFT_ALERT"
        else:
            overall = "HEALTHY"

        return ProbeEvaluationReport(
            slice_metrics=tuple(slice_list),
            empty_slice_count=empty_count,
            drift_alert_count=drift_count,
            total_leak_violations=total_leaks,
            mean_psi=mean_psi,
            overall_status=overall,
        )

    def verify_temporal_counterfactual(
        self,
        feature_builder: Callable[[list[dict[str, Any]]], tuple[float, ...]],
        historical_records: list[dict[str, Any]],
        future_records: list[dict[str, Any]],
        tol: float = 1e-12,
    ) -> LeakCounterfactualResult:
        base_vec = tuple(float(x) for x in feature_builder(list(historical_records)))
        combined = list(historical_records) + list(future_records)
        perturbed_vec = tuple(float(x) for x in feature_builder(combined))
        if len(base_vec) != len(perturbed_vec):
            return LeakCounterfactualResult(
                passed=False,
                max_abs_diff=float("inf"),
                base_vector=base_vec,
                perturbed_vector=perturbed_vec,
                status="VECTOR_LENGTH_CHANGED",
            )
        max_diff = max((abs(a - b) for a, b in zip(base_vec, perturbed_vec)), default=0.0)
        passed = math.isfinite(max_diff) and max_diff <= tol
        return LeakCounterfactualResult(
            passed=passed,
            max_abs_diff=max_diff,
            base_vector=base_vec,
            perturbed_vector=perturbed_vec,
            status="ZERO_LEAKAGE_VERIFIED" if passed else "TEMPORAL_LEAKAGE_DETECTED",
        )
