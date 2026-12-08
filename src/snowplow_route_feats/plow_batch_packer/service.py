from __future__ import annotations

import math
from typing import Any, Iterable

from .contracts import (
    FEATURE_VECTOR_DIMS,
    PackedBatchOutput,
    PackedRouteResult,
    RoutePackInput,
)


def masked_shifted_softmax(
    logits: tuple[float, ...] | list[float],
    mask: tuple[int, ...] | list[int],
    temperature: float = 1.0,
) -> tuple[float, ...]:
    if len(logits) != len(mask):
        raise ValueError("logits and mask length mismatch")
    active_indices = [idx for idx, m in enumerate(mask) if m == 1 and math.isfinite(logits[idx])]
    if not active_indices:
        return tuple(0.0 for _ in logits)
    temp = max(float(temperature), 1e-6)
    max_val = max(logits[idx] / temp for idx in active_indices)
    exps = {idx: math.exp((logits[idx] / temp) - max_val) for idx in active_indices}
    denom = sum(exps.values())
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(active_indices))
        return tuple(uniform if idx in exps else 0.0 for idx in range(len(logits)))
    return tuple((exps[idx] / denom) if idx in exps else 0.0 for idx in range(len(logits)))


class PlowBatchPackerService:
    def __init__(self, feature_dim: int = FEATURE_VECTOR_DIMS, pad_value: float = 0.0) -> None:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self._feature_dim = int(feature_dim)
        self._pad_value = float(pad_value)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def _normalize_row_vector(self, vec: tuple[float, ...]) -> tuple[float, ...]:
        padded = list(vec[: self._feature_dim])
        while len(padded) < self._feature_dim:
            padded.append(0.0)
        return tuple(float(x) for x in padded)

    def pack_and_reduce(
        self,
        routes: Iterable[RoutePackInput | dict[str, Any]],
        pad_value: float | None = None,
        temperature: float = 1.0,
    ) -> PackedBatchOutput:
        route_list = [
            r if isinstance(r, RoutePackInput) else RoutePackInput.from_mapping(r)
            for r in routes
        ]
        if not route_list:
            return PackedBatchOutput(
                batch_size=0,
                max_seq_len=0,
                feature_dim=self._feature_dim,
                padded_tensor=(),
                mask_matrix=(),
                route_results=(),
            )

        effective_pad = self._pad_value if pad_value is None else float(pad_value)
        max_len = max((len(r.segment_vectors) for r in route_list), default=0)
        pad_vec = tuple(effective_pad for _ in range(self._feature_dim))

        padded_tensor: list[tuple[tuple[float, ...], ...]] = []
        mask_matrix: list[tuple[int, ...]] = []
        padded_logits_list: list[list[float]] = []

        for route in route_list:
            seq_vecs: list[tuple[float, ...]] = []
            seq_mask: list[int] = []
            seq_logits: list[float] = []
            raw_masks = route.segment_masks
            for idx, vec in enumerate(route.segment_vectors):
                norm_vec = self._normalize_row_vector(vec)
                m = 1 if (raw_masks is None or idx >= len(raw_masks) or raw_masks[idx] == 1) else 0
                if m == 1 and any(not math.isfinite(v) for v in norm_vec):
                    m = 0
                seq_vecs.append(norm_vec if m == 1 else pad_vec)
                seq_mask.append(m)
                prio = route.segment_priorities[idx] if idx < len(route.segment_priorities) else 0.0
                seq_logits.append(float(prio) if (m == 1 and math.isfinite(prio)) else effective_pad)
            while len(seq_vecs) < max_len:
                seq_vecs.append(pad_vec)
                seq_mask.append(0)
                seq_logits.append(effective_pad)
            padded_tensor.append(tuple(seq_vecs))
            mask_matrix.append(tuple(seq_mask))
            padded_logits_list.append(seq_logits)

        route_results: list[PackedRouteResult] = []
        for b_idx, route in enumerate(route_list):
            row_vecs = padded_tensor[b_idx]
            row_mask = mask_matrix[b_idx]
            row_logits = padded_logits_list[b_idx]
            valid_count = sum(row_mask)
            if valid_count == 0:
                zero_vec = tuple(0.0 for _ in range(self._feature_dim))
                route_results.append(
                    PackedRouteResult(
                        dispatch_id=route.dispatch_id,
                        valid_segments=0,
                        padded_length=max_len,
                        pooled_vector=zero_vec,
                        l2_norm=0.0,
                        attention_weights=tuple(0.0 for _ in range(max_len)),
                        all_masked=True,
                        reason_codes=("ALL_MASKED_ROUTE",),
                    )
                )
                continue

            weights = masked_shifted_softmax(row_logits, row_mask, temperature=temperature)
            pooled = [0.0 for _ in range(self._feature_dim)]
            for t_idx in range(max_len):
                if row_mask[t_idx] == 0:
                    continue
                w = weights[t_idx]
                vec = row_vecs[t_idx]
                for d_idx in range(self._feature_dim):
                    pooled[d_idx] += w * vec[d_idx]

            l2_norm = math.sqrt(sum(v * v for v in pooled))
            route_results.append(
                PackedRouteResult(
                    dispatch_id=route.dispatch_id,
                    valid_segments=valid_count,
                    padded_length=max_len,
                    pooled_vector=tuple(pooled),
                    l2_norm=l2_norm,
                    attention_weights=weights,
                    all_masked=False,
                    reason_codes=(),
                )
            )

        return PackedBatchOutput(
            batch_size=len(route_list),
            max_seq_len=max_len,
            feature_dim=self._feature_dim,
            padded_tensor=tuple(padded_tensor),
            mask_matrix=tuple(mask_matrix),
            route_results=tuple(route_results),
        )

    def max_batch_invariance_delta(
        self,
        routes: list[RoutePackInput],
        pad_value: float = 1e9,
        temperature: float = 1.0,
    ) -> float:
        if not routes:
            return 0.0
        batched = self.pack_and_reduce(routes, pad_value=pad_value, temperature=temperature)
        max_delta = 0.0
        for idx, route in enumerate(routes):
            single = self.pack_and_reduce([route], pad_value=pad_value, temperature=temperature)
            s_vec = single.route_results[0].pooled_vector
            b_vec = batched.route_results[idx].pooled_vector
            for x, y in zip(s_vec, b_vec):
                max_delta = max(max_delta, abs(x - y))
            max_delta = max(max_delta, abs(single.route_results[0].l2_norm - batched.route_results[idx].l2_norm))
        return max_delta
