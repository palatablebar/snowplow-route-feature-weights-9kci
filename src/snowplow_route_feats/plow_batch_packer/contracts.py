from __future__ import annotations

from dataclasses import dataclass
from typing import Any


FEATURE_VECTOR_DIMS = 6


@dataclass(frozen=True)
class RoutePackInput:
    dispatch_id: str
    segment_vectors: tuple[tuple[float, ...], ...]
    segment_priorities: tuple[float, ...]
    segment_masks: tuple[int, ...] | None = None

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> RoutePackInput:
        vectors = tuple(tuple(float(x) for x in vec) for vec in raw.get("segment_vectors", ()))
        priorities = tuple(float(p) for p in raw.get("segment_priorities", (0.0,) * len(vectors)))
        raw_masks = raw.get("segment_masks")
        masks = None if raw_masks is None else tuple(1 if int(m) != 0 else 0 for m in raw_masks)
        return cls(
            dispatch_id=str(raw.get("dispatch_id", "")).strip(),
            segment_vectors=vectors,
            segment_priorities=priorities,
            segment_masks=masks,
        )


@dataclass(frozen=True)
class PackedRouteResult:
    dispatch_id: str
    valid_segments: int
    padded_length: int
    pooled_vector: tuple[float, ...]
    l2_norm: float
    attention_weights: tuple[float, ...]
    all_masked: bool
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dispatch_id": self.dispatch_id,
            "valid_segments": self.valid_segments,
            "padded_length": self.padded_length,
            "pooled_vector": [round(v, 8) for v in self.pooled_vector],
            "l2_norm": round(self.l2_norm, 8),
            "attention_weights": [round(w, 8) for w in self.attention_weights],
            "all_masked": self.all_masked,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class PackedBatchOutput:
    batch_size: int
    max_seq_len: int
    feature_dim: int
    padded_tensor: tuple[tuple[tuple[float, ...], ...], ...]
    mask_matrix: tuple[tuple[int, ...], ...]
    route_results: tuple[PackedRouteResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "max_seq_len": self.max_seq_len,
            "feature_dim": self.feature_dim,
            "mask_matrix": [list(row) for row in self.mask_matrix],
            "route_results": [r.to_dict() for r in self.route_results],
        }
