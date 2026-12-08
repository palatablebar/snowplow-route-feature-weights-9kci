from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable

from .contracts import (
    DEFAULT_BIN_EDGES,
    SUPPORTED_GENERATIONS,
    BridgedSaltFeature,
    SchemaBridgeInput,
    SchemaBridgeResult,
)


def _normalize_salt_to_gm2(value: float, unit: str, lane_width_m: float) -> float:
    clean_unit = unit.strip().lower().replace(" ", "")
    width = max(lane_width_m, 2.5)
    if clean_unit in {"g/m2", "gm2", "g_m2"}:
        return max(0.0, value)
    if clean_unit in {"kg/km", "kg_km"}:
        return max(0.0, value / width)
    if clean_unit in {"kg/m2", "kg_m2"}:
        return max(0.0, value * 1000.0)
    if clean_unit in {"lb/mile", "lb/lane-mile"}:
        grams = value * 453.59237
        meters = 1609.344 * width
        return max(0.0, grams / meters)
    raise ValueError(f"Unsupported salt unit: {unit}")


def _normalize_ice_to_mm(value: float, unit: str) -> float:
    clean_unit = unit.strip().lower()
    if clean_unit in {"mm", "millimeter"}:
        return max(0.0, value)
    if clean_unit in {"cm", "centimeter"}:
        return max(0.0, value * 10.0)
    if clean_unit in {"m", "meter"}:
        return max(0.0, value * 1000.0)
    if clean_unit in {"in", "inch"}:
        return max(0.0, value * 25.4)
    raise ValueError(f"Unsupported ice thickness unit: {unit}")


def _equi_freq_bin(value: float, edges: tuple[float, ...]) -> tuple[int, float]:
    if len(edges) < 2:
        return 0, 0.0
    num_bins = len(edges) - 1
    if value <= edges[0]:
        return 0, 0.0
    if value >= edges[-1]:
        return num_bins - 1, 1.0
    for idx in range(num_bins):
        low = edges[idx]
        high = edges[idx + 1]
        if low <= value < high or (idx == num_bins - 1 and value <= high):
            span = max(high - low, 1e-9)
            frac = (value - low) / span
            pos = (idx + frac) / float(num_bins)
            return idx, min(1.0, max(0.0, pos))
    return num_bins - 1, 1.0


def _project_bin_across_generations(quantile_pos: float, target_edges: tuple[float, ...]) -> int:
    if len(target_edges) < 2:
        return 0
    num_bins = len(target_edges) - 1
    scaled = min(max(quantile_pos, 0.0), 0.999999) * num_bins
    return min(num_bins - 1, max(0, int(math.floor(scaled))))


class SaltSchemaBridgeService:
    def __init__(
        self,
        target_generation: str = "v2",
        bin_edges: dict[str, dict[str, tuple[float, ...] | list[float]]] | None = None,
        contract_hash: str = "",
    ) -> None:
        self._target_generation = self._validate_generation(target_generation)
        self._bin_edges = self._normalize_bin_edges(bin_edges or DEFAULT_BIN_EDGES)
        self._contract_hash = contract_hash or self._compute_default_hash()
        self._cache: dict[tuple[str, ...], BridgedSaltFeature] = {}
        self.invalidation_count: int = 0

    @staticmethod
    def _validate_generation(gen: str) -> str:
        clean = gen.strip().lower()
        if clean not in SUPPORTED_GENERATIONS:
            raise ValueError(f"Unsupported schema generation: {gen}")
        return clean

    @staticmethod
    def _normalize_bin_edges(
        raw_edges: dict[str, dict[str, tuple[float, ...] | list[float]]],
    ) -> dict[str, dict[str, tuple[float, ...]]]:
        normalized: dict[str, dict[str, tuple[float, ...]]] = {}
        for gen in SUPPORTED_GENERATIONS:
            src = raw_edges.get(gen) or DEFAULT_BIN_EDGES[gen]
            normalized[gen] = {
                "salt_rate_gm2": tuple(float(v) for v in src["salt_rate_gm2"]),
                "ice_film_mm": tuple(float(v) for v in src["ice_film_mm"]),
            }
        return normalized

    def _compute_default_hash(self) -> str:
        payload = json.dumps(
            {
                "target_generation": self._target_generation,
                "bin_edges": self._bin_edges,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @property
    def target_generation(self) -> str:
        return self._target_generation

    @property
    def contract_hash(self) -> str:
        return self._contract_hash

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def invalidate_cache(
        self,
        new_contract_hash: str,
        target_generation: str | None = None,
        bin_edges: dict[str, dict[str, tuple[float, ...] | list[float]]] | None = None,
    ) -> None:
        self._cache.clear()
        self._contract_hash = new_contract_hash
        if target_generation is not None:
            self._target_generation = self._validate_generation(target_generation)
        if bin_edges is not None:
            self._bin_edges = self._normalize_bin_edges(bin_edges)
        self.invalidation_count += 1

    def bridge_batch(
        self,
        items: Iterable[SchemaBridgeInput | dict[str, Any]],
    ) -> SchemaBridgeResult:
        bridged: list[BridgedSaltFeature] = []
        cache_hits = 0
        cache_misses = 0
        target_edges = self._bin_edges[self._target_generation]

        for raw in items:
            item = (
                raw
                if isinstance(raw, SchemaBridgeInput)
                else SchemaBridgeInput.from_mapping(raw, default_gen=self._target_generation)
            )
            src_gen = self._validate_generation(item.source_generation)
            cache_key = (
                self._contract_hash,
                self._target_generation,
                item.segment_id,
                src_gen,
                str(item.salt_spread_val),
                item.salt_unit,
                str(item.lane_width_m),
                str(item.ice_thickness_val),
                item.ice_unit,
                str(item.brine_prewet_pct),
                f"{item.road_temp_c:.4f}",
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                cache_hits += 1
                bridged.append(
                    BridgedSaltFeature(
                        segment_id=cached.segment_id,
                        source_generation=cached.source_generation,
                        target_generation=cached.target_generation,
                        salt_rate_gm2=cached.salt_rate_gm2,
                        ice_film_mm=cached.ice_film_mm,
                        brine_prewet_pct=cached.brine_prewet_pct,
                        salt_bin=cached.salt_bin,
                        ice_bin=cached.ice_bin,
                        quantile_position_salt=cached.quantile_position_salt,
                        quantile_position_ice=cached.quantile_position_ice,
                        thermal_salt_demand=cached.thermal_salt_demand,
                        salt_missing=cached.salt_missing,
                        ice_missing=cached.ice_missing,
                        schema_bridged=cached.schema_bridged,
                        contract_hash=cached.contract_hash,
                        cache_hit=True,
                        notes=cached.notes,
                        source_quantile_position_salt=cached.source_quantile_position_salt,
                        source_quantile_position_ice=cached.source_quantile_position_ice,
                    )
                )
                continue

            cache_misses += 1
            notes: list[str] = []
            salt_missing = item.salt_spread_val is None
            ice_missing = item.ice_thickness_val is None
            if salt_missing:
                salt_gm2 = 18.0 if self._target_generation != "v1" else 20.0
                notes.append("SALT_FALLBACK_NOMINAL")
            else:
                salt_gm2 = _normalize_salt_to_gm2(float(item.salt_spread_val), item.salt_unit, item.lane_width_m)

            if ice_missing:
                ice_mm = 2.5
                notes.append("ICE_FALLBACK_NOMINAL")
            else:
                ice_mm = _normalize_ice_to_mm(float(item.ice_thickness_val), item.ice_unit)

            if item.brine_prewet_pct is None:
                if src_gen == "v1":
                    brine_pct = 0.0
                    notes.append("V1_DRY_SALT_BRIDGED")
                else:
                    brine_pct = 18.0 if self._target_generation == "v3" else 12.0
                    notes.append("BRINE_RATIO_FILLED")
            else:
                brine_pct = min(40.0, max(0.0, float(item.brine_prewet_pct)))

            src_edges = self._bin_edges[src_gen]
            _, q_salt_src = _equi_freq_bin(salt_gm2, src_edges["salt_rate_gm2"])
            _, q_ice_src = _equi_freq_bin(ice_mm, src_edges["ice_film_mm"])

            # Recommendation-facing bins are canonical: the physical value has
            # already been converted to common units (g/m2, mm), so bin it with
            # the active target-contract edges directly.  Routing the bin through
            # the reporting vehicle generation's source edges (quantile
            # projection) would make the same converted value land in different
            # recommendation bins depending on whether the segment was collected
            # by an old v1 truck or a new v3 truck.  The source-edge quantiles
            # are retained only as bridge diagnostics.
            salt_bin, q_salt = _equi_freq_bin(salt_gm2, target_edges["salt_rate_gm2"])
            ice_bin, q_ice = _equi_freq_bin(ice_mm, target_edges["ice_film_mm"])
            if src_gen != self._target_generation:
                notes.append(f"CROSS_GEN_BRIDGED_{src_gen}_TO_{self._target_generation}")

            thermal_demand = ice_mm * (1.0 + max(0.0, -item.road_temp_c) * 0.12) * (1.0 - brine_pct * 0.004)
            feature = BridgedSaltFeature(
                segment_id=item.segment_id,
                source_generation=src_gen,
                target_generation=self._target_generation,
                salt_rate_gm2=salt_gm2,
                ice_film_mm=ice_mm,
                brine_prewet_pct=brine_pct,
                salt_bin=salt_bin,
                ice_bin=ice_bin,
                quantile_position_salt=q_salt,
                quantile_position_ice=q_ice,
                thermal_salt_demand=max(0.0, thermal_demand),
                salt_missing=salt_missing,
                ice_missing=ice_missing,
                schema_bridged=(src_gen != self._target_generation or item.salt_unit.lower() != "g/m2" or item.ice_unit.lower() != "mm"),
                contract_hash=self._contract_hash,
                cache_hit=False,
                notes=tuple(notes),
                source_quantile_position_salt=q_salt_src,
                source_quantile_position_ice=q_ice_src,
            )
            self._cache[cache_key] = feature
            bridged.append(feature)

        return SchemaBridgeResult(
            target_generation=self._target_generation,
            contract_hash=self._contract_hash,
            items=tuple(bridged),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        )
