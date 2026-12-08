from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any, Iterable

from .contracts import (
    DEFAULT_PHYSICAL_BOUNDS,
    TIER_CORRIDOR_BASELINE,
    TIER_LIVE_STATION,
    TIER_NEIGHBOR_STAKE,
    CorridorBaselineProfile,
    OodCheckOutcome,
    ResolvedWeatherReading,
    StationSnapshot,
    WeatherResolveBatchResult,
    WeatherSegmentQuery,
)


def _to_utc_epoch(value: str | float | int) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        raise ValueError("Empty weather timestamp")
    normalized = text.replace("Z", "+00:00") if text.endswith("Z") else text
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


def temperature_scaled_sigmoid(logit: float, temperature: float = 1.35) -> float:
    temp = max(float(temperature), 1e-4)
    scaled = max(-60.0, min(60.0, float(logit) / temp))
    if scaled >= 0.0:
        exp_neg = math.exp(-scaled)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(scaled)
    return exp_pos / (1.0 + exp_pos)


def compute_ece_bins(
    probabilities: Iterable[float],
    labels: Iterable[int],
    num_bins: int = 5,
) -> float:
    probs = [min(1.0, max(0.0, float(p))) for p in probabilities]
    ys = [int(y) for y in labels]
    if not probs or len(probs) != len(ys):
        return 0.0
    total = float(len(probs))
    ece = 0.0
    for b in range(num_bins):
        low = b / float(num_bins)
        high = (b + 1) / float(num_bins)
        idxs = [
            i
            for i, p in enumerate(probs)
            if (low <= p < high) or (b == num_bins - 1 and p == 1.0)
        ]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / float(len(idxs))
        avg_acc = sum(ys[i] for i in idxs) / float(len(idxs))
        ece += (len(idxs) / total) * abs(avg_acc - avg_conf)
    return ece


class WxOutageFallbackService:
    def __init__(
        self,
        baselines: dict[str, dict[str, dict[str, float]]] | None = None,
        max_staleness_sec: float = 900.0,
        max_neighbor_km: float = 18.0,
        ood_energy_threshold: float = 6.5,
        temperature_scale: float = 1.35,
        physical_bounds: dict[str, tuple[float, float]] | None = None,
        contract_hash: str = "",
    ) -> None:
        self._baselines = self._build_baseline_map(baselines or {})
        self._max_staleness_sec = float(max_staleness_sec)
        self._max_neighbor_km = float(max_neighbor_km)
        self._ood_energy_threshold = float(ood_energy_threshold)
        self._temperature_scale = float(temperature_scale)
        self._physical_bounds = dict(physical_bounds or DEFAULT_PHYSICAL_BOUNDS)
        self._contract_hash = contract_hash or self._default_hash()
        self._station_cache: dict[tuple[str, str, float], ResolvedWeatherReading] = {}
        self.invalidation_count: int = 0

    @staticmethod
    def _build_baseline_map(
        raw_corridors: dict[str, dict[str, Any]],
    ) -> dict[tuple[str, str], CorridorBaselineProfile]:
        result: dict[tuple[str, str], CorridorBaselineProfile] = {}
        for corridor_id, cdata in raw_corridors.items():
            seasons = cdata.get("seasons", cdata)
            for season_band, sdata in seasons.items():
                if not isinstance(sdata, dict) or "air_temp_c" not in sdata:
                    continue
                result[(corridor_id, season_band)] = CorridorBaselineProfile(
                    corridor_id=corridor_id,
                    season_band=season_band,
                    air_temp_c=float(sdata["air_temp_c"]),
                    air_temp_std=max(0.5, float(sdata.get("air_temp_std", 5.0))),
                    road_temp_c=float(sdata["road_temp_c"]),
                    road_temp_std=max(0.5, float(sdata.get("road_temp_std", 5.0))),
                    humidity_pct=float(sdata["humidity_pct"]),
                    humidity_std=max(1.0, float(sdata.get("humidity_std", 12.0))),
                    wind_mps=float(sdata["wind_mps"]),
                    wind_std=max(0.5, float(sdata.get("wind_std", 4.0))),
                    precip_mm_h=float(sdata["precip_mm_h"]),
                    precip_std=max(0.5, float(sdata.get("precip_std", 2.0))),
                )
        return result

    def _default_hash(self) -> str:
        payload = json.dumps(
            {
                "max_staleness_sec": self._max_staleness_sec,
                "max_neighbor_km": self._max_neighbor_km,
                "ood_energy_threshold": self._ood_energy_threshold,
                "temperature_scale": self._temperature_scale,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @property
    def contract_hash(self) -> str:
        return self._contract_hash

    @property
    def cache_size(self) -> int:
        return len(self._station_cache)

    def invalidate_cache(
        self,
        new_contract_hash: str,
        ood_energy_threshold: float | None = None,
        temperature_scale: float | None = None,
    ) -> None:
        self._station_cache.clear()
        self._contract_hash = new_contract_hash
        if ood_energy_threshold is not None:
            self._ood_energy_threshold = float(ood_energy_threshold)
        if temperature_scale is not None:
            self._temperature_scale = float(temperature_scale)
        self.invalidation_count += 1

    def get_baseline(self, corridor_id: str, season_band: str) -> CorridorBaselineProfile:
        exact = self._baselines.get((corridor_id, season_band))
        if exact is not None:
            return exact
        for (cid, _), profile in self._baselines.items():
            if cid == corridor_id:
                return profile
        return CorridorBaselineProfile(
            corridor_id=corridor_id,
            season_band=season_band,
            air_temp_c=-10.0,
            air_temp_std=5.0,
            road_temp_c=-12.0,
            road_temp_std=5.0,
            humidity_pct=65.0,
            humidity_std=15.0,
            wind_mps=8.0,
            wind_std=4.0,
            precip_mm_h=2.0,
            precip_std=2.0,
        )

    def assess_station_ood(
        self,
        station: StationSnapshot,
        baseline: CorridorBaselineProfile,
    ) -> OodCheckOutcome:
        channels = (
            ("air_temp_c", station.air_temp_c, baseline.air_temp_c, baseline.air_temp_std),
            ("road_temp_c", station.road_temp_c, baseline.road_temp_c, baseline.road_temp_std),
            ("humidity_pct", station.humidity_pct, baseline.humidity_pct, baseline.humidity_std),
            ("wind_mps", station.wind_mps, baseline.wind_mps, baseline.wind_std),
            ("precip_mm_h", station.precip_mm_h, baseline.precip_mm_h, baseline.precip_std),
        )
        violated: list[str] = []
        sq_sum = 0.0
        for name, val, mu, sigma in channels:
            if val is None or not math.isfinite(val):
                violated.append(f"{name}:MISSING")
                continue
            low, high = self._physical_bounds[name]
            if val < low or val > high:
                violated.append(f"{name}:OUT_OF_BOUNDS")
            z = (val - mu) / max(sigma, 1e-4)
            sq_sum += z * z
        rms_energy = math.sqrt(sq_sum / 5.0)
        is_ood = bool(violated) or (rms_energy > self._ood_energy_threshold)
        logit = (self._ood_energy_threshold - rms_energy) * 1.6 - len(violated) * 4.0
        confidence = temperature_scaled_sigmoid(logit, self._temperature_scale)
        reason = "OOD_WX_READING_REJECTED" if is_ood else "WX_IN_DISTRIBUTION"
        return OodCheckOutcome(
            is_ood=is_ood,
            energy_score=rms_energy,
            calibrated_confidence=confidence,
            violated_bounds=tuple(violated),
            reason_code=reason,
        )

    def _is_station_fresh_and_online(
        self,
        station: StationSnapshot,
        infer_epoch: float,
    ) -> tuple[bool, str]:
        if station.status != "ONLINE":
            return False, f"STATION_{station.status}"
        try:
            obs_epoch = _to_utc_epoch(station.obs_ts)
        except ValueError:
            return False, "STATION_INVALID_TS"
        if obs_epoch > infer_epoch:
            return False, "STATION_FUTURE_TS"
        if (infer_epoch - obs_epoch) > self._max_staleness_sec:
            return False, "STATION_STALE"
        return True, "OK"

    def resolve_segment(
        self,
        query: WeatherSegmentQuery,
        stations: Iterable[StationSnapshot],
        infer_ts: str | float | int,
    ) -> ResolvedWeatherReading:
        infer_epoch = _to_utc_epoch(infer_ts)
        cache_key = (self._contract_hash, query.segment_id, infer_epoch)
        cached = self._station_cache.get(cache_key)
        if cached is not None:
            return cached

        baseline = self.get_baseline(query.corridor_id, query.season_band)
        station_list = list(stations)
        ood_rejected: list[str] = []
        reason_codes: list[str] = []

        primary = next((s for s in station_list if s.station_id == query.primary_station_id), None)
        if primary is not None:
            fresh_ok, status_code = self._is_station_fresh_and_online(primary, infer_epoch)
            if fresh_ok:
                ood = self.assess_station_ood(primary, baseline)
                if not ood.is_ood:
                    reading = ResolvedWeatherReading(
                        segment_id=query.segment_id,
                        corridor_id=query.corridor_id,
                        source_tier=TIER_LIVE_STATION,
                        source_station_id=primary.station_id,
                        air_temp_c=float(primary.air_temp_c),
                        road_temp_c=float(primary.road_temp_c),
                        humidity_pct=float(primary.humidity_pct),
                        wind_mps=float(primary.wind_mps),
                        precip_mm_h=float(primary.precip_mm_h),
                        energy_score=ood.energy_score,
                        calibrated_confidence=ood.calibrated_confidence,
                        ood_rejected_stations=(),
                        baseline_stale_flag=False,
                        reason_codes=("WX_TIER1_LIVE_OK",),
                        contract_hash=self._contract_hash,
                    )
                    self._station_cache[cache_key] = reading
                    return reading
                ood_rejected.append(primary.station_id)
                reason_codes.append("OOD_WX_READING_REJECTED")
            else:
                reason_codes.append(status_code)
        else:
            reason_codes.append("PRIMARY_STATION_ABSENT")

        candidates: list[tuple[float, StationSnapshot, OodCheckOutcome]] = []
        for st in station_list:
            if st.corridor_id != query.corridor_id or st.station_id == query.primary_station_id:
                continue
            dist_km = abs(st.stake_km - query.stake_km)
            if dist_km > self._max_neighbor_km:
                continue
            fresh_ok, _ = self._is_station_fresh_and_online(st, infer_epoch)
            if not fresh_ok:
                continue
            ood = self.assess_station_ood(st, baseline)
            if ood.is_ood:
                ood_rejected.append(st.station_id)
                if "OOD_WX_READING_REJECTED" not in reason_codes:
                    reason_codes.append("OOD_WX_READING_REJECTED")
                continue
            candidates.append((dist_km, st, ood))

        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1].station_id))
            dist_km, neighbor, ood = candidates[0]
            elev_delta = query.elevation_m - neighbor.elevation_m
            lapse_adj = -0.0065 * elev_delta
            reason_codes.append("WX_TIER2_NEIGHBOR_FALLBACK")
            dist_decay = max(0.55, 1.0 - (dist_km / max(self._max_neighbor_km, 1.0)) * 0.35)
            reading = ResolvedWeatherReading(
                segment_id=query.segment_id,
                corridor_id=query.corridor_id,
                source_tier=TIER_NEIGHBOR_STAKE,
                source_station_id=neighbor.station_id,
                air_temp_c=float(neighbor.air_temp_c) + lapse_adj,
                road_temp_c=float(neighbor.road_temp_c) + lapse_adj * 0.85,
                humidity_pct=float(neighbor.humidity_pct),
                wind_mps=float(neighbor.wind_mps),
                precip_mm_h=float(neighbor.precip_mm_h),
                energy_score=ood.energy_score,
                calibrated_confidence=ood.calibrated_confidence * dist_decay,
                ood_rejected_stations=tuple(ood_rejected),
                baseline_stale_flag=False,
                reason_codes=tuple(reason_codes),
                contract_hash=self._contract_hash,
            )
            self._station_cache[cache_key] = reading
            return reading

        reason_codes.append("WX_TIER3_BASELINE_FALLBACK")
        baseline_conf = temperature_scaled_sigmoid(-0.2, self._temperature_scale)
        reading = ResolvedWeatherReading(
            segment_id=query.segment_id,
            corridor_id=query.corridor_id,
            source_tier=TIER_CORRIDOR_BASELINE,
            source_station_id=f"BASELINE:{query.corridor_id}:{baseline.season_band}",
            air_temp_c=baseline.air_temp_c,
            road_temp_c=baseline.road_temp_c,
            humidity_pct=baseline.humidity_pct,
            wind_mps=baseline.wind_mps,
            precip_mm_h=baseline.precip_mm_h,
            energy_score=0.0,
            calibrated_confidence=baseline_conf,
            ood_rejected_stations=tuple(ood_rejected),
            baseline_stale_flag=True,
            reason_codes=tuple(reason_codes),
            contract_hash=self._contract_hash,
        )
        self._station_cache[cache_key] = reading
        return reading

    def resolve_batch(
        self,
        queries: Iterable[WeatherSegmentQuery | dict[str, Any]],
        stations: Iterable[StationSnapshot | dict[str, Any]],
        infer_ts: str | float | int,
    ) -> WeatherResolveBatchResult:
        station_objs = [
            s if isinstance(s, StationSnapshot) else StationSnapshot.from_mapping(s)
            for s in stations
        ]
        readings: list[ResolvedWeatherReading] = []
        tier_counts = {
            TIER_LIVE_STATION: 0,
            TIER_NEIGHBOR_STAKE: 0,
            TIER_CORRIDOR_BASELINE: 0,
        }
        ood_count = 0
        for raw_q in queries:
            q = raw_q if isinstance(raw_q, WeatherSegmentQuery) else WeatherSegmentQuery(
                segment_id=str(raw_q["segment_id"]),
                corridor_id=str(raw_q["corridor_id"]),
                stake_km=float(raw_q["stake_km"]),
                elevation_m=float(raw_q.get("elevation_m", 1000.0)),
                season_band=str(raw_q.get("season_band", "deep_winter")),
                primary_station_id=str(raw_q.get("primary_station_id", "")),
            )
            res = self.resolve_segment(q, station_objs, infer_ts)
            readings.append(res)
            tier_counts[res.source_tier] = tier_counts.get(res.source_tier, 0) + 1
            ood_count += len(res.ood_rejected_stations)

        return WeatherResolveBatchResult(
            contract_hash=self._contract_hash,
            readings=tuple(readings),
            tier_counts=tier_counts,
            ood_rejection_count=ood_count,
        )
