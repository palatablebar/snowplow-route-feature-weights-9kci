from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from .feat_pipeline import PipelineSettings, SnowplowFeaturePipeline
from .plow_contract_vault import (
    ContractCycleError,
    ContractPublishRequest,
    StaleContractVersionError,
)


ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service and SQLite WAL liveness probe"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP JSON endpoints"},
    {"method": "POST", "path": "/api/stream/guard", "description": "Filter telemetry by obs_ts <= infer_ts and isolate missing sentinels"},
    {"method": "POST", "path": "/api/schema/bridge", "description": "Normalize and bin multi-generation salt/ice features"},
    {"method": "POST", "path": "/api/corridor/welford", "description": "Compute single-pass Welford corridor statistics"},
    {"method": "POST", "path": "/api/weather/resolve", "description": "Resolve 3-tier weather fallback and OOD rejection"},
    {"method": "POST", "path": "/api/batch/pack", "description": "Pack variable-length route segments with batch invariance"},
    {"method": "GET", "path": "/api/contracts/active", "description": "Inspect active feature contract version"},
    {"method": "POST", "path": "/api/contracts/publish", "description": "Publish new contract version with DAG cycle check and WAL lock"},
    {"method": "POST", "path": "/api/contracts/rollback", "description": "Rollback active contract version and broadcast cache invalidation"},
    {"method": "GET", "path": "/api/audit/entries", "description": "Inspect hash-chained feature audit entries"},
    {"method": "POST", "path": "/api/audit/export", "description": "Atomically export audit ledger JSON via os.replace"},
    {"method": "POST", "path": "/api/probe/evaluate", "description": "Evaluate temporal leak counterfactuals, PSI drift, and outage coverage"},
    {"method": "POST", "path": "/api/features/frame", "description": "Build end-to-end point-in-time snowplow dispatch feature frames"},
    {"method": "POST", "path": "/api/features/frame/recompute", "description": "Record a separate probe-recovery recompute frame with idempotent ledger key"},
)


def make_request_handler(pipeline: SnowplowFeaturePipeline) -> type[BaseHTTPRequestHandler]:
    class SnowplowApiHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = max(0, int(length_hdr))
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if not raw.strip():
                return {}
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/healthz":
                active = pipeline.get_active_contract()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "snowplow_route_feats",
                        "active_contract_version": active.version,
                        "config_hash": active.config_hash,
                    },
                )
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
                return
            if path == "/api/contracts/active":
                active = pipeline.get_active_contract()
                self._send_json(HTTPStatus.OK, {"contract": active.to_dict()})
                return
            if path == "/api/audit/entries":
                entries = pipeline.feat_audit.list_entries(limit=100)
                chain = pipeline.feat_audit.verify_chain()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "chain_verification": chain.to_dict(),
                        "entries": [e.to_dict() for e in entries],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET route: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            try:
                if path == "/api/stream/guard":
                    res = pipeline.stream_guard.guard_stream(
                        body.get("records", []),
                        body.get("infer_ts", ""),
                    )
                    self._send_json(HTTPStatus.OK, res.to_dict())
                    return
                if path == "/api/schema/bridge":
                    res = pipeline.salt_bridge.bridge_batch(body.get("items", []))
                    self._send_json(HTTPStatus.OK, res.to_dict())
                    return
                if path == "/api/corridor/welford":
                    res = pipeline.welford_stat.compute_corridor_stats(
                        corridor_id=str(body.get("corridor_id", "G6-JINGZANG")),
                        observations=body.get("observations", []),
                    )
                    self._send_json(HTTPStatus.OK, res.to_dict())
                    return
                if path == "/api/weather/resolve":
                    res = pipeline.wx_fallback.resolve_batch(
                        queries=body.get("queries", []),
                        stations=body.get("stations", []),
                        infer_ts=body.get("infer_ts", ""),
                    )
                    self._send_json(HTTPStatus.OK, res.to_dict())
                    return
                if path == "/api/batch/pack":
                    res = pipeline.batch_packer.pack_and_reduce(
                        routes=body.get("routes", []),
                        pad_value=body.get("pad_value"),
                        temperature=float(body.get("temperature", 1.0)),
                    )
                    self._send_json(HTTPStatus.OK, res.to_dict())
                    return
                if path == "/api/contracts/publish":
                    active = pipeline.get_active_contract()
                    req = ContractPublishRequest(
                        expected_version=int(body.get("expected_version", active.version)),
                        schema_generation=str(body.get("schema_generation", active.schema_generation)),
                        ood_energy_threshold=float(body.get("ood_energy_threshold", active.ood_energy_threshold)),
                        temperature_scale=float(body.get("temperature_scale", active.temperature_scale)),
                        bin_edges=body.get("bin_edges") or {
                            g: {k: list(v) for k, v in f.items()} for g, f in active.bin_edges.items()
                        },
                        operator_dag=body.get("operator_dag") or {
                            k: list(v) for k, v in active.operator_dag.items()
                        },
                        author=str(body.get("author", "api_client")),
                        note=str(body.get("note", "")),
                    )
                    receipt = pipeline.publish_contract(req)
                    self._send_json(HTTPStatus.OK, receipt.to_dict())
                    return
                if path == "/api/contracts/rollback":
                    active = pipeline.get_active_contract()
                    receipt = pipeline.rollback_contract(
                        target_version=int(body["target_version"]),
                        expected_version=int(body.get("expected_version", active.version)),
                        author=str(body.get("author", "api_client")),
                        note=str(body.get("note", "")),
                    )
                    self._send_json(HTTPStatus.OK, receipt.to_dict())
                    return
                if path == "/api/audit/export":
                    output_path = body.get("output_path") or str(pipeline.settings.audit_export_path)
                    receipt = pipeline.feat_audit.export_snapshot(output_path)
                    self._send_json(HTTPStatus.OK, receipt.to_dict())
                    return
                if path == "/api/probe/evaluate":
                    report = pipeline.leak_probe.evaluate_slices(body.get("slices", []))
                    self._send_json(HTTPStatus.OK, report.to_dict())
                    return
                if path == "/api/features/frame":
                    recompute_reason = body.get("recompute_reason")
                    if body.get("recompute") is True and not recompute_reason:
                        recompute_reason = "ICE_PROBE_RECOVERY"
                    res = pipeline.build_feature_frames(
                        route_batches=body.get("route_batches", []),
                        stations=body.get("stations", []),
                        infer_ts=body.get("infer_ts", ""),
                        pad_value=float(body.get("pad_value", 0.0)),
                        recompute_reason=str(recompute_reason) if recompute_reason else None,
                        probe_recovered_segments=body.get("probe_recovered_segments")
                        or body.get("recovered_segments"),
                        audit_event_type=body.get("audit_event_type"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/features/frame/recompute":
                    res = pipeline.recompute_feature_frame_after_probe_recovery(
                        route_batches=body.get("route_batches", []),
                        stations=body.get("stations", []),
                        infer_ts=body.get("infer_ts", ""),
                        recovered_segments=body.get("probe_recovered_segments")
                        or body.get("recovered_segments"),
                        reason=str(body.get("recompute_reason", "ICE_PROBE_RECOVERY")),
                        pad_value=float(body.get("pad_value", 0.0)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST route: {path}"})
            except ContractCycleError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": str(exc), "reason_code": exc.reason_code, "cycle_path": list(exc.cycle_path)},
                )
            except StaleContractVersionError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": str(exc),
                        "reason_code": exc.reason_code,
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    },
                )
            except (KeyError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return SnowplowApiHandler


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    settings: PipelineSettings | None = None,
) -> ThreadingHTTPServer:
    pipeline = SnowplowFeaturePipeline(settings=settings)
    handler_cls = make_request_handler(pipeline)
    return ThreadingHTTPServer((host, int(port)), handler_cls)
