from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from .api_server import create_http_server
from .feat_pipeline import PipelineSettings, SnowplowFeaturePipeline
from .plow_contract_vault import ContractPublishRequest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snowplow_route_feats",
        description="Highway snowplow feature pipeline CLI",
    )
    parser.add_argument("--db-path", help="Override SQLite WAL database path")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Run standard library HTTP API server")
    serve_p.add_argument("--host", default=os.environ.get("SNOWPLOW_HOST", "0.0.0.0"))
    serve_p.add_argument("--port", type=int, default=int(os.environ.get("SNOWPLOW_PORT", "8000")))

    sub.add_parser("demo", help="Run sample snowplow feature pipeline demo")
    sub.add_parser("degraded", help="Run dirty-telemetry, outage fallback, and counterfactual leak checks")

    frame_p = sub.add_parser("frame", help="Build feature frames from JSON input files")
    frame_p.add_argument("--telemetry", required=True, help="Path to telemetry JSON file")
    frame_p.add_argument("--stations", required=True, help="Path to weather stations JSON file")
    frame_p.add_argument("--infer-ts", help="Override infer_ts ISO timestamp")
    frame_p.add_argument(
        "--recompute-reason",
        help="Record the frame as a recompute (e.g. ICE_PROBE_RECOVERY)",
    )
    frame_p.add_argument(
        "--probe-recovered",
        default="",
        help="Comma-separated segment ids whose ice probe recovered",
    )

    contract_p = sub.add_parser("contract", help="Inspect or publish feature contracts")
    contract_sub = contract_p.add_subparsers(dest="contract_action", required=True)
    contract_sub.add_parser("active", help="Show currently active contract")
    pub_p = contract_sub.add_parser("publish", help="Publish a new contract generation")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--schema-generation", required=True, choices=["v1", "v2", "v3"])
    pub_p.add_argument("--ood-threshold", type=float, default=6.5)
    pub_p.add_argument("--temperature", type=float, default=1.35)
    pub_p.add_argument("--note", default="cli contract publish")

    probe_p = sub.add_parser("probe", help="Run offline PSI and outage coverage probe")
    probe_p.add_argument("--slices", required=True, help="Path to evaluation slices JSON file")

    export_p = sub.add_parser("audit-export", help="Atomically export audit ledger JSON")
    export_p.add_argument("--output", required=True, help="Target JSON output path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    base_settings = PipelineSettings.from_env()
    if args.db_path:
        base_settings = PipelineSettings(
            db_path=Path(args.db_path),
            policy_path=base_settings.policy_path,
            baseline_path=base_settings.baseline_path,
            audit_export_path=base_settings.audit_export_path,
        )

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, settings=base_settings)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    pipeline = SnowplowFeaturePipeline(settings=base_settings)
    if args.command == "demo":
        print(json.dumps(pipeline.run_demo(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        print(json.dumps(pipeline.run_degraded_scenario(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "frame":
        t_data = json.loads(Path(args.telemetry).read_text(encoding="utf-8"))
        w_data = json.loads(Path(args.stations).read_text(encoding="utf-8"))
        infer_ts = args.infer_ts or t_data.get("infer_ts", "2026-01-18T06:30:00+08:00")
        recovered = [s.strip() for s in args.probe_recovered.split(",") if s.strip()]
        res = pipeline.build_feature_frames(
            route_batches=t_data.get("route_batches", []),
            stations=w_data.get("stations", []),
            infer_ts=infer_ts,
            recompute_reason=args.recompute_reason,
            probe_recovered_segments=recovered or None,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "contract":
        if args.contract_action == "active":
            print(json.dumps(pipeline.get_active_contract().to_dict(), ensure_ascii=False, indent=2))
            return 0
        active = pipeline.get_active_contract()
        req = ContractPublishRequest(
            expected_version=args.expected_version,
            schema_generation=args.schema_generation,
            ood_energy_threshold=args.ood_threshold,
            temperature_scale=args.temperature,
            bin_edges={g: {k: list(v) for k, v in f.items()} for g, f in active.bin_edges.items()},
            operator_dag={k: list(v) for k, v in active.operator_dag.items()},
            author="cli_operator",
            note=args.note,
        )
        receipt = pipeline.publish_contract(req)
        print(json.dumps(receipt.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "probe":
        s_data = json.loads(Path(args.slices).read_text(encoding="utf-8"))
        report = pipeline.leak_probe.evaluate_slices(s_data.get("slices", []))
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "audit-export":
        receipt = pipeline.feat_audit.export_snapshot(args.output)
        print(json.dumps(receipt.to_dict(), ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
