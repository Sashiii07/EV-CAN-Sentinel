"""CLI JSON bridge allowing Express (Node) and FastAPI to share one Python ML core."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from src.detection.pipeline_service import SentinelService
from src.fusion.hybrid_engine import HybridDecisionConfig
from src.security.risk_engine import RiskConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="EV-CAN Sentinel Engine CLI")
    parser.add_argument(
        "action",
        choices=[
            "summary",
            "train",
            "analyze",
            "state",
            "benchmarks",
            "replay",
            "explain",
            "ack_alert",
        ],
    )
    parser.add_argument("--payload", default="{}", help="JSON payload arguments")
    args = parser.parse_args()

    try:
        params = json.loads(args.payload)
    except json.JSONDecodeError as exc:
        print(json.dumps({"error": f"Invalid JSON payload: {exc}"}), file=sys.stderr)
        return 1

    svc = SentinelService(Path("."))

    if args.action == "summary":
        out = svc.get_dataset_summary()
    elif args.action == "train":
        fusion_cfg = HybridDecisionConfig(
            known_attack_conf_threshold=float(params.get("known_attack_conf_threshold", 0.65)),
            normal_conf_threshold=float(params.get("normal_conf_threshold", 0.60)),
            min_class_margin=float(params.get("min_class_margin", 0.15)),
            anomaly_warn_threshold=float(params.get("anomaly_warn_threshold", 0.56)),
            anomaly_critical_threshold=float(params.get("anomaly_critical_threshold", 0.66)),
        )
        out = svc.train_and_evaluate(
            window_size=int(params.get("window_size", 100)),
            random_seed=int(params.get("random_seed", 42)),
            fusion_config=fusion_cfg,
            source_mode=str(params.get("source_mode", "auto")),
        )
    elif args.action == "analyze":
        fusion_cfg = HybridDecisionConfig(
            known_attack_conf_threshold=float(params.get("known_attack_conf_threshold", 0.65)),
            normal_conf_threshold=float(params.get("normal_conf_threshold", 0.60)),
            min_class_margin=float(params.get("min_class_margin", 0.15)),
            anomaly_warn_threshold=float(params.get("anomaly_warn_threshold", 0.56)),
            anomaly_critical_threshold=float(params.get("anomaly_critical_threshold", 0.66)),
        )
        risk_cfg = RiskConfig(
            medium_threshold=float(params.get("medium_threshold", 30.0)),
            high_threshold=float(params.get("high_threshold", 60.0)),
            critical_threshold=float(params.get("critical_threshold", 80.0)),
        )
        out = svc.analyze_traffic(
            window_size=int(params.get("window_size", 100)),
            fusion_config=fusion_cfg,
            risk_config=risk_cfg,
            source_mode=str(params.get("source_mode", "auto")),
        )
    elif args.action == "state":
        out = svc.get_runtime_state()
    elif args.action == "benchmarks":
        out = svc.get_benchmark_results()
    elif args.action == "replay":
        out = svc.run_replay(
            playback_speed=float(params.get("playback_speed", 2.0)),
            max_frames=int(params.get("max_frames", 360)),
            window_size=int(params.get("window_size", 50)),
        )
    elif args.action == "explain":
        target_id = str(params.get("id", ""))
        state = svc.get_runtime_state()
        exp = state.get("explanations", {}).get(target_id)
        if exp is None:
            print(json.dumps({"error": f"Explanation ID {target_id!r} not found"}))
            return 2
        out = exp
    elif args.action == "ack_alert":
        alert_id = str(params.get("alert_id", ""))
        ok = svc.acknowledge_alert(alert_id)
        out = {"acknowledged": ok, "alert_id": alert_id}
    else:
        return 1

    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
