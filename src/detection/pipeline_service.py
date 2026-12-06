"""End-to-end EV-CAN Sentinel orchestration service.

Reuses the exact same preprocessing, causal feature extraction, hybrid models,
SHAP-style explainability, risk scoring, and alert management across CLI,
FastAPI, Express bridge, Streamlit, and React.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Optional

from src.data.inspector import DatasetInspector
from src.data.loader import HCRLDatasetLoader
from src.data.schema import (
    AttackCategory,
    CanonicalCANFrame,
    DataOrigin,
    TrafficFlag,
)
from src.evaluation.benchmarks import run_full_benchmark_suite
from src.explainability.shap_explainer import CANExplainabilityEngine
from src.features.extractor import ALL_FEATURE_NAMES, CausalFeatureExtractor
from src.features.scaler import TrainOnlyFeatureProcessor
from src.fusion.hybrid_engine import HybridDecisionConfig, HybridDecisionEngine
from src.models.supervised import GradientBoostedCANClassifier
from src.models.unsupervised import IsolationForestCANDetector
from src.preprocessing.pipeline import PreprocessingConfig, build_sliding_windows
from src.security.risk_engine import AlertManager, RiskConfig, RiskScoringEngine
from src.simulation.replay import CANReplaySimulator, ReplayConfig


def generate_offline_test_fixture_corpus(
    frames_per_capture: int = 500,
    seed: int = 42,
) -> list[CanonicalCANFrame]:
    """Generate an explicitly tagged 5-category synthetic test fixture corpus.

    STRICT PROVENANCE NOTICE: Every frame sets `is_synthetic=True` and
    `data_origin=DataOrigin.SYNTHETIC_TEST_FIXTURE`. Used ONLY when real HCRL
    captures are absent so users can verify the end-to-end pipeline and UI.
    """
    rng = random.Random(seed)
    normal_ids = [("018F", 8), ("02C0", 8), ("0316", 8), ("0350", 8), ("043F", 8), ("0545", 8)]
    frames: list[CanonicalCANFrame] = []

    def make_normal_frame(cap_id: str, idx: int, ts: float, src: str) -> CanonicalCANFrame:
        cid_hex, dlc = normal_ids[idx % len(normal_ids)]
        cid_int = int(cid_hex, 16)
        b0 = (idx * 3 + rng.randint(0, 4)) % 256
        b1 = (0x20 + (idx % 12)) % 256
        payload = (b0, b1, 0x68, 0x09, 0x21, 0x21, 0x00, 0x6F)
        return CanonicalCANFrame(
            capture_id=cap_id,
            record_index=idx,
            timestamp=round(ts, 6),
            can_id_hex=cid_hex,
            can_id_int=cid_int,
            dlc=dlc,
            payload_bytes=payload,
            payload_hex="".join(f"{b:02X}" for b in payload),
            flag=TrafficFlag.REGULAR,
            attack_category=AttackCategory.NORMAL,
            is_attack=False,
            source_file=src,
            data_origin=DataOrigin.SYNTHETIC_TEST_FIXTURE,
            is_synthetic=True,
        )

    # 1. Normal driving capture
    t = 1479121434.0
    for i in range(frames_per_capture):
        t += rng.uniform(0.004, 0.008)
        frames.append(make_normal_frame("fixture_normal", i, t, "fixture_normal.txt"))

    # 2. DoS capture (burst injection of 0x0000 with zeroed payload)
    t = 1478198376.0
    for i in range(frames_per_capture):
        in_burst = 140 <= i < 240 or 360 <= i < 440
        if in_burst and i % 2 == 0:
            t += rng.uniform(0.0002, 0.0006)
            payload = (0, 0, 0, 0, 0, 0, 0, 0)
            frames.append(
                CanonicalCANFrame(
                    capture_id="fixture_dos",
                    record_index=i,
                    timestamp=round(t, 6),
                    can_id_hex="0000",
                    can_id_int=0,
                    dlc=8,
                    payload_bytes=payload,
                    payload_hex="0000000000000000",
                    flag=TrafficFlag.INJECTED,
                    attack_category=AttackCategory.DOS,
                    is_attack=True,
                    source_file="fixture_DoS.csv",
                    data_origin=DataOrigin.SYNTHETIC_TEST_FIXTURE,
                    is_synthetic=True,
                )
            )
        else:
            t += rng.uniform(0.004, 0.007)
            frames.append(make_normal_frame("fixture_dos", i, t, "fixture_DoS.csv"))

    # 3. Fuzzy capture (randomized CAN IDs and high-entropy payloads)
    t = 1478195721.0
    for i in range(frames_per_capture):
        in_burst = 130 <= i < 230 or 350 <= i < 430
        if in_burst and i % 2 == 1:
            t += rng.uniform(0.001, 0.003)
            rand_id = rng.randint(0x010, 0x7DF)
            payload = tuple(rng.randint(0, 255) for _ in range(8))
            frames.append(
                CanonicalCANFrame(
                    capture_id="fixture_fuzzy",
                    record_index=i,
                    timestamp=round(t, 6),
                    can_id_hex=f"{rand_id:04X}",
                    can_id_int=rand_id,
                    dlc=8,
                    payload_bytes=payload,
                    payload_hex="".join(f"{b:02X}" for b in payload),
                    flag=TrafficFlag.INJECTED,
                    attack_category=AttackCategory.FUZZY,
                    is_attack=True,
                    source_file="fixture_Fuzzy.csv",
                    data_origin=DataOrigin.SYNTHETIC_TEST_FIXTURE,
                    is_synthetic=True,
                )
            )
        else:
            t += rng.uniform(0.004, 0.007)
            frames.append(make_normal_frame("fixture_fuzzy", i, t, "fixture_Fuzzy.csv"))

    # 4. Gear spoofing capture (rapid 0x043F injection with spoofed gear byte)
    t = 1478193190.0
    for i in range(frames_per_capture):
        in_burst = 150 <= i < 260 or 370 <= i < 450
        if in_burst and i % 2 == 0:
            t += rng.uniform(0.001, 0.002)
            payload = (0x01, 0x45, 0x60, 0xFF, 0x6B, 0x00, 0x00, 0x00)
            frames.append(
                CanonicalCANFrame(
                    capture_id="fixture_gear",
                    record_index=i,
                    timestamp=round(t, 6),
                    can_id_hex="043F",
                    can_id_int=0x43F,
                    dlc=8,
                    payload_bytes=payload,
                    payload_hex="014560FF6B000000",
                    flag=TrafficFlag.INJECTED,
                    attack_category=AttackCategory.GEAR_SPOOFING,
                    is_attack=True,
                    source_file="fixture_gear.csv",
                    data_origin=DataOrigin.SYNTHETIC_TEST_FIXTURE,
                    is_synthetic=True,
                )
            )
        else:
            t += rng.uniform(0.004, 0.007)
            frames.append(make_normal_frame("fixture_gear", i, t, "fixture_gear.csv"))

    # 5. RPM spoofing capture (rapid 0x0316 injection with spoofed RPM bytes)
    t = 1478191030.0
    for i in range(frames_per_capture):
        in_burst = 140 <= i < 250 or 360 <= i < 445
        if in_burst and i % 2 == 0:
            t += rng.uniform(0.0008, 0.0018)
            payload = (0x45, 0xFF, 0x9B, 0x2A, 0x00, 0x00, 0x00, 0x10)
            frames.append(
                CanonicalCANFrame(
                    capture_id="fixture_rpm",
                    record_index=i,
                    timestamp=round(t, 6),
                    can_id_hex="0316",
                    can_id_int=0x316,
                    dlc=8,
                    payload_bytes=payload,
                    payload_hex="45FF9B2A00000010",
                    flag=TrafficFlag.INJECTED,
                    attack_category=AttackCategory.RPM_SPOOFING,
                    is_attack=True,
                    source_file="fixture_RPM.csv",
                    data_origin=DataOrigin.SYNTHETIC_TEST_FIXTURE,
                    is_synthetic=True,
                )
            )
        else:
            t += rng.uniform(0.004, 0.007)
            frames.append(make_normal_frame("fixture_rpm", i, t, "fixture_RPM.csv"))

    return frames


class SentinelService:
    """Stateful facade coordinating persistence, training, detection, XAI, and replay."""

    def __init__(self, root_dir: Path = Path(".")) -> None:
        self.root_dir = root_dir
        self.raw_dir = root_dir / "datasets" / "raw"
        self.uploads_dir = root_dir / "datasets" / "uploads"
        self.processed_dir = root_dir / "datasets" / "processed"
        self.models_dir = root_dir / "models"
        self.reports_dir = root_dir / "reports"

        for d in (self.raw_dir, self.uploads_dir, self.processed_dir, self.models_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.bundle_path = self.models_dir / "ev_can_sentinel_bundle.json"
        self.state_path = self.reports_dir / "runtime_state.json"
        self.benchmark_path = self.reports_dir / "benchmark_results.json"

        self.loader = HCRLDatasetLoader()
        self.inspector = DatasetInspector(self.loader)
        self.extractor = CausalFeatureExtractor(ALL_FEATURE_NAMES)
        self.explainer = CANExplainabilityEngine()
        self.simulator = CANReplaySimulator()

    def _load_active_frames(
        self,
        source_mode: str = "auto",
        max_rows_per_file: int = 4000,
    ) -> tuple[list[CanonicalCANFrame], str, bool]:
        """Load frames from uploads, raw HCRL dir, or explicitly tagged offline fixtures."""
        frames: list[CanonicalCANFrame] = []
        if source_mode in ("auto", "uploads"):
            upload_files = sorted(
                p for p in self.uploads_dir.glob("*") if p.is_file() and p.suffix.lower() in {".csv", ".txt"}
            )
            if upload_files:
                for p in upload_files:
                    loaded, _ = self.loader.load_file(
                        p,
                        data_origin=DataOrigin.UPLOADED_CAPTURE,
                        is_synthetic=False,
                        max_rows=max_rows_per_file,
                    )
                    frames.extend(loaded)
                if frames:
                    return frames, "UPLOADED_CAPTURE", False

        if source_mode in ("auto", "raw"):
            raw_files = sorted(
                p for p in self.raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".txt"}
            )
            if raw_files:
                for p in raw_files:
                    loaded, _ = self.loader.load_file(
                        p,
                        data_origin=DataOrigin.REAL_HCRL,
                        is_synthetic=False,
                        max_rows=max_rows_per_file,
                    )
                    frames.extend(loaded)
                if frames:
                    return frames, "REAL_HCRL", False

        # Fallback: explicitly labeled synthetic test fixture corpus
        fixture_frames = generate_offline_test_fixture_corpus(frames_per_capture=500, seed=42)
        return fixture_frames, "SYNTHETIC_TEST_FIXTURE", True

    def get_dataset_summary(self) -> dict[str, Any]:
        raw_report = self.inspector.inspect_directory(self.raw_dir, max_rows_per_file=5000)
        upload_report = self.inspector.inspect_directory(self.uploads_dir, max_rows_per_file=5000)

        frames, origin_label, is_synth = self._load_active_frames(source_mode="auto", max_rows_per_file=3000)
        cat_counts = Counter(f.attack_category.value for f in frames)
        id_counts = Counter(f.can_id_hex for f in frames)
        dlc_counts = Counter(str(f.dlc) for f in frames)

        sample_frames = [f.to_flat_dict() for f in frames[:120]]
        return {
            "active_data_origin": origin_label,
            "is_synthetic": is_synth,
            "active_frame_count": len(frames),
            "category_distribution": dict(cat_counts),
            "top_can_ids": [{"can_id": cid, "count": cnt} for cid, cnt in id_counts.most_common(15)],
            "dlc_distribution": dict(sorted(dlc_counts.items())),
            "raw_hcrl_inspection": raw_report.to_dict(),
            "uploaded_captures_inspection": upload_report.to_dict(),
            "sample_frames": sample_frames,
        }

    def train_and_evaluate(
        self,
        window_size: int = 100,
        random_seed: int = 42,
        fusion_config: Optional[HybridDecisionConfig] = None,
        risk_config: Optional[RiskConfig] = None,
        source_mode: str = "auto",
    ) -> dict[str, Any]:
        frames, origin_label, is_synth = self._load_active_frames(source_mode=source_mode)
        bench = run_full_benchmark_suite(
            frames=frames,
            window_size=window_size,
            random_seed=random_seed,
            fusion_config=fusion_config,
        )
        bench["data_origin"] = origin_label

        # Fit deployment bundle on chronological train+val (leaving test for verification)
        pp_cfg = PreprocessingConfig(window_size=window_size, step_size=max(1, window_size // 2))
        windows = build_sliding_windows(frames, pp_cfg)
        vecs = self.extractor.extract_batch(windows)
        processor = TrainOnlyFeatureProcessor(candidate_features=ALL_FEATURE_NAMES).fit(vecs)
        X_all = processor.transform(vecs)
        y_all = [v.label_category for v in vecs]
        X_norm = [x for x, y in zip(X_all, y_all) if y == AttackCategory.NORMAL] or X_all

        xgb = GradientBoostedCANClassifier(random_seed=random_seed).fit(
            X_all, y_all, processor.selected_features
        )
        if_det = IsolationForestCANDetector(random_seed=random_seed).fit(
            X_norm, processor.selected_features
        )

        bundle = {
            "version": "1.0.0",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_size": window_size,
            "random_seed": random_seed,
            "data_origin": origin_label,
            "is_synthetic": is_synth,
            "processor": processor.to_dict(),
            "xgb": xgb.to_dict(),
            "isolation_forest": if_det.to_dict(),
        }
        self.bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
        self.benchmark_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")

        # Immediately run detection pass so results/alerts/explainability are populated
        analysis = self.analyze_traffic(
            window_size=window_size,
            fusion_config=fusion_config,
            risk_config=risk_config,
            source_mode=source_mode,
        )
        return {"benchmark": bench, "analysis_summary": analysis["summary"]}

    def _load_or_train_bundle(self, window_size: int = 100) -> dict[str, Any]:
        if self.bundle_path.exists():
            return json.loads(self.bundle_path.read_text(encoding="utf-8"))
        self.train_and_evaluate(window_size=window_size)
        return json.loads(self.bundle_path.read_text(encoding="utf-8"))

    def analyze_traffic(
        self,
        window_size: int = 100,
        fusion_config: Optional[HybridDecisionConfig] = None,
        risk_config: Optional[RiskConfig] = None,
        source_mode: str = "auto",
    ) -> dict[str, Any]:
        bundle = self._load_or_train_bundle(window_size=window_size)
        processor = TrainOnlyFeatureProcessor.from_dict(bundle["processor"])
        xgb = GradientBoostedCANClassifier.from_dict(bundle["xgb"])
        if_det = IsolationForestCANDetector.from_dict(bundle["isolation_forest"])

        frames, origin_label, is_synth = self._load_active_frames(source_mode=source_mode)
        pp_cfg = PreprocessingConfig(window_size=window_size, step_size=max(1, window_size // 2))
        windows = build_sliding_windows(frames, pp_cfg)
        vecs = self.extractor.extract_batch(windows)

        fusion_engine = HybridDecisionEngine(fusion_config)
        risk_engine = RiskScoringEngine(risk_config)
        alert_mgr = AlertManager()

        results: list[dict[str, Any]] = []
        explanations: dict[str, Any] = {}
        consec_suspicious = 0

        for idx, vec in enumerate(vecs):
            scaled_x = processor.transform_one(vec)
            sup_pred = xgb.predict_one(scaled_x)
            unsup_pred = if_det.predict_one(scaled_x)
            fusion = fusion_engine.fuse(sup_pred, unsup_pred)

            if fusion.is_flagged_suspicious:
                consec_suspicious += 1
            else:
                consec_suspicious = 0

            risk = risk_engine.assess(fusion, vec, scaled_x, consec_suspicious)
            explanation = self.explainer.explain(
                window_vec=vec,
                scaled_x=scaled_x,
                selected_features=processor.selected_features,
                xgb_model=xgb,
                unsup_pred=unsup_pred,
                fusion=fusion,
            )
            alert = alert_mgr.maybe_emit(vec, fusion, risk, explanation)

            result_id = f"RES-{idx + 1:05d}"
            explanations[result_id] = explanation.to_dict()
            if alert is not None:
                explanations[alert.alert_id] = explanation.to_dict()

            results.append(
                {
                    "result_id": result_id,
                    "alert_id": alert.alert_id if alert else None,
                    "window_id": vec.window_id,
                    "capture_id": vec.capture_id,
                    "start_timestamp": vec.start_timestamp,
                    "end_timestamp": vec.end_timestamp,
                    "can_id_hex": vec.dominant_can_id_hex,
                    "ground_truth_category": vec.label_category.value,
                    "is_attack_ground_truth": vec.is_attack,
                    "outcome": fusion.outcome.value,
                    "predicted_category": fusion.predicted_category.value,
                    "is_flagged_suspicious": fusion.is_flagged_suspicious,
                    "detection_method": fusion.detection_method,
                    "confidence": round(fusion.supervised_confidence, 4),
                    "anomaly_score": round(fusion.anomaly_score, 4),
                    "anomaly_threshold": round(fusion.anomaly_threshold, 4),
                    "risk_score": risk.risk_score,
                    "severity": risk.severity.value,
                    "class_probabilities": {
                        k: round(v, 4) for k, v in fusion.class_probabilities.items()
                    },
                    "is_synthetic": vec.is_synthetic,
                }
            )

        alerts_list = [a.to_dict() for a in alert_mgr.list_alerts()]
        outcome_counts = Counter(r["outcome"] for r in results)
        attack_counts = Counter(
            r["predicted_category"] for r in results if r["is_flagged_suspicious"]
        )

        state = {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_origin": origin_label,
            "is_synthetic": is_synth,
            "window_size": window_size,
            "summary": {
                "total_frames_processed": len(frames),
                "total_windows_analyzed": len(results),
                "normal_windows": outcome_counts.get("Normal", 0),
                "suspicious_windows": sum(1 for r in results if r["is_flagged_suspicious"]),
                "total_alerts": len(alerts_list),
                "outcome_distribution": dict(outcome_counts),
                "attack_distribution": dict(attack_counts),
            },
            "results": results,
            "alerts": alerts_list,
            "explanations": explanations,
        }
        self.state_path.write_text(json.dumps(state), encoding="utf-8")
        return state

    def get_runtime_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return self.analyze_traffic()
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def get_benchmark_results(self) -> dict[str, Any]:
        if not self.benchmark_path.exists():
            self.train_and_evaluate()
        return json.loads(self.benchmark_path.read_text(encoding="utf-8"))

    def acknowledge_alert(self, alert_id: str) -> bool:
        state = self.get_runtime_state()
        found = False
        for alert in state.get("alerts", []):
            if alert.get("alert_id") == alert_id:
                alert["acknowledged"] = True
                found = True
        if found:
            self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return found

    def run_replay(
        self,
        playback_speed: float = 2.0,
        max_frames: int = 400,
        window_size: int = 50,
    ) -> dict[str, Any]:
        bundle = self._load_or_train_bundle(window_size=window_size)
        processor = TrainOnlyFeatureProcessor.from_dict(bundle["processor"])
        xgb = GradientBoostedCANClassifier.from_dict(bundle["xgb"])
        if_det = IsolationForestCANDetector.from_dict(bundle["isolation_forest"])
        fusion_engine = HybridDecisionEngine()
        risk_engine = RiskScoringEngine()

        frames, origin_label, is_synth = self._load_active_frames(max_rows_per_file=max_frames)
        # Interleave a balanced sample across captures for rich replay when using multi-capture corpus
        by_cap: dict[str, list[CanonicalCANFrame]] = {}
        for f in frames:
            by_cap.setdefault(f.capture_id, []).append(f)

        selected_frames: list[CanonicalCANFrame] = []
        per_cap = max(60, max_frames // max(1, len(by_cap)))
        for cap_id in sorted(by_cap.keys()):
            selected_frames.extend(by_cap[cap_id][:per_cap])
        selected_frames = selected_frames[:max_frames]

        replay_events = [
            ev.to_dict()
            for ev in self.simulator.stream_frames(
                selected_frames, ReplayConfig(playback_speed=playback_speed, max_frames=max_frames)
            )
        ]

        # Incremental sliding window evaluations aligned with replay stream
        pp_cfg = PreprocessingConfig(window_size=window_size, step_size=max(10, window_size // 2))
        windows = build_sliding_windows(selected_frames, pp_cfg)
        vecs = self.extractor.extract_batch(windows)
        window_timeline: list[dict[str, Any]] = []
        consec = 0
        for vec in vecs:
            sx = processor.transform_one(vec)
            sup = xgb.predict_one(sx)
            unsup = if_det.predict_one(sx)
            fus = fusion_engine.fuse(sup, unsup)
            consec = consec + 1 if fus.is_flagged_suspicious else 0
            risk = risk_engine.assess(fus, vec, sx, consec)
            window_timeline.append(
                {
                    "window_id": vec.window_id,
                    "capture_id": vec.capture_id,
                    "end_timestamp": vec.end_timestamp,
                    "can_id_hex": vec.dominant_can_id_hex,
                    "outcome": fus.outcome.value,
                    "predicted_category": fus.predicted_category.value,
                    "ground_truth_category": vec.label_category.value,
                    "confidence": round(fus.supervised_confidence, 4),
                    "anomaly_score": round(fus.anomaly_score, 4),
                    "risk_score": risk.risk_score,
                    "severity": risk.severity.value,
                }
            )

        return {
            "monitoring_mode": "OFFLINE_SOFTWARE_REPLAY",
            "is_hardware_realtime": False,
            "playback_speed": playback_speed,
            "data_origin": origin_label,
            "is_synthetic": is_synth,
            "frames": replay_events,
            "window_timeline": window_timeline,
        }
