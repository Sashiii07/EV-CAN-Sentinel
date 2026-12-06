"""End-to-end tests covering preprocessing, causal features, models, fusion, XAI, risk, and replay."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.data.schema import AttackCategory
from src.detection.pipeline_service import SentinelService, generate_offline_test_fixture_corpus
from src.evaluation.benchmarks import run_full_benchmark_suite
from src.features.extractor import ALL_FEATURE_NAMES, CausalFeatureExtractor
from src.features.scaler import TrainOnlyFeatureProcessor
from src.fusion.hybrid_engine import HybridDecisionEngine, HybridOutcomeType
from src.models.supervised import GradientBoostedCANClassifier
from src.models.unsupervised import IsolationForestCANDetector
from src.preprocessing.pipeline import (
    PreprocessingConfig,
    build_sliding_windows,
    split_by_capture_or_time,
    split_leave_one_attack_out,
)
from src.simulation.replay import CANReplaySimulator, ReplayConfig


class TestHybridPipeline(unittest.TestCase):
    """Validates leakage-free windowing, hybrid models, fusion rules, XAI, and replay."""

    def setUp(self) -> None:
        self.corpus = generate_offline_test_fixture_corpus(frames_per_capture=250, seed=42)

    def test_sliding_windows_never_cross_capture_boundaries(self) -> None:
        windows = build_sliding_windows(
            self.corpus, PreprocessingConfig(window_size=50, step_size=25)
        )
        self.assertGreater(len(windows), 10)
        for win in windows:
            capture_ids = {f.capture_id for f in win.frames}
            self.assertEqual(len(capture_ids), 1)
            self.assertTrue(win.is_synthetic)

    def test_chronological_split_and_loao_isolation(self) -> None:
        split = split_by_capture_or_time(self.corpus, train_ratio=0.6, val_ratio=0.2, purge_gap_frames=20)
        self.assertGreater(len(split.train), 0)
        self.assertGreater(len(split.val), 0)
        self.assertGreater(len(split.test), 0)

        loao = split_leave_one_attack_out(self.corpus, AttackCategory.FUZZY)
        self.assertTrue(all(f.attack_category != AttackCategory.FUZZY for f in loao.train))
        self.assertTrue(any(f.attack_category == AttackCategory.FUZZY for f in loao.test))

    def test_hybrid_fusion_distinguishes_known_and_unfamiliar_traffic(self) -> None:
        windows = build_sliding_windows(
            self.corpus, PreprocessingConfig(window_size=50, step_size=25)
        )
        extractor = CausalFeatureExtractor(ALL_FEATURE_NAMES)
        vecs = extractor.extract_batch(windows)
        proc = TrainOnlyFeatureProcessor().fit(vecs)
        X = proc.transform(vecs)
        y = [v.label_category for v in vecs]
        X_norm = [x for x, lbl in zip(X, y) if lbl == AttackCategory.NORMAL]

        xgb = GradientBoostedCANClassifier(n_estimators=12, random_seed=42).fit(
            X, y, proc.selected_features
        )
        if_det = IsolationForestCANDetector(n_estimators=24, random_seed=42).fit(
            X_norm, proc.selected_features
        )
        fusion = HybridDecisionEngine()

        decisions = [fusion.fuse(xgb.predict_one(x), if_det.predict_one(x)) for x in X]
        outcomes = {d.outcome for d in decisions}
        self.assertIn(HybridOutcomeType.NORMAL, outcomes)
        self.assertIn(HybridOutcomeType.KNOWN_ATTACK, outcomes)

    def test_benchmark_suite_and_service_persistence(self) -> None:
        bench = run_full_benchmark_suite(self.corpus, window_size=50, random_seed=42)
        self.assertEqual(len(bench["models"]), 6)
        self.assertTrue(bench["is_synthetic_data"])
        self.assertGreater(len(bench["window_ablation"]), 0)
        self.assertGreater(len(bench["leave_one_attack_out"]), 0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            svc = SentinelService(Path(tmp_dir))
            state = svc.analyze_traffic(window_size=50)
            self.assertGreater(state["summary"]["total_windows_analyzed"], 0)
            self.assertGreater(len(state["explanations"]), 0)

            events = list(
                CANReplaySimulator().stream_frames(
                    self.corpus[:120], ReplayConfig(playback_speed=4.0, max_frames=100)
                )
            )
            self.assertEqual(len(events), 100)
            self.assertEqual(events[0].monitoring_mode, "OFFLINE_SOFTWARE_REPLAY")


if __name__ == "__main__":
    unittest.main()
