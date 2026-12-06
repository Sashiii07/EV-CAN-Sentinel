"""Reproducible model comparison, feature ablation, window ablation & LOAO experiments."""

from __future__ import annotations

import time
from typing import Any

from src.data.schema import AttackCategory, CanonicalCANFrame
from src.evaluation.metrics import EvaluationReport, evaluate_multiclass_and_binary
from src.features.extractor import ALL_FEATURE_NAMES, FEATURE_GROUPS, CausalFeatureExtractor
from src.features.scaler import TrainOnlyFeatureProcessor
from src.fusion.hybrid_engine import HybridDecisionConfig, HybridDecisionEngine
from src.models.supervised import GradientBoostedCANClassifier, RandomForestCANClassifier
from src.models.unsupervised import (
    Avatefipour2019Baseline,
    IsolationForestCANDetector,
    OneClassSVMCANDetector,
)
from src.preprocessing.pipeline import (
    PreprocessingConfig,
    build_sliding_windows,
    split_by_capture_or_time,
    split_leave_one_attack_out,
)


def run_full_benchmark_suite(
    frames: list[CanonicalCANFrame],
    window_size: int = 100,
    random_seed: int = 42,
    fusion_config: HybridDecisionConfig | None = None,
) -> dict[str, Any]:
    """Run all scientific experiments on `frames` with zero data leakage."""
    is_synth = any(f.is_synthetic for f in frames)
    split = split_by_capture_or_time(
        frames, train_ratio=0.6, val_ratio=0.2, purge_gap_frames=min(50, window_size)
    )

    step = max(1, window_size // 2)
    pp_cfg = PreprocessingConfig(window_size=window_size, step_size=step)
    train_wins = build_sliding_windows(split.train, pp_cfg)
    val_wins = build_sliding_windows(split.val, pp_cfg)
    test_wins = build_sliding_windows(split.test, pp_cfg)

    extractor = CausalFeatureExtractor(ALL_FEATURE_NAMES)
    train_vecs = extractor.extract_batch(train_wins)
    val_vecs = extractor.extract_batch(val_wins)
    test_vecs = extractor.extract_batch(test_wins)

    processor = TrainOnlyFeatureProcessor(candidate_features=ALL_FEATURE_NAMES).fit(train_vecs)
    X_train = processor.transform(train_vecs)
    y_train = [v.label_category for v in train_vecs]

    X_val_norm = processor.transform(
        [v for v in val_vecs if v.label_category == AttackCategory.NORMAL]
    )
    X_train_norm = [x for x, y in zip(X_train, y_train) if y == AttackCategory.NORMAL] or X_train

    X_test = processor.transform(test_vecs)
    y_test_labels = [v.label_category.value for v in test_vecs]
    y_test_attack = [1 if v.is_attack else 0 for v in test_vecs]
    win_durations_ms = [
        max(0.0, (w.end_timestamp - w.start_timestamp) * 1000.0) for w in test_wins
    ]
    mean_win_dur_ms = sum(win_durations_ms) / max(1, len(win_durations_ms))

    # 1. XGBoost (Primary Supervised)
    xgb = GradientBoostedCANClassifier(random_seed=random_seed).fit(
        X_train, y_train, processor.selected_features
    )
    t0 = time.perf_counter()
    xgb_preds = xgb.predict(X_test)
    xgb_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))

    xgb_report = evaluate_multiclass_and_binary(
        model_name="XGBoost (Class-Weighted GBDT)",
        y_true_labels=y_test_labels,
        y_pred_labels=[p.predicted_category.value for p in xgb_preds],
        y_true_attack=y_test_attack,
        y_pred_attack=[0 if p.predicted_category == AttackCategory.NORMAL else 1 for p in xgb_preds],
        attack_scores=[1.0 - p.probabilities.get("Normal", 0.0) for p in xgb_preds],
        avg_inference_ms=xgb_ms,
        detection_latency_ms=mean_win_dur_ms + xgb_ms,
        is_synthetic_data=is_synth,
    )

    # 2. Random Forest (Supervised Baseline)
    rf = RandomForestCANClassifier(random_seed=random_seed).fit(
        X_train, y_train, processor.selected_features
    )
    t0 = time.perf_counter()
    rf_preds = rf.predict(X_test)
    rf_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))

    rf_report = evaluate_multiclass_and_binary(
        model_name="Random Forest (Baseline)",
        y_true_labels=y_test_labels,
        y_pred_labels=[p.predicted_category.value for p in rf_preds],
        y_true_attack=y_test_attack,
        y_pred_attack=[0 if p.predicted_category == AttackCategory.NORMAL else 1 for p in rf_preds],
        attack_scores=[1.0 - p.probabilities.get("Normal", 0.0) for p in rf_preds],
        avg_inference_ms=rf_ms,
        detection_latency_ms=mean_win_dur_ms + rf_ms,
        is_synthetic_data=is_synth,
    )

    # 3. Isolation Forest (Primary Unsupervised)
    if_det = IsolationForestCANDetector(random_seed=random_seed).fit(
        X_train_norm, processor.selected_features, X_val_normal=X_val_norm
    )
    t0 = time.perf_counter()
    if_preds = if_det.predict(X_test)
    if_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))

    if_report = evaluate_multiclass_and_binary(
        model_name="Isolation Forest (Normal-Trained)",
        y_true_labels=["Attack" if y == 1 else "Normal" for y in y_test_attack],
        y_pred_labels=["Attack" if p.is_anomaly else "Normal" for p in if_preds],
        y_true_attack=y_test_attack,
        y_pred_attack=[1 if p.is_anomaly else 0 for p in if_preds],
        attack_scores=[p.anomaly_score for p in if_preds],
        avg_inference_ms=if_ms,
        detection_latency_ms=mean_win_dur_ms + if_ms,
        is_synthetic_data=is_synth,
        notes="Binary normal-vs-anomalous evaluation; threshold calibrated on normal validation split.",
    )

    # 4. Classical One-Class SVM (Unsupervised Baseline)
    ocsvm = OneClassSVMCANDetector(random_seed=random_seed).fit(
        X_train_norm, X_val_normal=X_val_norm
    )
    t0 = time.perf_counter()
    oc_preds = ocsvm.predict(X_test)
    oc_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))

    ocsvm_report = evaluate_multiclass_and_binary(
        model_name="One-Class SVM (RBF Baseline)",
        y_true_labels=["Attack" if y == 1 else "Normal" for y in y_test_attack],
        y_pred_labels=["Attack" if p.is_anomaly else "Normal" for p in oc_preds],
        y_true_attack=y_test_attack,
        y_pred_attack=[1 if p.is_anomaly else 0 for p in oc_preds],
        attack_scores=[p.anomaly_score for p in oc_preds],
        avg_inference_ms=oc_ms,
        detection_latency_ms=mean_win_dur_ms + oc_ms,
        is_synthetic_data=is_synth,
    )

    # 5. Avatefipour et al. (2019) Reproduced Baseline (CAN-ID frequency + Bat-OCSVM)
    normal_train_wins = [w for w in train_wins if not w.is_attack] or train_wins
    avatefipour = Avatefipour2019Baseline(random_seed=random_seed).fit(
        normal_train_wins, val_windows=val_wins
    )
    t0 = time.perf_counter()
    av_preds = avatefipour.predict_windows(test_wins)
    av_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_wins))

    av_report = evaluate_multiclass_and_binary(
        model_name="Avatefipour et al. (2019) Bat-OCSVM [Reproduced Baseline]",
        y_true_labels=["Attack" if y == 1 else "Normal" for y in y_test_attack],
        y_pred_labels=["Attack" if p.is_anomaly else "Normal" for p in av_preds],
        y_true_attack=y_test_attack,
        y_pred_attack=[1 if p.is_anomaly else 0 for p in av_preds],
        attack_scores=[p.anomaly_score for p in av_preds],
        avg_inference_ms=av_ms,
        detection_latency_ms=mean_win_dur_ms + av_ms,
        is_synthetic_data=is_synth,
        notes=(
            f"Reproduced frequency-based Modified OCSVM + Bat Algorithm (best nu={avatefipour.best_nu:.3f}, "
            f"gamma={avatefipour.best_gamma:.3f}) on current dataset split."
        ),
    )

    # 6. Proposed Hybrid Decision Fusion (XGBoost + Isolation Forest)
    fusion_engine = HybridDecisionEngine(fusion_config)
    t0 = time.perf_counter()
    hybrid_decisions = [
        fusion_engine.fuse(sup_p, unsup_p) for sup_p, unsup_p in zip(xgb_preds, if_preds)
    ]
    hyb_ms = xgb_ms + if_ms + (((time.perf_counter() - t0) * 1000.0) / max(1, len(test_wins)))

    hybrid_report = evaluate_multiclass_and_binary(
        model_name="Proposed Hybrid Framework (XGBoost + Isolation Forest)",
        y_true_labels=y_test_labels,
        y_pred_labels=[d.predicted_category.value for d in hybrid_decisions],
        y_true_attack=y_test_attack,
        y_pred_attack=[1 if d.is_flagged_suspicious else 0 for d in hybrid_decisions],
        attack_scores=[
            max(1.0 - d.class_probabilities.get("Normal", 0.0), d.anomaly_score)
            for d in hybrid_decisions
        ],
        avg_inference_ms=hyb_ms,
        detection_latency_ms=mean_win_dur_ms + hyb_ms,
        is_synthetic_data=is_synth,
    )

    # 7. Window-size ablation (50, 100, 200)
    window_ablation: list[dict[str, Any]] = []
    for w_sz in (50, 100, 200):
        w_cfg = PreprocessingConfig(window_size=w_sz, step_size=max(1, w_sz // 2))
        w_tr = extractor.extract_batch(build_sliding_windows(split.train, w_cfg))
        w_te = extractor.extract_batch(build_sliding_windows(split.test, w_cfg))
        if not w_tr or not w_te:
            continue
        w_proc = TrainOnlyFeatureProcessor().fit(w_tr)
        w_xgb = GradientBoostedCANClassifier(n_estimators=14, random_seed=random_seed).fit(
            w_proc.transform(w_tr),
            [v.label_category for v in w_tr],
            w_proc.selected_features,
        )
        t_w = time.perf_counter()
        w_preds = w_xgb.predict(w_proc.transform(w_te))
        w_ms = ((time.perf_counter() - t_w) * 1000.0) / max(1, len(w_te))
        w_rep = evaluate_multiclass_and_binary(
            model_name=f"Window={w_sz}",
            y_true_labels=[v.label_category.value for v in w_te],
            y_pred_labels=[p.predicted_category.value for p in w_preds],
            y_true_attack=[1 if v.is_attack else 0 for v in w_te],
            y_pred_attack=[0 if p.predicted_category == AttackCategory.NORMAL else 1 for p in w_preds],
            attack_scores=[1.0 - p.probabilities.get("Normal", 0.0) for p in w_preds],
            avg_inference_ms=w_ms,
            detection_latency_ms=w_ms,
            is_synthetic_data=is_synth,
        )
        window_ablation.append(
            {
                "window_size": w_sz,
                "test_windows": len(w_te),
                "accuracy": w_rep.accuracy,
                "f1_macro": w_rep.f1_macro,
                "roc_auc": w_rep.roc_auc,
                "avg_inference_ms": w_rep.avg_inference_ms,
            }
        )

    # 8. Feature-group ablation
    feature_ablation: list[dict[str, Any]] = []
    for grp_name, grp_cols in FEATURE_GROUPS.items():
        grp_ext = CausalFeatureExtractor(grp_cols)
        g_tr = grp_ext.extract_batch(train_wins)
        g_te = grp_ext.extract_batch(test_wins)
        g_proc = TrainOnlyFeatureProcessor(candidate_features=grp_cols).fit(g_tr)
        g_xgb = GradientBoostedCANClassifier(n_estimators=14, random_seed=random_seed).fit(
            g_proc.transform(g_tr), [v.label_category for v in g_tr], g_proc.selected_features
        )
        g_preds = g_xgb.predict(g_proc.transform(g_te))
        g_rep = evaluate_multiclass_and_binary(
            model_name=f"Features={grp_name}",
            y_true_labels=y_test_labels,
            y_pred_labels=[p.predicted_category.value for p in g_preds],
            y_true_attack=y_test_attack,
            y_pred_attack=[0 if p.predicted_category == AttackCategory.NORMAL else 1 for p in g_preds],
            attack_scores=[1.0 - p.probabilities.get("Normal", 0.0) for p in g_preds],
            avg_inference_ms=0.0,
            detection_latency_ms=0.0,
            is_synthetic_data=is_synth,
        )
        feature_ablation.append(
            {
                "feature_group": grp_name,
                "feature_count": len(grp_cols),
                "accuracy": g_rep.accuracy,
                "f1_macro": g_rep.f1_macro,
                "roc_auc": g_rep.roc_auc,
            }
        )

    # 9. Leave-One-Attack-Type-Out (LOAO) Unknown Attack Generalization
    loao_results: list[dict[str, Any]] = []
    present_attacks = sorted(
        {f.attack_category for f in frames if f.is_attack and f.attack_category != AttackCategory.UNKNOWN},
        key=lambda c: c.value,
    )
    for held_out in present_attacks:
        loao_split = split_leave_one_attack_out(frames, held_out_attack=held_out)
        if not loao_split.train or not loao_split.test:
            continue
        l_tr = extractor.extract_batch(build_sliding_windows(loao_split.train, pp_cfg))
        l_val = extractor.extract_batch(build_sliding_windows(loao_split.val, pp_cfg))
        l_te = extractor.extract_batch(build_sliding_windows(loao_split.test, pp_cfg))
        if not l_tr or not l_te:
            continue
        l_proc = TrainOnlyFeatureProcessor().fit(l_tr)
        l_X_tr = l_proc.transform(l_tr)
        l_y_tr = [v.label_category for v in l_tr]
        l_X_norm = [x for x, y in zip(l_X_tr, l_y_tr) if y == AttackCategory.NORMAL] or l_X_tr
        l_X_val_norm = l_proc.transform([v for v in l_val if v.label_category == AttackCategory.NORMAL])
        l_xgb = GradientBoostedCANClassifier(n_estimators=16, random_seed=random_seed).fit(
            l_X_tr, l_y_tr, l_proc.selected_features
        )
        l_if = IsolationForestCANDetector(random_seed=random_seed).fit(
            l_X_norm, l_proc.selected_features, X_val_normal=l_X_val_norm
        )
        l_X_te = l_proc.transform(l_te)
        l_sup_preds = l_xgb.predict(l_X_te)
        l_if_preds = l_if.predict(l_X_te)
        l_hyb = [fusion_engine.fuse(s, u) for s, u in zip(l_sup_preds, l_if_preds)]

        unseen_indices = [i for i, v in enumerate(l_te) if v.label_category == held_out]
        if not unseen_indices:
            continue
        sup_caught = sum(
            1 for i in unseen_indices if l_sup_preds[i].predicted_category != AttackCategory.NORMAL
        )
        hyb_caught = sum(1 for i in unseen_indices if l_hyb[i].is_flagged_suspicious)
        hyb_unfamiliar = sum(
            1
            for i in unseen_indices
            if l_hyb[i].outcome.value == "Suspicious / Unfamiliar Traffic"
        )
        loao_results.append(
            {
                "held_out_attack": held_out.value,
                "unseen_windows": len(unseen_indices),
                "supervised_only_detection_rate": round(sup_caught / len(unseen_indices), 4),
                "hybrid_detection_rate": round(hyb_caught / len(unseen_indices), 4),
                "flagged_as_unfamiliar_count": hyb_unfamiliar,
            }
        )

    models_list: list[EvaluationReport] = [
        hybrid_report,
        xgb_report,
        rf_report,
        if_report,
        ocsvm_report,
        av_report,
    ]

    return {
        "random_seed": random_seed,
        "window_size": window_size,
        "split_strategy": split.split_strategy,
        "train_windows": len(train_wins),
        "val_windows": len(val_wins),
        "test_windows": len(test_wins),
        "is_synthetic_data": is_synth,
        "feature_importances": [
            {
                "feature": feat,
                "anova_importance": round(processor.feature_importances.get(feat, 0.0), 4),
                "xgb_split_importance": round(xgb.feature_importances_.get(feat, 0.0), 4),
            }
            for feat in processor.selected_features
        ],
        "models": [m.to_dict() for m in models_list],
        "window_ablation": window_ablation,
        "feature_ablation": feature_ablation,
        "leave_one_attack_out": loao_results,
    }
