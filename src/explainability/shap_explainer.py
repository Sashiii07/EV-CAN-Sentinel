"""Explainable AI module providing SHAP-style feature attributions & rationale.

Combines additive XGBoost tree-path logit contributions with Isolation Forest
normal-baseline z-score deviations. Explicitly notes that feature attributions
explain model behavior rather than proving the root cause of a vehicle fault.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.features.extractor import WindowFeatureVector
from src.fusion.hybrid_engine import HybridDecision, HybridOutcomeType
from src.models.supervised import GradientBoostedCANClassifier
from src.models.unsupervised import UnsupervisedPrediction

EXPLAINABILITY_DISCLAIMER = (
    "Feature attributions reflect statistical contributions to the ML model's "
    "decision boundary and do not constitute causal proof of a physical attack."
)

_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "dominant_can_id_int": "Dominant CAN arbitration ID numeric priority",
    "unique_can_id_count": "Distinct CAN IDs observed in window",
    "dlc_mean": "Average Data Length Code (bytes)",
    "payload_byte_mean": "Mean payload byte value",
    "payload_byte_std": "Payload byte standard deviation",
    "payload_unique_bytes_mean": "Unique byte values per frame",
    "payload_entropy_mean": "Mean payload Shannon entropy",
    "zero_byte_ratio": "Proportion of 0x00 padding bytes",
    "iat_mean_ms": "Mean inter-arrival time (ms)",
    "iat_std_ms": "Inter-arrival time standard deviation (ms)",
    "iat_min_ms": "Minimum inter-arrival gap (ms)",
    "message_rate_hz": "Window frame rate (Hz)",
    "dominant_id_freq_ratio": "Dominant CAN ID share of window",
    "burst_count_10ms": "Frames arriving within <=10ms bursts",
    "iat_cv": "Inter-arrival coefficient of variation",
    "id_transition_rate": "Adjacent CAN ID transition rate",
    "max_consecutive_dup_id": "Longest run of consecutive identical CAN IDs",
    "payload_change_rate": "Same-ID payload mutation rate",
    "can_id_entropy": "CAN ID distribution Shannon entropy",
    "high_priority_id_ratio": "Share of high-priority IDs (<= 0x0FF)",
}


@dataclass(frozen=True, slots=True)
class FeatureAttribution:
    """Attribution score for a single feature in a specific window prediction."""

    feature_name: str
    description: str
    raw_value: float
    standardized_value: float
    shap_contribution: float
    normal_deviation_z: float
    direction: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PredictionExplanation:
    """Complete XAI payload rendered in API, Streamlit, and React dashboards."""

    window_id: str
    outcome: str
    predicted_category: str
    confidence: float
    anomaly_score: float
    anomaly_threshold: float
    top_features: list[FeatureAttribution]
    reasons: list[str]
    disclaimer: str = EXPLAINABILITY_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "outcome": self.outcome,
            "predicted_category": self.predicted_category,
            "confidence": round(self.confidence, 4),
            "anomaly_score": round(self.anomaly_score, 4),
            "anomaly_threshold": round(self.anomaly_threshold, 4),
            "top_features": [f.to_dict() for f in self.top_features],
            "reasons": self.reasons,
            "disclaimer": self.disclaimer,
        }


class CANExplainabilityEngine:
    """Generates SHAP-style tree attributions + temporal/sequence anomaly reasons."""

    def explain(
        self,
        window_vec: WindowFeatureVector,
        scaled_x: list[float],
        selected_features: list[str],
        xgb_model: GradientBoostedCANClassifier,
        unsup_pred: UnsupervisedPrediction,
        fusion: HybridDecision,
        top_k: int = 8,
    ) -> PredictionExplanation:
        target_cls = (
            fusion.supervised_category.value
            if fusion.outcome != HybridOutcomeType.NORMAL
            else "Normal"
        )
        shap_map = xgb_model.explain_tree_path(scaled_x, target_class=target_cls)
        z_map = dict(unsup_pred.top_deviating_features)

        attributions: list[FeatureAttribution] = []
        for idx, feat in enumerate(selected_features):
            raw_val = float(window_vec.features.get(feat, 0.0))
            std_val = float(scaled_x[idx])
            contrib = float(shap_map.get(feat, 0.0))
            z_dev = float(z_map.get(feat, abs(std_val)))
            direction = "increases_risk" if contrib >= 0 else "supports_normal"
            attributions.append(
                FeatureAttribution(
                    feature_name=feat,
                    description=_FEATURE_DESCRIPTIONS.get(feat, feat),
                    raw_value=round(raw_val, 4),
                    standardized_value=round(std_val, 4),
                    shap_contribution=round(contrib, 4),
                    normal_deviation_z=round(z_dev, 3),
                    direction=direction,
                )
            )

        attributions.sort(
            key=lambda a: abs(a.shap_contribution) + 0.15 * a.normal_deviation_z,
            reverse=True,
        )
        top_items = attributions[:top_k]

        reasons: list[str] = [fusion.decision_rationale]
        feats = window_vec.features
        if feats.get("burst_count_10ms", 0.0) > 15 or feats.get("iat_mean_ms", 999.0) < 1.2:
            reasons.append(
                f"High transmission cadence observed (mean IAT={feats.get('iat_mean_ms', 0.0):.2f} ms, "
                f"10ms bursts={int(feats.get('burst_count_10ms', 0))})."
            )
        if feats.get("high_priority_id_ratio", 0.0) > 0.35:
            reasons.append(
                f"Elevated high-priority arbitration ID share ({feats.get('high_priority_id_ratio', 0.0):.1%}), "
                "consistent with bus contention or DoS flooding."
            )
        if feats.get("can_id_entropy", 0.0) > 3.6 and feats.get("unique_can_id_count", 0.0) > 18:
            reasons.append(
                f"Elevated CAN ID entropy ({feats.get('can_id_entropy', 0.0):.2f} bits across "
                f"{int(feats.get('unique_can_id_count', 0))} IDs), suggesting randomized frame injection."
            )
        if feats.get("max_consecutive_dup_id", 1.0) >= 6:
            reasons.append(
                f"Repeated consecutive identical CAN ID run ({int(feats.get('max_consecutive_dup_id', 1))} frames), "
                "indicative of targeted spoofing or flooding."
            )
        if feats.get("payload_change_rate", 0.0) > 0.45:
            reasons.append(
                f"Rapid same-ID payload mutation rate ({feats.get('payload_change_rate', 0.0):.1%})."
            )

        return PredictionExplanation(
            window_id=window_vec.window_id,
            outcome=fusion.outcome.value,
            predicted_category=fusion.predicted_category.value,
            confidence=fusion.supervised_confidence,
            anomaly_score=fusion.anomaly_score,
            anomaly_threshold=fusion.anomaly_threshold,
            top_features=top_items,
            reasons=reasons,
        )
