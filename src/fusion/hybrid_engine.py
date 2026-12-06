"""Hybrid Decision Fusion combining Supervised XGBoost & Unsupervised Isolation Forest.

Decision rules explicitly distinguish:
1. Normal traffic
2. Known attack (DoS / Fuzzy / Gear spoofing / RPM spoofing)
3. Suspicious or unfamiliar traffic (e.g. unseen/zero-day attack patterns)
4. Low-confidence prediction (ambiguous margin requiring analyst triage)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Optional

from src.data.schema import AttackCategory
from src.models.supervised import SupervisedPrediction
from src.models.unsupervised import UnsupervisedPrediction


class HybridOutcomeType(str, Enum):
    """Four transparent, non-binary hybrid fusion outcomes."""

    NORMAL = "Normal"
    KNOWN_ATTACK = "Known Attack"
    SUSPICIOUS_UNFAMILIAR = "Suspicious / Unfamiliar Traffic"
    LOW_CONFIDENCE = "Low-Confidence Prediction"


@dataclass(frozen=True, slots=True)
class HybridDecisionConfig:
    """Configurable thresholds calibrated on validation data."""

    known_attack_conf_threshold: float = 0.65
    normal_conf_threshold: float = 0.60
    min_class_margin: float = 0.15
    anomaly_warn_threshold: float = 0.56
    anomaly_critical_threshold: float = 0.66


@dataclass(frozen=True, slots=True)
class HybridDecision:
    """Complete decision record produced by fusing Module A and Module B."""

    outcome: HybridOutcomeType
    predicted_category: AttackCategory
    is_flagged_suspicious: bool
    detection_method: str
    supervised_category: AttackCategory
    supervised_confidence: float
    supervised_margin: float
    class_probabilities: dict[str, float]
    anomaly_score: float
    anomaly_threshold: float
    is_anomaly: bool
    decision_rationale: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["outcome"] = self.outcome.value
        data["predicted_category"] = self.predicted_category.value
        data["supervised_category"] = self.supervised_category.value
        return data


class HybridDecisionEngine:
    """Transparent rule-based fusion layer over XGBoost + Isolation Forest."""

    def __init__(self, config: Optional[HybridDecisionConfig] = None) -> None:
        self.config = config or HybridDecisionConfig()

    def fuse(
        self,
        sup: SupervisedPrediction,
        unsup: UnsupervisedPrediction,
    ) -> HybridDecision:
        cfg = self.config
        anom_thresh = max(unsup.threshold, cfg.anomaly_warn_threshold)
        anom_elevated = unsup.anomaly_score >= anom_thresh
        anom_severe = unsup.anomaly_score >= max(anom_thresh + 0.05, cfg.anomaly_critical_threshold)

        # Case 1: Supervised model predicts a known attack category
        if sup.predicted_category != AttackCategory.NORMAL:
            if sup.confidence >= cfg.known_attack_conf_threshold and sup.margin >= cfg.min_class_margin:
                method = (
                    "Hybrid Consensus (XGBoost + Isolation Forest)"
                    if anom_elevated
                    else "Supervised Classifier (XGBoost)"
                )
                rationale = (
                    f"XGBoost classified traffic as {sup.predicted_category.value} "
                    f"with {sup.confidence:.1%} confidence (margin {sup.margin:.2f})"
                    + (
                        f", corroborated by elevated Isolation Forest anomaly score ({unsup.anomaly_score:.3f})."
                        if anom_elevated
                        else "."
                    )
                )
                return HybridDecision(
                    outcome=HybridOutcomeType.KNOWN_ATTACK,
                    predicted_category=sup.predicted_category,
                    is_flagged_suspicious=True,
                    detection_method=method,
                    supervised_category=sup.predicted_category,
                    supervised_confidence=sup.confidence,
                    supervised_margin=sup.margin,
                    class_probabilities=sup.probabilities,
                    anomaly_score=unsup.anomaly_score,
                    anomaly_threshold=anom_thresh,
                    is_anomaly=anom_elevated,
                    decision_rationale=rationale,
                )

            # Supervised leaned toward an attack, but confidence/margin is weak
            if anom_severe:
                return HybridDecision(
                    outcome=HybridOutcomeType.SUSPICIOUS_UNFAMILIAR,
                    predicted_category=AttackCategory.UNKNOWN,
                    is_flagged_suspicious=True,
                    detection_method="Unsupervised Escalation (Isolation Forest)",
                    supervised_category=sup.predicted_category,
                    supervised_confidence=sup.confidence,
                    supervised_margin=sup.margin,
                    class_probabilities=sup.probabilities,
                    anomaly_score=unsup.anomaly_score,
                    anomaly_threshold=anom_thresh,
                    is_anomaly=True,
                    decision_rationale=(
                        f"Supervised prediction ({sup.predicted_category.value}, {sup.confidence:.1%}) "
                        f"was below confidence threshold, but Isolation Forest flagged strong deviation "
                        f"({unsup.anomaly_score:.3f} >= {anom_thresh:.3f})."
                    ),
                )

            return HybridDecision(
                outcome=HybridOutcomeType.LOW_CONFIDENCE,
                predicted_category=sup.predicted_category,
                is_flagged_suspicious=True,
                detection_method="Hybrid Confidence Gate",
                supervised_category=sup.predicted_category,
                supervised_confidence=sup.confidence,
                supervised_margin=sup.margin,
                class_probabilities=sup.probabilities,
                anomaly_score=unsup.anomaly_score,
                anomaly_threshold=anom_thresh,
                is_anomaly=anom_elevated,
                decision_rationale=(
                    f"Ambiguous supervised classification ({sup.predicted_category.value}, "
                    f"conf={sup.confidence:.1%}, margin={sup.margin:.2f}); queued for analyst review."
                ),
            )

        # Case 2: Supervised model predicts Normal
        if anom_elevated:
            # Crucially catches unknown / leave-one-attack-out patterns without blindly labeling as a known attack
            return HybridDecision(
                outcome=HybridOutcomeType.SUSPICIOUS_UNFAMILIAR,
                predicted_category=AttackCategory.UNKNOWN,
                is_flagged_suspicious=True,
                detection_method="Unsupervised Anomaly Detector (Isolation Forest)",
                supervised_category=sup.predicted_category,
                supervised_confidence=sup.confidence,
                supervised_margin=sup.margin,
                class_probabilities=sup.probabilities,
                anomaly_score=unsup.anomaly_score,
                anomaly_threshold=anom_thresh,
                is_anomaly=True,
                decision_rationale=(
                    f"XGBoost predicted Normal ({sup.confidence:.1%}), but Isolation Forest detected "
                    f"unfamiliar distribution shift (anomaly score {unsup.anomaly_score:.3f} >= {anom_thresh:.3f})."
                ),
            )

        if sup.confidence < cfg.normal_conf_threshold or sup.margin < cfg.min_class_margin:
            return HybridDecision(
                outcome=HybridOutcomeType.LOW_CONFIDENCE,
                predicted_category=AttackCategory.NORMAL,
                is_flagged_suspicious=False,
                detection_method="Hybrid Confidence Gate",
                supervised_category=sup.predicted_category,
                supervised_confidence=sup.confidence,
                supervised_margin=sup.margin,
                class_probabilities=sup.probabilities,
                anomaly_score=unsup.anomaly_score,
                anomaly_threshold=anom_thresh,
                is_anomaly=False,
                decision_rationale=(
                    f"Normal class selected with low confidence ({sup.confidence:.1%}, "
                    f"margin={sup.margin:.2f}) and normal anomaly score ({unsup.anomaly_score:.3f})."
                ),
            )

        return HybridDecision(
            outcome=HybridOutcomeType.NORMAL,
            predicted_category=AttackCategory.NORMAL,
            is_flagged_suspicious=False,
            detection_method="Hybrid Consensus (Normal)",
            supervised_category=sup.predicted_category,
            supervised_confidence=sup.confidence,
            supervised_margin=sup.margin,
            class_probabilities=sup.probabilities,
            anomaly_score=unsup.anomaly_score,
            anomaly_threshold=anom_thresh,
            is_anomaly=False,
            decision_rationale=(
                f"Traffic aligns with normal CAN distribution (XGBoost Normal {sup.confidence:.1%}, "
                f"Isolation Forest {unsup.anomaly_score:.3f} < {anom_thresh:.3f})."
            ),
        )
