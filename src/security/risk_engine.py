"""Security risk-scoring engine and alert lifecycle management.

Note: The Risk Score (0-100) is a configurable uncalibrated operational severity
index combining attack criticality, anomaly score, classifier confidence,
temporal traffic deviation, and consecutive-window consistency—it is NOT a
calibrated probability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Optional

from src.data.schema import AttackCategory
from src.explainability.shap_explainer import PredictionExplanation
from src.features.extractor import WindowFeatureVector
from src.fusion.hybrid_engine import HybridDecision, HybridOutcomeType


class SeverityLevel(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Configurable risk weights and severity cutoffs."""

    weight_attack_type: float = 0.30
    weight_anomaly: float = 0.25
    weight_confidence: float = 0.20
    weight_traffic_dev: float = 0.15
    weight_consistency: float = 0.10
    medium_threshold: float = 30.0
    high_threshold: float = 60.0
    critical_threshold: float = 80.0


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    """Uncalibrated operational risk score (0-100) and severity classification."""

    risk_score: float
    severity: SeverityLevel
    components: dict[str, float]
    is_calibrated_probability: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk_score": round(self.risk_score, 2),
            "severity": self.severity.value,
            "components": {k: round(v, 3) for k, v in self.components.items()},
            "is_calibrated_probability": self.is_calibrated_probability,
        }


_CATEGORY_CRITICALITY: dict[AttackCategory, float] = {
    AttackCategory.NORMAL: 0.0,
    AttackCategory.RPM_SPOOFING: 0.78,
    AttackCategory.GEAR_SPOOFING: 0.88,
    AttackCategory.FUZZY: 0.85,
    AttackCategory.DOS: 0.96,
    AttackCategory.UNKNOWN: 0.72,
}


class RiskScoringEngine:
    """Computes operational risk severity from hybrid outputs and traffic deviation."""

    def __init__(self, config: Optional[RiskConfig] = None) -> None:
        self.config = config or RiskConfig()

    def assess(
        self,
        fusion: HybridDecision,
        window_vec: WindowFeatureVector,
        scaled_x: list[float],
        consecutive_suspicious_count: int = 1,
    ) -> RiskAssessment:
        cfg = self.config
        if fusion.outcome == HybridOutcomeType.NORMAL:
            # Low background risk proportional to residual anomaly score
            base = min(22.0, max(0.0, fusion.anomaly_score * 25.0))
            return RiskAssessment(
                risk_score=round(base, 2),
                severity=SeverityLevel.LOW,
                components={
                    "attack_criticality": 0.0,
                    "anomaly_component": fusion.anomaly_score,
                    "confidence_component": 0.0,
                    "traffic_deviation": 0.0,
                    "consistency": 0.0,
                },
            )

        cat_weight = _CATEGORY_CRITICALITY.get(fusion.predicted_category, 0.70)
        anom_norm = min(1.0, max(0.0, (fusion.anomaly_score - 0.35) / 0.45))
        conf_factor = (
            fusion.supervised_confidence
            if fusion.outcome == HybridOutcomeType.KNOWN_ATTACK
            else 0.5 * fusion.supervised_confidence + 0.5 * anom_norm
        )
        mean_abs_z = sum(abs(v) for v in scaled_x) / max(1, len(scaled_x))
        traffic_dev = min(1.0, mean_abs_z / 4.0)
        consistency = min(1.0, consecutive_suspicious_count / 4.0)

        raw_score = 100.0 * (
            cfg.weight_attack_type * cat_weight
            + cfg.weight_anomaly * anom_norm
            + cfg.weight_confidence * conf_factor
            + cfg.weight_traffic_dev * traffic_dev
            + cfg.weight_consistency * consistency
        )
        score = min(100.0, max(0.0, raw_score))

        if score >= cfg.critical_threshold:
            sev = SeverityLevel.CRITICAL
        elif score >= cfg.high_threshold:
            sev = SeverityLevel.HIGH
        elif score >= cfg.medium_threshold:
            sev = SeverityLevel.MEDIUM
        else:
            sev = SeverityLevel.LOW

        return RiskAssessment(
            risk_score=round(score, 2),
            severity=sev,
            components={
                "attack_criticality": cat_weight,
                "anomaly_component": anom_norm,
                "confidence_component": conf_factor,
                "traffic_deviation": traffic_dev,
                "consistency": consistency,
            },
        )


@dataclass
class SecurityAlert:
    """Structured security alert emitted for flagged CAN windows."""

    alert_id: str
    window_id: str
    capture_id: str
    timestamp: float
    can_id_hex: str
    attack_category: str
    outcome: str
    severity: str
    risk_score: float
    detection_method: str
    confidence: float
    anomaly_score: float
    explanation: str
    top_features: list[dict[str, Any]]
    is_synthetic: bool
    acknowledged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AlertManager:
    """Maintains alert history with filtering and analyst acknowledgment."""

    def __init__(self) -> None:
        self._alerts: list[SecurityAlert] = []
        self._seq = 0

    def clear(self) -> None:
        self._alerts.clear()
        self._seq = 0

    def maybe_emit(
        self,
        window_vec: WindowFeatureVector,
        fusion: HybridDecision,
        risk: RiskAssessment,
        explanation: PredictionExplanation,
    ) -> Optional[SecurityAlert]:
        if not fusion.is_flagged_suspicious and risk.severity == SeverityLevel.LOW:
            return None

        self._seq += 1
        alert = SecurityAlert(
            alert_id=f"ALT-{self._seq:05d}",
            window_id=window_vec.window_id,
            capture_id=window_vec.capture_id,
            timestamp=window_vec.end_timestamp,
            can_id_hex=window_vec.dominant_can_id_hex,
            attack_category=fusion.predicted_category.value,
            outcome=fusion.outcome.value,
            severity=risk.severity.value,
            risk_score=risk.risk_score,
            detection_method=fusion.detection_method,
            confidence=round(fusion.supervised_confidence, 4),
            anomaly_score=round(fusion.anomaly_score, 4),
            explanation=" ".join(explanation.reasons[:2]),
            top_features=[f.to_dict() for f in explanation.top_features[:4]],
            is_synthetic=window_vec.is_synthetic,
            acknowledged=False,
        )
        self._alerts.append(alert)
        return alert

    def list_alerts(
        self,
        severity: Optional[str] = None,
        attack_category: Optional[str] = None,
        detection_method: Optional[str] = None,
        search: Optional[str] = None,
    ) -> list[SecurityAlert]:
        out = self._alerts
        if severity and severity != "All":
            out = [a for a in out if a.severity.lower() == severity.lower()]
        if attack_category and attack_category != "All":
            out = [a for a in out if a.attack_category.lower() == attack_category.lower()]
        if detection_method and detection_method != "All":
            out = [a for a in out if detection_method.lower() in a.detection_method.lower()]
        if search:
            q = search.strip().lower()
            out = [
                a
                for a in out
                if q in a.alert_id.lower()
                or q in a.can_id_hex.lower()
                or q in a.attack_category.lower()
                or q in a.explanation.lower()
            ]
        return list(reversed(out))

    def acknowledge(self, alert_id: str) -> bool:
        for alert in self._alerts:
            if alert.alert_id == alert_id:
                alert.acknowledged = True
                return True
        return False
