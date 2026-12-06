"""Phase 6 Explainable AI (SHAP-style attribution) module."""

from src.explainability.shap_explainer import (
    EXPLAINABILITY_DISCLAIMER,
    FeatureAttribution,
    PredictionExplanation,
    CANExplainabilityEngine,
)

__all__ = [
    "EXPLAINABILITY_DISCLAIMER",
    "FeatureAttribution",
    "PredictionExplanation",
    "CANExplainabilityEngine",
]
