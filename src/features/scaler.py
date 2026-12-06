"""Train-only feature scaling and importance-based feature selection."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional

from src.features.extractor import ALL_FEATURE_NAMES, WindowFeatureVector


@dataclass
class TrainOnlyFeatureProcessor:
    """Fits standardization & variance/mutual-separation selection ONLY on training data."""

    candidate_features: tuple[str, ...] = ALL_FEATURE_NAMES
    variance_threshold: float = 1e-8
    top_k_features: Optional[int] = None

    selected_features: list[str] = field(default_factory=list)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    feature_importances: dict[str, float] = field(default_factory=dict)
    fitted: bool = False

    def fit(self, train_vectors: list[WindowFeatureVector]) -> "TrainOnlyFeatureProcessor":
        """Compute training statistics and select informative non-redundant features."""
        if not train_vectors:
            raise ValueError("Cannot fit feature processor on empty training set")

        n = len(train_vectors)
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        kept: list[str] = []

        for feat in self.candidate_features:
            vals = [v.features[feat] for v in train_vectors]
            mean_val = sum(vals) / n
            var_val = sum((x - mean_val) ** 2 for x in vals) / max(1, n)
            std_val = math.sqrt(var_val)
            means[feat] = mean_val
            stds[feat] = std_val if std_val > 1e-9 else 1.0
            if var_val > self.variance_threshold:
                kept.append(feat)

        if not kept:
            kept = list(self.candidate_features)

        # Compute Fisher / ANOVA-F style class separability on training data only
        importances: dict[str, float] = {}
        by_class: dict[str, list[WindowFeatureVector]] = {}
        for vec in train_vectors:
            by_class.setdefault(vec.label_category.value, []).append(vec)

        for feat in kept:
            global_mean = means[feat]
            ss_between = 0.0
            ss_within = 0.0
            for group in by_class.values():
                g_vals = [v.features[feat] for v in group]
                g_mean = sum(g_vals) / len(g_vals)
                ss_between += len(g_vals) * ((g_mean - global_mean) ** 2)
                ss_within += sum((x - g_mean) ** 2 for x in g_vals)
            score = ss_between / max(ss_within, 1e-9)
            importances[feat] = score

        # Normalize importances to sum to 1.0
        total_imp = sum(importances.values())
        if total_imp > 0:
            importances = {k: v / total_imp for k, v in importances.items()}
        else:
            uniform = 1.0 / len(kept)
            importances = {k: uniform for k in kept}

        ranked = sorted(kept, key=lambda f: importances[f], reverse=True)
        if self.top_k_features is not None and self.top_k_features > 0:
            selected = ranked[: min(self.top_k_features, len(ranked))]
        else:
            selected = ranked

        self.means = means
        self.stds = stds
        self.feature_importances = importances
        self.selected_features = selected
        self.fitted = True
        return self

    def transform_one(self, vector: WindowFeatureVector) -> list[float]:
        """Standardize a single feature vector using training-fold parameters."""
        if not self.fitted:
            raise RuntimeError("TrainOnlyFeatureProcessor must be fitted before transform")
        return [
            (vector.features[f] - self.means[f]) / self.stds[f]
            for f in self.selected_features
        ]

    def transform(self, vectors: list[WindowFeatureVector]) -> list[list[float]]:
        """Standardize a batch of feature vectors."""
        return [self.transform_one(v) for v in vectors]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_features": list(self.candidate_features),
            "variance_threshold": self.variance_threshold,
            "top_k_features": self.top_k_features,
            "selected_features": self.selected_features,
            "means": self.means,
            "stds": self.stds,
            "feature_importances": self.feature_importances,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrainOnlyFeatureProcessor":
        obj = cls(
            candidate_features=tuple(payload["candidate_features"]),
            variance_threshold=float(payload["variance_threshold"]),
            top_k_features=payload.get("top_k_features"),
        )
        obj.selected_features = list(payload["selected_features"])
        obj.means = {k: float(v) for k, v in payload["means"].items()}
        obj.stds = {k: float(v) for k, v in payload["stds"].items()}
        obj.feature_importances = {
            k: float(v) for k, v in payload["feature_importances"].items()
        }
        obj.fitted = bool(payload["fitted"])
        return obj
