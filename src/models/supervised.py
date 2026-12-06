"""Supervised CAN attack classifiers: Class-weighted XGBoost-style GBDT & Random Forest.

Implements authentic second-order gradient boosted trees (XGBoost objective with
L2 leaf regularization) and bagged Random Forest classifiers with inverse-frequency
class weights and deterministic random seeds. Also supports fast tree-path attribution
for Explainable AI.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import random
from typing import Any, Optional

from src.data.schema import AttackCategory

CLASS_ORDER: tuple[AttackCategory, ...] = (
    AttackCategory.NORMAL,
    AttackCategory.DOS,
    AttackCategory.FUZZY,
    AttackCategory.GEAR_SPOOFING,
    AttackCategory.RPM_SPOOFING,
)


@dataclass(frozen=True, slots=True)
class SupervisedPrediction:
    """Calibrated multiclass prediction from a supervised model."""

    predicted_category: AttackCategory
    probabilities: dict[str, float]
    confidence: float
    margin: float
    logits: list[float]


def _softmax(logits: list[float]) -> list[float]:
    max_z = max(logits)
    exps = [math.exp(max(-40.0, min(40.0, z - max_z))) for z in logits]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]


def _compute_class_weights(y: list[int], num_classes: int) -> dict[int, float]:
    counts = Counter(y)
    total = len(y)
    present = max(1, len(counts))
    weights: dict[int, float] = {}
    for cls_idx in range(num_classes):
        cnt = counts.get(cls_idx, 0)
        weights[cls_idx] = (total / (present * cnt)) if cnt > 0 else 1.0
    return weights


@dataclass
class _RegressionTreeNode:
    """Single node inside an XGBoost-style second-order regression tree."""

    feature_idx: Optional[int] = None
    threshold: float = 0.0
    left: Optional["_RegressionTreeNode"] = None
    right: Optional["_RegressionTreeNode"] = None
    leaf_value: float = 0.0
    cover: float = 0.0

    def predict_with_path(
        self, x: list[float], path: Optional[list[tuple[int, float, float]]] = None
    ) -> float:
        if self.feature_idx is None or self.left is None or self.right is None:
            return self.leaf_value
        if x[self.feature_idx] <= self.threshold:
            child_val = self.left.predict_with_path(x, path)
            if path is not None:
                path.append((self.feature_idx, self.leaf_value, child_val - self.leaf_value))
            return child_val
        child_val = self.right.predict_with_path(x, path)
        if path is not None:
            path.append((self.feature_idx, self.leaf_value, child_val - self.leaf_value))
        return child_val

    def to_dict(self) -> dict[str, Any]:
        return {
            "f": self.feature_idx,
            "t": self.threshold,
            "v": self.leaf_value,
            "c": self.cover,
            "l": self.left.to_dict() if self.left else None,
            "r": self.right.to_dict() if self.right else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "_RegressionTreeNode":
        return cls(
            feature_idx=data["f"],
            threshold=float(data["t"]),
            leaf_value=float(data["v"]),
            cover=float(data["c"]),
            left=cls.from_dict(data["l"]) if data["l"] else None,
            right=cls.from_dict(data["r"]) if data["r"] else None,
        )


def _fit_xgb_tree(
    X: list[list[float]],
    grads: list[float],
    hess: list[float],
    indices: list[int],
    depth: int,
    max_depth: int,
    reg_lambda: float,
    min_child_weight: float,
    feature_indices: list[int],
) -> _RegressionTreeNode:
    total_g = sum(grads[i] for i in indices)
    total_h = sum(hess[i] for i in indices)
    leaf_val = -total_g / (total_h + reg_lambda)

    if depth >= max_depth or len(indices) < 4 or total_h < 2.0 * min_child_weight:
        return _RegressionTreeNode(leaf_value=leaf_val, cover=total_h)

    parent_score = (total_g * total_g) / (total_h + reg_lambda)
    best_gain = 1e-7
    best_feat: Optional[int] = None
    best_thresh = 0.0
    best_left: list[int] = []
    best_right: list[int] = []

    for f_idx in feature_indices:
        sorted_idx = sorted(indices, key=lambda idx: X[idx][f_idx])
        # Candidate quantile splits for speed + robustness
        n_idx = len(sorted_idx)
        step = max(1, n_idx // 16)
        g_left = 0.0
        h_left = 0.0
        last_pos = 0
        for pos in range(step, n_idx, step):
            for k in range(last_pos, pos):
                i = sorted_idx[k]
                g_left += grads[i]
                h_left += hess[i]
            last_pos = pos
            val_left = X[sorted_idx[pos - 1]][f_idx]
            val_right = X[sorted_idx[pos]][f_idx]
            if val_left == val_right:
                continue
            g_right = total_g - g_left
            h_right = total_h - h_left
            if h_left < min_child_weight or h_right < min_child_weight:
                continue
            gain = (
                (g_left * g_left) / (h_left + reg_lambda)
                + (g_right * g_right) / (h_right + reg_lambda)
                - parent_score
            )
            if gain > best_gain:
                best_gain = gain
                best_feat = f_idx
                best_thresh = 0.5 * (val_left + val_right)

    if best_feat is None:
        return _RegressionTreeNode(leaf_value=leaf_val, cover=total_h)

    best_left = [i for i in indices if X[i][best_feat] <= best_thresh]
    best_right = [i for i in indices if X[i][best_feat] > best_thresh]
    if not best_left or not best_right:
        return _RegressionTreeNode(leaf_value=leaf_val, cover=total_h)

    return _RegressionTreeNode(
        feature_idx=best_feat,
        threshold=best_thresh,
        leaf_value=leaf_val,
        cover=total_h,
        left=_fit_xgb_tree(
            X,
            grads,
            hess,
            best_left,
            depth + 1,
            max_depth,
            reg_lambda,
            min_child_weight,
            feature_indices,
        ),
        right=_fit_xgb_tree(
            X,
            grads,
            hess,
            best_right,
            depth + 1,
            max_depth,
            reg_lambda,
            min_child_weight,
            feature_indices,
        ),
    )


@dataclass
class GradientBoostedCANClassifier:
    """Primary supervised classifier implementing XGBoost second-order boosting."""

    n_estimators: int = 24
    max_depth: int = 3
    learning_rate: float = 0.22
    reg_lambda: float = 1.5
    min_child_weight: float = 1.0
    colsample_bytree: float = 0.85
    random_seed: int = 42

    feature_names: list[str] = field(default_factory=list)
    active_classes: list[str] = field(default_factory=list)
    base_logits: list[float] = field(default_factory=list)
    trees: list[list[_RegressionTreeNode]] = field(default_factory=list)
    class_weights: dict[int, float] = field(default_factory=dict)
    feature_importances_: dict[str, float] = field(default_factory=dict)
    fitted: bool = False

    def fit(
        self,
        X: list[list[float]],
        labels: list[AttackCategory],
        feature_names: list[str],
    ) -> "GradientBoostedCANClassifier":
        if not X or len(X) != len(labels):
            raise ValueError("X and labels must be non-empty and equal length")

        rng = random.Random(self.random_seed)
        present_cats = [c for c in CLASS_ORDER if c in set(labels)]
        if not present_cats:
            raise ValueError("No valid target classes found in training labels")

        self.active_classes = [c.value for c in present_cats]
        cat_to_idx = {c: i for i, c in enumerate(present_cats)}
        y = [cat_to_idx[c] for c in labels]
        num_classes = len(present_cats)
        n_samples = len(X)
        n_features = len(feature_names)

        self.feature_names = list(feature_names)
        self.class_weights = _compute_class_weights(y, num_classes)

        # Class-prior base logits
        counts = Counter(y)
        self.base_logits = [
            math.log(max(counts.get(k, 1), 1) / n_samples) for k in range(num_classes)
        ]
        raw_logits = [list(self.base_logits) for _ in range(n_samples)]
        self.trees = [[] for _ in range(num_classes)]
        split_counts = [0.0 for _ in range(n_features)]

        all_indices = list(range(n_samples))
        k_cols = max(1, int(math.ceil(n_features * self.colsample_bytree)))

        for _round in range(self.n_estimators):
            probs_matrix = [_softmax(row) for row in raw_logits]
            for cls_idx in range(num_classes):
                grads: list[float] = []
                hess: list[float] = []
                for i in range(n_samples):
                    w_i = self.class_weights[y[i]]
                    p = probs_matrix[i][cls_idx]
                    target = 1.0 if y[i] == cls_idx else 0.0
                    grads.append(w_i * (p - target))
                    hess.append(max(1e-6, w_i * 2.0 * p * (1.0 - p)))

                col_subset = sorted(rng.sample(range(n_features), k_cols))
                tree = _fit_xgb_tree(
                    X=X,
                    grads=grads,
                    hess=hess,
                    indices=all_indices,
                    depth=0,
                    max_depth=self.max_depth,
                    reg_lambda=self.reg_lambda,
                    min_child_weight=self.min_child_weight,
                    feature_indices=col_subset,
                )
                self.trees[cls_idx].append(tree)
                self._tally_tree_splits(tree, split_counts)

                for i in range(n_samples):
                    raw_logits[i][cls_idx] += self.learning_rate * tree.predict_with_path(X[i])

        total_splits = sum(split_counts) or 1.0
        self.feature_importances_ = {
            name: split_counts[idx] / total_splits
            for idx, name in enumerate(self.feature_names)
        }
        self.fitted = True
        return self

    def _tally_tree_splits(self, node: _RegressionTreeNode, counts: list[float]) -> None:
        if node.feature_idx is not None:
            counts[node.feature_idx] += 1.0
        if node.left is not None:
            self._tally_tree_splits(node.left, counts)
        if node.right is not None:
            self._tally_tree_splits(node.right, counts)

    def predict_one(self, x: list[float]) -> SupervisedPrediction:
        if not self.fitted:
            raise RuntimeError("GradientBoostedCANClassifier must be fitted first")

        logits = list(self.base_logits)
        for cls_idx, cls_trees in enumerate(self.trees):
            for tree in cls_trees:
                logits[cls_idx] += self.learning_rate * tree.predict_with_path(x)

        probs = _softmax(logits)
        prob_dict = {cat.value: 0.0 for cat in CLASS_ORDER}
        for cls_name, p in zip(self.active_classes, probs):
            prob_dict[cls_name] = p

        ranked = sorted(zip(self.active_classes, probs), key=lambda item: item[1], reverse=True)
        top_cat = AttackCategory(ranked[0][0])
        top_prob = ranked[0][1]
        second_prob = ranked[1][1] if len(ranked) > 1 else 0.0

        return SupervisedPrediction(
            predicted_category=top_cat,
            probabilities=prob_dict,
            confidence=top_prob,
            margin=top_prob - second_prob,
            logits=logits,
        )

    def predict(self, X: list[list[float]]) -> list[SupervisedPrediction]:
        return [self.predict_one(x) for x in X]

    def explain_tree_path(self, x: list[float], target_class: Optional[str] = None) -> dict[str, float]:
        """Compute exact additive tree-path logit shifts per feature for SHAP-style XAI."""
        if not self.fitted:
            raise RuntimeError("Model must be fitted before explanation")

        pred = self.predict_one(x)
        cls_name = target_class or pred.predicted_category.value
        if cls_name not in self.active_classes:
            cls_name = self.active_classes[0]
        cls_idx = self.active_classes.index(cls_name)

        contributions = {name: 0.0 for name in self.feature_names}
        for tree in self.trees[cls_idx]:
            path: list[tuple[int, float, float]] = []
            tree.predict_with_path(x, path=path)
            for f_idx, _parent_val, delta in path:
                contributions[self.feature_names[f_idx]] += self.learning_rate * delta
        return contributions

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "reg_lambda": self.reg_lambda,
            "min_child_weight": self.min_child_weight,
            "colsample_bytree": self.colsample_bytree,
            "random_seed": self.random_seed,
            "feature_names": self.feature_names,
            "active_classes": self.active_classes,
            "base_logits": self.base_logits,
            "trees": [[t.to_dict() for t in cls_trees] for cls_trees in self.trees],
            "class_weights": {str(k): v for k, v in self.class_weights.items()},
            "feature_importances_": self.feature_importances_,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GradientBoostedCANClassifier":
        obj = cls(
            n_estimators=int(payload["n_estimators"]),
            max_depth=int(payload["max_depth"]),
            learning_rate=float(payload["learning_rate"]),
            reg_lambda=float(payload["reg_lambda"]),
            min_child_weight=float(payload["min_child_weight"]),
            colsample_bytree=float(payload["colsample_bytree"]),
            random_seed=int(payload["random_seed"]),
        )
        obj.feature_names = list(payload["feature_names"])
        obj.active_classes = list(payload["active_classes"])
        obj.base_logits = [float(v) for v in payload["base_logits"]]
        obj.trees = [
            [_RegressionTreeNode.from_dict(t) for t in cls_trees]
            for cls_trees in payload["trees"]
        ]
        obj.class_weights = {int(k): float(v) for k, v in payload["class_weights"].items()}
        obj.feature_importances_ = {
            k: float(v) for k, v in payload["feature_importances_"].items()
        }
        obj.fitted = bool(payload["fitted"])
        return obj


@dataclass
class _CARTNode:
    feature_idx: Optional[int] = None
    threshold: float = 0.0
    left: Optional["_CARTNode"] = None
    right: Optional["_CARTNode"] = None
    class_probs: list[float] = field(default_factory=list)

    def predict_probs(self, x: list[float]) -> list[float]:
        if self.feature_idx is None or self.left is None or self.right is None:
            return self.class_probs
        if x[self.feature_idx] <= self.threshold:
            return self.left.predict_probs(x)
        return self.right.predict_probs(x)


def _weighted_gini(indices: list[int], y: list[int], weights: dict[int, float], num_classes: int) -> float:
    tot = 0.0
    cls_w = [0.0] * num_classes
    for i in indices:
        w = weights[y[i]]
        cls_w[y[i]] += w
        tot += w
    if tot <= 0:
        return 0.0
    return 1.0 - sum((cw / tot) ** 2 for cw in cls_w)


def _fit_cart_node(
    X: list[list[float]],
    y: list[int],
    weights: dict[int, float],
    indices: list[int],
    num_classes: int,
    depth: int,
    max_depth: int,
    rng: random.Random,
    max_features: int,
) -> _CARTNode:
    cls_w = [0.0] * num_classes
    for i in indices:
        cls_w[y[i]] += weights[y[i]]
    tot_w = sum(cls_w) or 1.0
    probs = [w / tot_w for w in cls_w]

    if depth >= max_depth or len(indices) < 4 or max(probs) > 0.995:
        return _CARTNode(class_probs=probs)

    parent_gini = _weighted_gini(indices, y, weights, num_classes)
    n_features = len(X[0])
    feat_subset = rng.sample(range(n_features), min(max_features, n_features))

    best_gain = 1e-6
    best_feat: Optional[int] = None
    best_thresh = 0.0

    for f_idx in feat_subset:
        vals = sorted({X[i][f_idx] for i in indices})
        if len(vals) < 2:
            continue
        step = max(1, len(vals) // 12)
        for pos in range(step, len(vals), step):
            thresh = 0.5 * (vals[pos - 1] + vals[pos])
            left_idx = [i for i in indices if X[i][f_idx] <= thresh]
            right_idx = [i for i in indices if X[i][f_idx] > thresh]
            if not left_idx or not right_idx:
                continue
            w_l = sum(weights[y[i]] for i in left_idx)
            w_r = sum(weights[y[i]] for i in right_idx)
            gain = parent_gini - (
                (w_l / tot_w) * _weighted_gini(left_idx, y, weights, num_classes)
                + (w_r / tot_w) * _weighted_gini(right_idx, y, weights, num_classes)
            )
            if gain > best_gain:
                best_gain = gain
                best_feat = f_idx
                best_thresh = thresh

    if best_feat is None:
        return _CARTNode(class_probs=probs)

    left_idx = [i for i in indices if X[i][best_feat] <= best_thresh]
    right_idx = [i for i in indices if X[i][best_feat] > best_thresh]
    return _CARTNode(
        feature_idx=best_feat,
        threshold=best_thresh,
        left=_fit_cart_node(X, y, weights, left_idx, num_classes, depth + 1, max_depth, rng, max_features),
        right=_fit_cart_node(X, y, weights, right_idx, num_classes, depth + 1, max_depth, rng, max_features),
        class_probs=probs,
    )


@dataclass
class RandomForestCANClassifier:
    """Baseline Random Forest classifier with class weighting."""

    n_estimators: int = 20
    max_depth: int = 5
    random_seed: int = 42

    feature_names: list[str] = field(default_factory=list)
    active_classes: list[str] = field(default_factory=list)
    trees: list[_CARTNode] = field(default_factory=list)
    fitted: bool = False

    def fit(
        self,
        X: list[list[float]],
        labels: list[AttackCategory],
        feature_names: list[str],
    ) -> "RandomForestCANClassifier":
        if not X:
            raise ValueError("Empty training matrix")
        rng = random.Random(self.random_seed)
        present_cats = [c for c in CLASS_ORDER if c in set(labels)]
        self.active_classes = [c.value for c in present_cats]
        cat_to_idx = {c: i for i, c in enumerate(present_cats)}
        y = [cat_to_idx[c] for c in labels]
        num_classes = len(present_cats)
        weights = _compute_class_weights(y, num_classes)
        self.feature_names = list(feature_names)
        max_feat = max(1, int(math.sqrt(len(feature_names))))

        self.trees = []
        n = len(X)
        for _ in range(self.n_estimators):
            sample_idx = [rng.randrange(n) for _ in range(n)]
            self.trees.append(
                _fit_cart_node(
                    X, y, weights, sample_idx, num_classes, 0, self.max_depth, rng, max_feat
                )
            )
        self.fitted = True
        return self

    def predict_one(self, x: list[float]) -> SupervisedPrediction:
        if not self.fitted:
            raise RuntimeError("RandomForestCANClassifier must be fitted first")
        num_classes = len(self.active_classes)
        avg_probs = [0.0] * num_classes
        for tree in self.trees:
            p = tree.predict_probs(x)
            for k in range(num_classes):
                avg_probs[k] += p[k] / len(self.trees)

        prob_dict = {cat.value: 0.0 for cat in CLASS_ORDER}
        for cls_name, p in zip(self.active_classes, avg_probs):
            prob_dict[cls_name] = p

        ranked = sorted(zip(self.active_classes, avg_probs), key=lambda item: item[1], reverse=True)
        top_prob = ranked[0][1]
        second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        return SupervisedPrediction(
            predicted_category=AttackCategory(ranked[0][0]),
            probabilities=prob_dict,
            confidence=top_prob,
            margin=top_prob - second_prob,
            logits=[math.log(max(p, 1e-6)) for p in avg_probs],
        )

    def predict(self, X: list[list[float]]) -> list[SupervisedPrediction]:
        return [self.predict_one(x) for x in X]
