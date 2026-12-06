"""Unsupervised CAN anomaly detectors & Avatefipour et al. (2019) research baseline.

Implements:
1. Isolation Forest (Liu, Ting & Zhou 2008) trained exclusively on Normal traffic.
2. One-Class SVM (Random-Fourier-Feature RBF boundary) comparison baseline.
3. Avatefipour et al. (2019) Reproduced Baseline: CAN-ID occurrence frequency
   modeling with Bat Algorithm hyperparameter tuning for Modified One-Class SVM
   (IEEE Access, 2019, DOI: 10.1109/ACCESS.2019.2937576).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import random
from typing import Any, Optional

from src.preprocessing.pipeline import CANWindow


@dataclass(frozen=True, slots=True)
class UnsupervisedPrediction:
    """Anomaly detection output for a single CAN window."""

    anomaly_score: float
    is_anomaly: bool
    threshold: float
    top_deviating_features: list[tuple[str, float]] = field(default_factory=list)


def _harmonic_c(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


@dataclass
class _IsolationTreeNode:
    size: int
    split_feature: Optional[int] = None
    split_value: float = 0.0
    left: Optional["_IsolationTreeNode"] = None
    right: Optional["_IsolationTreeNode"] = None

    def path_length(self, x: list[float], depth: int = 0) -> float:
        if self.split_feature is None or self.left is None or self.right is None:
            return float(depth) + _harmonic_c(self.size)
        if x[self.split_feature] < self.split_value:
            return self.left.path_length(x, depth + 1)
        return self.right.path_length(x, depth + 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "s": self.size,
            "f": self.split_feature,
            "v": self.split_value,
            "l": self.left.to_dict() if self.left else None,
            "r": self.right.to_dict() if self.right else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "_IsolationTreeNode":
        return cls(
            size=int(data["s"]),
            split_feature=data["f"],
            split_value=float(data["v"]),
            left=cls.from_dict(data["l"]) if data["l"] else None,
            right=cls.from_dict(data["r"]) if data["r"] else None,
        )


def _build_itree(
    X: list[list[float]],
    indices: list[int],
    depth: int,
    max_depth: int,
    rng: random.Random,
) -> _IsolationTreeNode:
    n = len(indices)
    if depth >= max_depth or n <= 1:
        return _IsolationTreeNode(size=n)

    n_features = len(X[0])
    candidate_features = list(range(n_features))
    rng.shuffle(candidate_features)

    for f_idx in candidate_features:
        vals = [X[i][f_idx] for i in indices]
        lo, hi = min(vals), max(vals)
        if hi <= lo + 1e-12:
            continue
        split_val = rng.uniform(lo, hi)
        left_idx = [i for i in indices if X[i][f_idx] < split_val]
        right_idx = [i for i in indices if X[i][f_idx] >= split_val]
        if not left_idx or not right_idx:
            continue
        return _IsolationTreeNode(
            size=n,
            split_feature=f_idx,
            split_value=split_val,
            left=_build_itree(X, left_idx, depth + 1, max_depth, rng),
            right=_build_itree(X, right_idx, depth + 1, max_depth, rng),
        )

    return _IsolationTreeNode(size=n)


@dataclass
class IsolationForestCANDetector:
    """Primary unsupervised anomaly detector trained on normal CAN traffic."""

    n_estimators: int = 48
    max_samples: int = 128
    contamination: float = 0.05
    random_seed: int = 42

    feature_names: list[str] = field(default_factory=list)
    trees: list[_IsolationTreeNode] = field(default_factory=list)
    sample_size_: int = 128
    threshold_: float = 0.58
    normal_means_: list[float] = field(default_factory=list)
    normal_stds_: list[float] = field(default_factory=list)
    fitted: bool = False

    def fit(
        self,
        X_normal: list[list[float]],
        feature_names: list[str],
        X_val_normal: Optional[list[list[float]]] = None,
    ) -> "IsolationForestCANDetector":
        if not X_normal:
            raise ValueError("Isolation Forest requires normal training samples")

        rng = random.Random(self.random_seed)
        self.feature_names = list(feature_names)
        n = len(X_normal)
        d = len(feature_names)
        self.sample_size_ = min(self.max_samples, n)
        max_depth = max(1, int(math.ceil(math.log2(max(2, self.sample_size_)))))

        self.trees = []
        for _ in range(self.n_estimators):
            subset = (
                rng.sample(range(n), self.sample_size_)
                if n > self.sample_size_
                else list(range(n))
            )
            self.trees.append(_build_itree(X_normal, subset, 0, max_depth, rng))

        # Store normal feature statistics for anomaly feature deviation diagnosis
        self.normal_means_ = [sum(row[j] for row in X_normal) / n for j in range(d)]
        self.normal_stds_ = []
        for j in range(d):
            var = sum((row[j] - self.normal_means_[j]) ** 2 for row in X_normal) / max(1, n)
            self.normal_stds_.append(max(1e-6, math.sqrt(var)))

        self.fitted = True

        # Calibrate anomaly threshold on validation normal traffic (or train normal)
        calib_X = X_val_normal if X_val_normal else X_normal
        self.calibrate_threshold(calib_X, target_fpr=self.contamination)
        return self

    def score_one(self, x: list[float]) -> float:
        if not self.fitted:
            raise RuntimeError("IsolationForestCANDetector must be fitted first")
        c_n = max(1e-6, _harmonic_c(self.sample_size_))
        avg_path = sum(tree.path_length(x) for tree in self.trees) / len(self.trees)
        return float(2.0 ** (-avg_path / c_n))

    def calibrate_threshold(
        self, X_val_normal: list[list[float]], target_fpr: float = 0.05
    ) -> float:
        if not X_val_normal:
            return self.threshold_
        scores = sorted(self.score_one(row) for row in X_val_normal)
        idx = min(len(scores) - 1, max(0, int((1.0 - target_fpr) * len(scores)) - 1))
        self.threshold_ = min(0.95, max(0.45, scores[idx] + 1e-4))
        return self.threshold_

    def predict_one(self, x: list[float]) -> UnsupervisedPrediction:
        score = self.score_one(x)
        z_devs = [
            (self.feature_names[j], abs(x[j] - self.normal_means_[j]) / self.normal_stds_[j])
            for j in range(len(self.feature_names))
        ]
        top_devs = sorted(z_devs, key=lambda item: item[1], reverse=True)[:5]
        return UnsupervisedPrediction(
            anomaly_score=score,
            is_anomaly=score >= self.threshold_,
            threshold=self.threshold_,
            top_deviating_features=top_devs,
        )

    def predict(self, X: list[list[float]]) -> list[UnsupervisedPrediction]:
        return [self.predict_one(x) for x in X]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "contamination": self.contamination,
            "random_seed": self.random_seed,
            "feature_names": self.feature_names,
            "trees": [t.to_dict() for t in self.trees],
            "sample_size_": self.sample_size_,
            "threshold_": self.threshold_,
            "normal_means_": self.normal_means_,
            "normal_stds_": self.normal_stds_,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "IsolationForestCANDetector":
        obj = cls(
            n_estimators=int(payload["n_estimators"]),
            max_samples=int(payload["max_samples"]),
            contamination=float(payload["contamination"]),
            random_seed=int(payload["random_seed"]),
        )
        obj.feature_names = list(payload["feature_names"])
        obj.trees = [_IsolationTreeNode.from_dict(t) for t in payload["trees"]]
        obj.sample_size_ = int(payload["sample_size_"])
        obj.threshold_ = float(payload["threshold_"])
        obj.normal_means_ = [float(v) for v in payload["normal_means_"]]
        obj.normal_stds_ = [float(v) for v in payload["normal_stds_"]]
        obj.fitted = bool(payload["fitted"])
        return obj


@dataclass
class OneClassSVMCANDetector:
    """Classical RBF One-Class SVM comparison baseline via Random Fourier Features."""

    nu: float = 0.05
    gamma: float = 0.25
    n_rff_components: int = 48
    n_iters: int = 160
    random_seed: int = 42

    weights_: list[float] = field(default_factory=list)
    rho_: float = 0.0
    threshold_: float = 0.5
    rff_matrix_: list[list[float]] = field(default_factory=list)
    rff_offsets_: list[float] = field(default_factory=list)
    fitted: bool = False

    def _rff_map(self, x: list[float]) -> list[float]:
        scale = math.sqrt(2.0 / self.n_rff_components)
        out: list[float] = []
        for row, b in zip(self.rff_matrix_, self.rff_offsets_):
            dot = sum(w * xi for w, xi in zip(row, x))
            out.append(scale * math.cos(dot + b))
        return out

    def fit(
        self,
        X_normal: list[list[float]],
        X_val_normal: Optional[list[list[float]]] = None,
    ) -> "OneClassSVMCANDetector":
        if not X_normal:
            raise ValueError("OneClassSVM requires normal training data")
        rng = random.Random(self.random_seed)
        d = len(X_normal[0])
        sigma = math.sqrt(2.0 * self.gamma)

        self.rff_matrix_ = [
            [rng.gauss(0.0, sigma) for _ in range(d)] for _ in range(self.n_rff_components)
        ]
        self.rff_offsets_ = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(self.n_rff_components)]

        Z = [self._rff_map(x) for x in X_normal]
        w = [0.0] * self.n_rff_components
        rho = 0.0
        n = len(Z)

        for step in range(1, self.n_iters + 1):
            lr = 0.15 / math.sqrt(step)
            grad_w = list(w)
            grad_rho = -1.0
            for zi in Z:
                margin = sum(wj * zj for wj, zj in zip(w, zi)) - rho
                if margin < 0.0:
                    inv_nu_n = 1.0 / max(1e-6, self.nu * n)
                    for j in range(self.n_rff_components):
                        grad_w[j] -= inv_nu_n * zi[j]
                    grad_rho += inv_nu_n
            for j in range(self.n_rff_components):
                w[j] -= lr * grad_w[j]
            rho -= lr * grad_rho

        self.weights_ = w
        self.rho_ = rho
        self.fitted = True

        calib = X_val_normal if X_val_normal else X_normal
        scores = sorted(self.score_one(x) for x in calib)
        idx = min(len(scores) - 1, max(0, int((1.0 - self.nu) * len(scores)) - 1))
        self.threshold_ = scores[idx] + 1e-4
        return self

    def score_one(self, x: list[float]) -> float:
        if not self.fitted:
            raise RuntimeError("OneClassSVMCANDetector must be fitted first")
        z = self._rff_map(x)
        decision = sum(wj * zj for wj, zj in zip(self.weights_, z)) - self.rho_
        # Convert signed distance to [0, 1] anomaly score (higher => more anomalous)
        return 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, decision * 4.0))))

    def predict_one(self, x: list[float]) -> UnsupervisedPrediction:
        score = self.score_one(x)
        return UnsupervisedPrediction(
            anomaly_score=score,
            is_anomaly=score >= self.threshold_,
            threshold=self.threshold_,
        )

    def predict(self, X: list[list[float]]) -> list[UnsupervisedPrediction]:
        return [self.predict_one(x) for x in X]


@dataclass
class Avatefipour2019Baseline:
    """Reproduced Research Baseline (Avatefipour et al., IEEE Access 2019).

    Reference: "An Intelligent Secured Framework for Cyberattack Detection in
    Electric Vehicles' CAN Bus Using Machine Learning" (DOI: 10.1109/ACCESS.2019.2937576).

    Models normal CAN message-ID occurrence frequency vectors across windows and
    optimizes (nu, gamma) via a Bat Algorithm metaheuristic on validation data.
    Results from this class are clearly flagged as a reproduced baseline on the
    current dataset rather than claiming identical numbers to the original paper.
    """

    top_id_vocab_size: int = 24
    n_bats: int = 8
    n_bat_iters: int = 10
    random_seed: int = 42

    id_vocab: list[str] = field(default_factory=list)
    best_nu: float = 0.05
    best_gamma: float = 0.25
    ocsvm: Optional[OneClassSVMCANDetector] = None
    is_reproduced_baseline: bool = True
    fitted: bool = False

    def _window_to_id_freq_vector(self, window: CANWindow) -> list[float]:
        n = max(1, len(window.frames))
        counts = Counter(f.can_id_hex for f in window.frames)
        vec = [counts.get(cid, 0) / n for cid in self.id_vocab]
        known_sum = sum(counts.get(cid, 0) for cid in self.id_vocab)
        unseen_ratio = (len(window.frames) - known_sum) / n
        vec.append(unseen_ratio)
        return vec

    def fit(
        self,
        normal_train_windows: list[CANWindow],
        val_windows: Optional[list[CANWindow]] = None,
    ) -> "Avatefipour2019Baseline":
        if not normal_train_windows:
            raise ValueError("Avatefipour2019Baseline requires normal training windows")

        id_totals: Counter[str] = Counter()
        for win in normal_train_windows:
            for f in win.frames:
                id_totals[f.can_id_hex] += 1
        self.id_vocab = [cid for cid, _ in id_totals.most_common(self.top_id_vocab_size)]

        X_train = [self._window_to_id_freq_vector(w) for w in normal_train_windows]
        val_set = val_windows if val_windows else normal_train_windows
        X_val = [self._window_to_id_freq_vector(w) for w in val_set]
        y_val = [1 if w.is_attack else 0 for w in val_set]
        has_both = (0 in y_val) and (1 in y_val)

        rng = random.Random(self.random_seed)
        # Bat Algorithm optimization over (nu, gamma)
        bats = [
            [rng.uniform(0.02, 0.20), rng.uniform(0.05, 1.5)] for _ in range(self.n_bats)
        ]
        velocities = [[0.0, 0.0] for _ in range(self.n_bats)]
        best_params = list(bats[0])
        best_fitness = -1.0

        def evaluate_candidate(nu_val: float, gamma_val: float) -> tuple[float, OneClassSVMCANDetector]:
            cand = OneClassSVMCANDetector(
                nu=nu_val, gamma=gamma_val, n_rff_components=32, n_iters=90, random_seed=self.random_seed
            )
            val_normals = [x for x, yv in zip(X_val, y_val) if yv == 0] or X_train
            cand.fit(X_train, X_val_normal=val_normals)
            if has_both:
                tp = fp = fn = tn = 0
                for x, yv in zip(X_val, y_val):
                    pred_atk = 1 if cand.predict_one(x).is_anomaly else 0
                    if pred_atk == 1 and yv == 1:
                        tp += 1
                    elif pred_atk == 1 and yv == 0:
                        fp += 1
                    elif pred_atk == 0 and yv == 1:
                        fn += 1
                    else:
                        tn += 1
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, tp + fn)
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                return f1, cand
            # Normal-only validation fallback: minimize normal false positive rate while keeping compact boundary
            fpr = sum(1 for x in X_val if cand.predict_one(x).is_anomaly) / max(1, len(X_val))
            return 1.0 - fpr, cand

        best_model: Optional[OneClassSVMCANDetector] = None
        for b_idx, (nu_c, gam_c) in enumerate(bats):
            fit_score, mod = evaluate_candidate(nu_c, gam_c)
            if fit_score > best_fitness:
                best_fitness = fit_score
                best_params = [nu_c, gam_c]
                best_model = mod

        for _it in range(self.n_bat_iters):
            for b_idx in range(self.n_bats):
                freq = rng.uniform(0.0, 2.0)
                for dim, (lo, hi) in enumerate(((0.02, 0.25), (0.05, 2.0))):
                    velocities[b_idx][dim] += (bats[b_idx][dim] - best_params[dim]) * freq
                    bats[b_idx][dim] = min(hi, max(lo, bats[b_idx][dim] - 0.3 * velocities[b_idx][dim]))
                if rng.random() > 0.5:
                    bats[b_idx][0] = min(0.25, max(0.02, best_params[0] + rng.gauss(0.0, 0.02)))
                    bats[b_idx][1] = min(2.0, max(0.05, best_params[1] + rng.gauss(0.0, 0.1)))
                fit_score, mod = evaluate_candidate(bats[b_idx][0], bats[b_idx][1])
                if fit_score > best_fitness:
                    best_fitness = fit_score
                    best_params = list(bats[b_idx])
                    best_model = mod

        self.best_nu, self.best_gamma = best_params[0], best_params[1]
        self.ocsvm = best_model
        self.fitted = True
        return self

    def predict_window(self, window: CANWindow) -> UnsupervisedPrediction:
        if not self.fitted or self.ocsvm is None:
            raise RuntimeError("Avatefipour2019Baseline must be fitted first")
        vec = self._window_to_id_freq_vector(window)
        return self.ocsvm.predict_one(vec)

    def predict_windows(self, windows: list[CANWindow]) -> list[UnsupervisedPrediction]:
        return [self.predict_window(w) for w in windows]
