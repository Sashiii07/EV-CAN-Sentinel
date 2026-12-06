"""Scientific evaluation metrics: Confusion Matrix, Macro/Weighted F1, ROC-AUC, PR-AUC, Latency."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.models.supervised import CLASS_ORDER


@dataclass(frozen=True, slots=True)
class CurvePoint:
    x: float
    y: float
    threshold: float


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Measured model evaluation summary with zero fabricated numbers."""

    model_name: str
    sample_count: int
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    f1_weighted: float
    per_class_metrics: dict[str, dict[str, float]]
    fpr: float
    tpr: float
    roc_auc: float
    pr_auc: float
    confusion_matrix: list[list[int]]
    class_labels: list[str]
    avg_inference_ms: float
    detection_latency_ms: float
    roc_curve: list[dict[str, float]]
    pr_curve: list[dict[str, float]]
    is_synthetic_data: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _trapezoid_auc(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    area = 0.0
    for i in range(1, len(xs)):
        dx = xs[i] - xs[i - 1]
        area += 0.5 * dx * (ys[i] + ys[i - 1])
    return max(0.0, min(1.0, area))


def compute_binary_roc_pr(
    y_true_attack: list[int],
    scores: list[float],
    num_points: int = 25,
) -> tuple[float, float, list[dict[str, float]], list[dict[str, float]]]:
    """Compute ROC-AUC, PR-AUC, and sampled curve coordinates."""
    n = len(y_true_attack)
    pos_total = sum(y_true_attack)
    neg_total = n - pos_total
    if n == 0 or pos_total == 0 or neg_total == 0:
        return 0.5, 0.5, [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}], [
            {"recall": 0.0, "precision": 1.0},
            {"recall": 1.0, "precision": pos_total / max(1, n)},
        ]

    paired = sorted(zip(scores, y_true_attack), key=lambda item: item[0], reverse=True)
    thresholds = [paired[min(n - 1, int(i * (n - 1) / max(1, num_points - 1)))][0] for i in range(num_points)]
    thresholds = [max(scores) + 1e-6] + thresholds + [min(scores) - 1e-6]

    roc_pts: list[dict[str, float]] = []
    pr_pts: list[dict[str, float]] = []
    for thr in thresholds:
        tp = fp = 0
        for sc, yt in paired:
            if sc >= thr:
                if yt == 1:
                    tp += 1
                else:
                    fp += 1
        tpr = tp / pos_total
        fpr = fp / neg_total
        prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 1.0
        roc_pts.append({"fpr": round(fpr, 4), "tpr": round(tpr, 4)})
        pr_pts.append({"recall": round(tpr, 4), "precision": round(prec, 4)})

    roc_pts.sort(key=lambda p: (p["fpr"], p["tpr"]))
    pr_pts.sort(key=lambda p: (p["recall"], -p["precision"]))

    roc_auc = _trapezoid_auc([p["fpr"] for p in roc_pts], [p["tpr"] for p in roc_pts])
    pr_auc = _trapezoid_auc([p["recall"] for p in pr_pts], [p["precision"] for p in pr_pts])
    return round(roc_auc, 4), round(pr_auc, 4), roc_pts, pr_pts


def evaluate_multiclass_and_binary(
    model_name: str,
    y_true_labels: list[str],
    y_pred_labels: list[str],
    y_true_attack: list[int],
    y_pred_attack: list[int],
    attack_scores: list[float],
    avg_inference_ms: float,
    detection_latency_ms: float,
    is_synthetic_data: bool,
    notes: str = "",
) -> EvaluationReport:
    """Compute full multiclass + binary attack-vs-normal metrics."""
    labels = [c.value for c in CLASS_ORDER]
    extra = sorted(set(y_true_labels + y_pred_labels) - set(labels))
    all_labels = labels + extra
    idx_map = {lbl: i for i, lbl in enumerate(all_labels)}
    k = len(all_labels)
    cm = [[0 for _ in range(k)] for _ in range(k)]

    n = len(y_true_labels)
    correct = 0
    for yt, yp in zip(y_true_labels, y_pred_labels):
        cm[idx_map[yt]][idx_map[yp]] += 1
        if yt == yp:
            correct += 1

    per_class: dict[str, dict[str, float]] = {}
    macro_p: list[float] = []
    macro_r: list[float] = []
    macro_f1: list[float] = []
    weighted_f1_num = 0.0

    for c_idx, lbl in enumerate(all_labels):
        tp = cm[c_idx][c_idx]
        fp = sum(cm[r][c_idx] for r in range(k) if r != c_idx)
        fn = sum(cm[c_idx][c] for c in range(k) if c != c_idx)
        support = sum(cm[c_idx])
        if support == 0 and fp == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": float(support),
        }
        if support > 0:
            macro_p.append(prec)
            macro_r.append(rec)
            macro_f1.append(f1)
            weighted_f1_num += f1 * support

    tp_b = fp_b = tn_b = fn_b = 0
    for yt, yp in zip(y_true_attack, y_pred_attack):
        if yt == 1 and yp == 1:
            tp_b += 1
        elif yt == 0 and yp == 1:
            fp_b += 1
        elif yt == 0 and yp == 0:
            tn_b += 1
        else:
            fn_b += 1

    tpr = tp_b / max(1, tp_b + fn_b)
    fpr = fp_b / max(1, fp_b + tn_b)
    roc_auc, pr_auc, roc_curve, pr_curve = compute_binary_roc_pr(y_true_attack, attack_scores)

    return EvaluationReport(
        model_name=model_name,
        sample_count=n,
        accuracy=round(correct / max(1, n), 4),
        precision_macro=round(sum(macro_p) / max(1, len(macro_p)), 4),
        recall_macro=round(sum(macro_r) / max(1, len(macro_r)), 4),
        f1_macro=round(sum(macro_f1) / max(1, len(macro_f1)), 4),
        f1_weighted=round(weighted_f1_num / max(1, n), 4),
        per_class_metrics=per_class,
        fpr=round(fpr, 4),
        tpr=round(tpr, 4),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        confusion_matrix=cm,
        class_labels=all_labels,
        avg_inference_ms=round(avg_inference_ms, 4),
        detection_latency_ms=round(detection_latency_ms, 4),
        roc_curve=roc_curve,
        pr_curve=pr_curve,
        is_synthetic_data=is_synthetic_data,
        notes=notes,
    )
