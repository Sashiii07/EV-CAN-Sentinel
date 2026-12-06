"""Phase 7 model evaluation metrics and experimental benchmark suite."""

from src.evaluation.metrics import (
    EvaluationReport,
    compute_binary_roc_pr,
    evaluate_multiclass_and_binary,
)
from src.evaluation.benchmarks import run_full_benchmark_suite

__all__ = [
    "EvaluationReport",
    "compute_binary_roc_pr",
    "evaluate_multiclass_and_binary",
    "run_full_benchmark_suite",
]
