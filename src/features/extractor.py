"""Causal CAN Bus feature extraction shared identically by training and inference.

Extracts frame-level, temporal, and sequence-level features strictly from past and
current frames within each `capture_id`—never peeking at future frames and never
including metadata (`source_file`, `capture_id`) or ground-truth labels as features.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Iterable, Optional

from src.data.schema import AttackCategory, CanonicalCANFrame
from src.preprocessing.pipeline import CANWindow

FRAME_FEATURE_NAMES: tuple[str, ...] = (
    "dominant_can_id_int",
    "unique_can_id_count",
    "dlc_mean",
    "payload_byte_mean",
    "payload_byte_std",
    "payload_unique_bytes_mean",
    "payload_entropy_mean",
    "zero_byte_ratio",
)

TEMPORAL_FEATURE_NAMES: tuple[str, ...] = (
    "iat_mean_ms",
    "iat_std_ms",
    "iat_min_ms",
    "message_rate_hz",
    "dominant_id_freq_ratio",
    "burst_count_10ms",
    "iat_cv",
)

SEQUENCE_FEATURE_NAMES: tuple[str, ...] = (
    "id_transition_rate",
    "max_consecutive_dup_id",
    "payload_change_rate",
    "can_id_entropy",
    "high_priority_id_ratio",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "frame": FRAME_FEATURE_NAMES,
    "temporal": TEMPORAL_FEATURE_NAMES,
    "sequence": SEQUENCE_FEATURE_NAMES,
    "all": FRAME_FEATURE_NAMES + TEMPORAL_FEATURE_NAMES + SEQUENCE_FEATURE_NAMES,
}

ALL_FEATURE_NAMES: tuple[str, ...] = FEATURE_GROUPS["all"]

# Safety guard against label/metadata leakage
FORBIDDEN_FEATURE_NAMES: frozenset[str] = frozenset(
    {
        "source_file",
        "capture_id",
        "flag",
        "attack_category",
        "is_attack",
        "data_origin",
        "is_synthetic",
    }
)


@dataclass(frozen=True, slots=True)
class WindowFeatureVector:
    """Extracted feature vector paired with immutable metadata/labels for audit."""

    window_id: str
    capture_id: str
    start_timestamp: float
    end_timestamp: float
    dominant_can_id_hex: str
    features: dict[str, float]
    label_category: AttackCategory
    is_attack: bool
    is_synthetic: bool

    def to_ordered_list(self, feature_names: Iterable[str]) -> list[float]:
        return [float(self.features[name]) for name in feature_names]


def _shannon_entropy_from_counts(counts: Iterable[int], total: int) -> float:
    if total <= 0:
        return 0.0
    entropy = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            entropy -= p * math.log2(p)
    return entropy


def _frame_payload_stats(frame: CanonicalCANFrame) -> tuple[float, float, int, float, int]:
    """Compute per-frame payload mean, std, unique byte count, entropy, zero count."""
    valid_bytes = [
        b for b in frame.payload_bytes[: max(0, min(frame.dlc, 8))] if b is not None
    ]
    if not valid_bytes:
        return 0.0, 0.0, 0, 0.0, 0

    n = len(valid_bytes)
    mean_val = sum(valid_bytes) / n
    var_val = sum((b - mean_val) ** 2 for b in valid_bytes) / n
    std_val = math.sqrt(var_val)
    counts = Counter(valid_bytes)
    entropy = _shannon_entropy_from_counts(counts.values(), n)
    zero_count = counts.get(0, 0)
    return mean_val, std_val, len(counts), entropy, zero_count


class CausalFeatureExtractor:
    """Stateless, deterministic feature extractor shared across train/eval/serve."""

    def __init__(self, feature_names: Optional[tuple[str, ...]] = None) -> None:
        selected = feature_names or ALL_FEATURE_NAMES
        overlap = set(selected).intersection(FORBIDDEN_FEATURE_NAMES)
        if overlap:
            raise ValueError(f"Leakage detected: forbidden feature names {overlap}")
        self.feature_names = selected

    def extract_window(self, window: CANWindow) -> WindowFeatureVector:
        """Compute causal features solely from frames inside `window`."""
        frames = window.frames
        n = len(frames)
        if n == 0:
            raise ValueError(f"Cannot extract features from empty window {window.window_id}")

        id_counts: Counter[int] = Counter()
        dlc_sum = 0.0
        byte_means: list[float] = []
        byte_stds: list[float] = []
        byte_uniques: list[int] = []
        byte_entropies: list[float] = []
        total_valid_bytes = 0
        total_zero_bytes = 0

        iats_ms: list[float] = []
        burst_count_10ms = 0
        transitions = 0
        max_consec_dup = 1
        current_consec_dup = 1
        high_priority_count = 0

        last_payload_by_id: dict[int, tuple[Optional[int], ...]] = {}
        payload_change_ratios: list[float] = []

        prev_frame: Optional[CanonicalCANFrame] = None
        for idx, frame in enumerate(frames):
            id_counts[frame.can_id_int] += 1
            dlc_sum += frame.dlc
            if frame.can_id_int <= 0x0FF:
                high_priority_count += 1

            p_mean, p_std, p_uniq, p_ent, p_zero = _frame_payload_stats(frame)
            byte_means.append(p_mean)
            byte_stds.append(p_std)
            byte_uniques.append(p_uniq)
            byte_entropies.append(p_ent)
            valid_len = sum(1 for b in frame.payload_bytes[: frame.dlc] if b is not None)
            total_valid_bytes += valid_len
            total_zero_bytes += p_zero

            if prev_frame is not None:
                dt_ms = max(0.0, (frame.timestamp - prev_frame.timestamp) * 1000.0)
                iats_ms.append(dt_ms)
                if dt_ms <= 10.0:
                    burst_count_10ms += 1

                if frame.can_id_int != prev_frame.can_id_int:
                    transitions += 1
                    current_consec_dup = 1
                else:
                    current_consec_dup += 1
                    if current_consec_dup > max_consec_dup:
                        max_consec_dup = current_consec_dup

            if frame.can_id_int in last_payload_by_id:
                prev_bytes = last_payload_by_id[frame.can_id_int]
                changed = sum(
                    1 for a, b in zip(prev_bytes, frame.payload_bytes) if a != b
                )
                payload_change_ratios.append(changed / 8.0)
            last_payload_by_id[frame.can_id_int] = frame.payload_bytes

            prev_frame = frame

        dom_id_int, dom_id_count = id_counts.most_common(1)[0]
        duration_sec = max(1e-6, frames[-1].timestamp - frames[0].timestamp)

        if iats_ms:
            iat_mean = sum(iats_ms) / len(iats_ms)
            iat_var = sum((x - iat_mean) ** 2 for x in iats_ms) / len(iats_ms)
            iat_std = math.sqrt(iat_var)
            iat_min = min(iats_ms)
            iat_cv = iat_std / max(iat_mean, 1e-6)
        else:
            iat_mean = 0.0
            iat_std = 0.0
            iat_min = 0.0
            iat_cv = 0.0

        all_features: dict[str, float] = {
            "dominant_can_id_int": float(dom_id_int),
            "unique_can_id_count": float(len(id_counts)),
            "dlc_mean": dlc_sum / n,
            "payload_byte_mean": sum(byte_means) / n,
            "payload_byte_std": sum(byte_stds) / n,
            "payload_unique_bytes_mean": sum(byte_uniques) / n,
            "payload_entropy_mean": sum(byte_entropies) / n,
            "zero_byte_ratio": (
                total_zero_bytes / total_valid_bytes if total_valid_bytes > 0 else 0.0
            ),
            "iat_mean_ms": iat_mean,
            "iat_std_ms": iat_std,
            "iat_min_ms": iat_min,
            "message_rate_hz": n / duration_sec if n > 1 else 0.0,
            "dominant_id_freq_ratio": dom_id_count / n,
            "burst_count_10ms": float(burst_count_10ms),
            "iat_cv": iat_cv,
            "id_transition_rate": transitions / max(1, n - 1),
            "max_consecutive_dup_id": float(max_consec_dup),
            "payload_change_rate": (
                sum(payload_change_ratios) / len(payload_change_ratios)
                if payload_change_ratios
                else 0.0
            ),
            "can_id_entropy": _shannon_entropy_from_counts(id_counts.values(), n),
            "high_priority_id_ratio": high_priority_count / n,
        }

        filtered = {name: all_features[name] for name in self.feature_names}
        return WindowFeatureVector(
            window_id=window.window_id,
            capture_id=window.capture_id,
            start_timestamp=window.start_timestamp,
            end_timestamp=window.end_timestamp,
            dominant_can_id_hex=window.dominant_can_id_hex,
            features=filtered,
            label_category=window.label_category,
            is_attack=window.is_attack,
            is_synthetic=window.is_synthetic,
        )

    def extract_batch(self, windows: list[CANWindow]) -> list[WindowFeatureVector]:
        """Extract features deterministically for a list of CAN windows."""
        return [self.extract_window(w) for w in windows]
