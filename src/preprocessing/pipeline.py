"""Chronological CAN traffic preprocessing, leakage-free splitting, and sliding windows.

Design guarantees:
- Frames are sorted chronologically WITHIN each `capture_id` (never across captures).
- Sliding windows never cross `capture_id` boundaries.
- Train/validation/test splits use chronological non-overlapping capture blocks or
  separate captures so overlapping windows cannot leak across splits.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, Optional

from src.data.schema import AttackCategory, CanonicalCANFrame


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Configuration for chronological windowing and splitting."""

    window_size: int = 100
    step_size: int = 50
    window_mode: Literal["count", "time"] = "count"
    time_window_seconds: float = 0.5
    time_step_seconds: float = 0.25
    deduplicate_exact_timestamps: bool = False


@dataclass(frozen=True, slots=True)
class CANWindow:
    """A causal sequence of CAN frames belonging to a single capture."""

    window_id: str
    capture_id: str
    window_index: int
    frames: tuple[CanonicalCANFrame, ...]
    start_timestamp: float
    end_timestamp: float
    dominant_can_id_hex: str
    label_category: AttackCategory
    is_attack: bool
    attack_frame_count: int
    is_synthetic: bool


@dataclass(frozen=True, slots=True)
class CaptureSplit:
    """Leakage-free train, validation, and test frame/window partitions."""

    train: list[CanonicalCANFrame]
    val: list[CanonicalCANFrame]
    test: list[CanonicalCANFrame]
    split_strategy: str


def chronological_sort_frames(
    frames: list[CanonicalCANFrame],
    deduplicate_exact: bool = False,
) -> dict[str, list[CanonicalCANFrame]]:
    """Group frames by `capture_id` and sort stably by `(timestamp, record_index)`."""
    grouped: dict[str, list[CanonicalCANFrame]] = defaultdict(list)
    for frame in frames:
        grouped[frame.capture_id].append(frame)

    result: dict[str, list[CanonicalCANFrame]] = {}
    for capture_id, cap_frames in grouped.items():
        sorted_frames = sorted(cap_frames, key=lambda f: (f.timestamp, f.record_index))
        if deduplicate_exact:
            deduped: list[CanonicalCANFrame] = []
            seen: set[tuple[float, int, int, str]] = set()
            for f in sorted_frames:
                key = (f.timestamp, f.can_id_int, f.dlc, f.payload_hex)
                if key not in seen:
                    seen.add(key)
                    deduped.append(f)
            result[capture_id] = deduped
        else:
            result[capture_id] = sorted_frames
    return result


def _dominant_window_label(frames: tuple[CanonicalCANFrame, ...]) -> tuple[AttackCategory, bool, int]:
    """Resolve window ground-truth label without fabricating labels.

    If any frame in the window is marked as an attack (`is_attack=True`), the
    window is labeled with the most frequent attack category present.
    """
    attack_frames = [f for f in frames if f.is_attack]
    if not attack_frames:
        return AttackCategory.NORMAL, False, 0

    counts: dict[AttackCategory, int] = defaultdict(int)
    for f in attack_frames:
        counts[f.attack_category] += 1
    dominant = max(counts.items(), key=lambda item: item[1])[0]
    return dominant, True, len(attack_frames)


def _dominant_can_id(frames: tuple[CanonicalCANFrame, ...]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for f in frames:
        counts[f.can_id_hex] += 1
    return max(counts.items(), key=lambda item: item[1])[0]


def build_sliding_windows(
    frames: list[CanonicalCANFrame],
    config: Optional[PreprocessingConfig] = None,
) -> list[CANWindow]:
    """Construct causal sliding windows strictly within each capture boundary."""
    cfg = config or PreprocessingConfig()
    if cfg.window_size < 1:
        raise ValueError("window_size must be >= 1")
    if cfg.step_size < 1:
        raise ValueError("step_size must be >= 1")

    grouped = chronological_sort_frames(
        frames, deduplicate_exact=cfg.deduplicate_exact_timestamps
    )
    windows: list[CANWindow] = []

    for capture_id in sorted(grouped.keys()):
        cap_frames = grouped[capture_id]
        if not cap_frames:
            continue

        if cfg.window_mode == "count":
            n = len(cap_frames)
            if n < cfg.window_size:
                slice_tuple = tuple(cap_frames)
                label_cat, is_atk, atk_cnt = _dominant_window_label(slice_tuple)
                windows.append(
                    CANWindow(
                        window_id=f"{capture_id}__w0",
                        capture_id=capture_id,
                        window_index=0,
                        frames=slice_tuple,
                        start_timestamp=slice_tuple[0].timestamp,
                        end_timestamp=slice_tuple[-1].timestamp,
                        dominant_can_id_hex=_dominant_can_id(slice_tuple),
                        label_category=label_cat,
                        is_attack=is_atk,
                        attack_frame_count=atk_cnt,
                        is_synthetic=any(f.is_synthetic for f in slice_tuple),
                    )
                )
                continue

            win_idx = 0
            for start in range(0, n - cfg.window_size + 1, cfg.step_size):
                slice_tuple = tuple(cap_frames[start : start + cfg.window_size])
                label_cat, is_atk, atk_cnt = _dominant_window_label(slice_tuple)
                windows.append(
                    CANWindow(
                        window_id=f"{capture_id}__w{win_idx}",
                        capture_id=capture_id,
                        window_index=win_idx,
                        frames=slice_tuple,
                        start_timestamp=slice_tuple[0].timestamp,
                        end_timestamp=slice_tuple[-1].timestamp,
                        dominant_can_id_hex=_dominant_can_id(slice_tuple),
                        label_category=label_cat,
                        is_attack=is_atk,
                        attack_frame_count=atk_cnt,
                        is_synthetic=any(f.is_synthetic for f in slice_tuple),
                    )
                )
                win_idx += 1
        else:
            # Time-based sliding windows within capture_id
            t_start = cap_frames[0].timestamp
            t_max = cap_frames[-1].timestamp
            win_idx = 0
            left = 0
            n = len(cap_frames)
            while t_start <= t_max + 1e-9:
                t_end = t_start + cfg.time_window_seconds
                while left < n and cap_frames[left].timestamp < t_start:
                    left += 1
                right = left
                while right < n and cap_frames[right].timestamp <= t_end:
                    right += 1
                if right > left:
                    slice_tuple = tuple(cap_frames[left:right])
                    label_cat, is_atk, atk_cnt = _dominant_window_label(slice_tuple)
                    windows.append(
                        CANWindow(
                            window_id=f"{capture_id}__tw{win_idx}",
                            capture_id=capture_id,
                            window_index=win_idx,
                            frames=slice_tuple,
                            start_timestamp=slice_tuple[0].timestamp,
                            end_timestamp=slice_tuple[-1].timestamp,
                            dominant_can_id_hex=_dominant_can_id(slice_tuple),
                            label_category=label_cat,
                            is_attack=is_atk,
                            attack_frame_count=atk_cnt,
                            is_synthetic=any(f.is_synthetic for f in slice_tuple),
                        )
                    )
                    win_idx += 1
                t_start += cfg.time_step_seconds

    return windows


def split_by_capture_or_time(
    frames: list[CanonicalCANFrame],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    purge_gap_frames: int = 50,
) -> CaptureSplit:
    """Chronologically split each capture into contiguous Train / Val / Test blocks.

    Inserts an optional `purge_gap_frames` buffer at split boundaries to prevent
    overlapping window leakage between train, validation, and test partitions.
    """
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("Invalid split ratios; train + val must be < 1.0")

    grouped = chronological_sort_frames(frames)
    train: list[CanonicalCANFrame] = []
    val: list[CanonicalCANFrame] = []
    test: list[CanonicalCANFrame] = []

    for capture_id in sorted(grouped.keys()):
        cap = grouped[capture_id]
        n = len(cap)
        if n < 10:
            train.extend(cap)
            continue

        gap = min(purge_gap_frames, max(0, n // 30))
        train_end = int(n * train_ratio)
        val_start = min(n, train_end + gap)
        val_end = min(n, val_start + int(n * val_ratio))
        test_start = min(n, val_end + gap)

        train.extend(cap[:train_end])
        val.extend(cap[val_start:val_end])
        test.extend(cap[test_start:])

    return CaptureSplit(
        train=train,
        val=val,
        test=test,
        split_strategy=f"chronological_per_capture_purge_{purge_gap_frames}",
    )


def split_leave_one_attack_out(
    frames: list[CanonicalCANFrame],
    held_out_attack: AttackCategory,
    train_ratio: float = 0.7,
) -> CaptureSplit:
    """Hold out an entire attack category for unknown/unseen attack evaluation.

    All frames matching `held_out_attack` are placed strictly in `test` (along
    with a held-out chronological tail of Normal traffic) and excluded from `train`/`val`.
    """
    if held_out_attack in (AttackCategory.NORMAL, AttackCategory.UNKNOWN):
        raise ValueError("held_out_attack must be a specific attack category")

    grouped = chronological_sort_frames(frames)
    train: list[CanonicalCANFrame] = []
    val: list[CanonicalCANFrame] = []
    test: list[CanonicalCANFrame] = []

    for capture_id in sorted(grouped.keys()):
        cap = grouped[capture_id]
        held_out_present = any(f.attack_category == held_out_attack for f in cap)
        if held_out_present:
            for f in cap:
                if f.attack_category == held_out_attack:
                    test.append(f)
            continue

        n = len(cap)
        t_end = int(n * train_ratio)
        v_end = int(n * (train_ratio + (1.0 - train_ratio) * 0.5))
        train.extend(cap[:t_end])
        val.extend(cap[t_end:v_end])
        test.extend(cap[v_end:])

    return CaptureSplit(
        train=train,
        val=val,
        test=test,
        split_strategy=f"leave_one_attack_out:{held_out_attack.value}",
    )
