"""Controlled software-based CAN traffic replay module.

Replays recorded CAN captures in timestamp order without altering original
dataset timestamps or ground-truth labels. Explicitly tags all outputs as
offline software replay simulation—never genuine hardware bus monitoring.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterator

from src.data.schema import CanonicalCANFrame
from src.preprocessing.pipeline import chronological_sort_frames


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    """Parameters governing software-based incremental traffic replay."""

    playback_speed: float = 1.0
    max_frames: int = 500
    is_hardware_realtime: bool = False


@dataclass(frozen=True, slots=True)
class ReplayFrameEvent:
    """Single replayed frame preserving original timestamp metadata."""

    sequence_no: int
    capture_id: str
    original_timestamp: float
    simulated_delay_ms: float
    can_id_hex: str
    dlc: int
    payload_hex: str
    original_flag: str
    ground_truth_category: str
    is_attack_ground_truth: bool
    is_synthetic: bool
    monitoring_mode: str = "OFFLINE_SOFTWARE_REPLAY"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CANReplaySimulator:
    """Streams recorded CAN frames in chronological order for incremental IDS evaluation."""

    def stream_frames(
        self,
        frames: list[CanonicalCANFrame],
        config: ReplayConfig | None = None,
    ) -> Iterator[ReplayFrameEvent]:
        cfg = config or ReplayConfig()
        speed = max(0.1, cfg.playback_speed)
        grouped = chronological_sort_frames(frames)

        # Preserve capture-local timestamp ordering across selected captures
        ordered: list[CanonicalCANFrame] = []
        for cap_id in sorted(grouped.keys()):
            ordered.extend(grouped[cap_id])

        ordered = ordered[: cfg.max_frames]
        prev_ts: float | None = None
        for seq_idx, frame in enumerate(ordered):
            if prev_ts is not None and frame.timestamp >= prev_ts:
                delta_ms = ((frame.timestamp - prev_ts) * 1000.0) / speed
            else:
                delta_ms = 0.0
            prev_ts = frame.timestamp

            yield ReplayFrameEvent(
                sequence_no=seq_idx,
                capture_id=frame.capture_id,
                original_timestamp=frame.timestamp,
                simulated_delay_ms=round(min(delta_ms, 500.0), 3),
                can_id_hex=frame.can_id_hex,
                dlc=frame.dlc,
                payload_hex=frame.payload_hex,
                original_flag=frame.flag.value,
                ground_truth_category=frame.attack_category.value,
                is_attack_ground_truth=frame.is_attack,
                is_synthetic=frame.is_synthetic,
            )
