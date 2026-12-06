"""Unified canonical CAN Bus data schema and inspection report models.

Preserves original HCRL Car-Hacking Dataset metadata and provenance while
providing a consistent representation across heterogeneous raw file formats.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class AttackCategory(str, Enum):
    """Canonical traffic categories from the HCRL Car-Hacking Dataset."""

    NORMAL = "Normal"
    DOS = "DoS"
    FUZZY = "Fuzzy"
    GEAR_SPOOFING = "Gear spoofing"
    RPM_SPOOFING = "RPM spoofing"
    UNKNOWN = "Unknown"


class TrafficFlag(str, Enum):
    """Frame-level injection marker from HCRL attack captures."""

    REGULAR = "R"
    INJECTED = "T"
    UNSPECIFIED = "U"


class DataOrigin(str, Enum):
    """Strict provenance tag separating real captures from test fixtures."""

    REAL_HCRL = "REAL_HCRL"
    UPLOADED_CAPTURE = "UPLOADED_CAPTURE"
    SYNTHETIC_TEST_FIXTURE = "SYNTHETIC_TEST_FIXTURE"


class SourceFormat(str, Enum):
    """Detected raw file layout variants."""

    HCRL_ATTACK_CSV_NO_HEADER = "hcrl_attack_csv_no_header"
    HCRL_ATTACK_CSV_HEADER = "hcrl_attack_csv_header"
    HCRL_NORMAL_TEXT = "hcrl_normal_text"
    HCRL_ATTACK_FREE_CSV = "hcrl_attack_free_csv"
    CANONICAL_CSV = "canonical_csv"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CanonicalCANFrame:
    """Unified immutable representation of a single CAN Bus frame.

    Notes:
        - `source_file`, `capture_id`, and `attack_category` are metadata/labels
          and MUST NEVER be passed as predictive features to ML models.
        - `payload_bytes` always has length 8; unused bytes beyond `dlc` (or
          missing bytes in malformed payloads) are stored as `None`.
    """

    capture_id: str
    record_index: int
    timestamp: float
    can_id_hex: str
    can_id_int: int
    dlc: int
    payload_bytes: tuple[Optional[int], ...]
    payload_hex: str
    flag: TrafficFlag
    attack_category: AttackCategory
    is_attack: bool
    source_file: str
    data_origin: DataOrigin
    is_synthetic: bool = False

    def to_flat_dict(self) -> dict[str, Any]:
        """Serialize frame into a flat canonical dictionary for CSV/JSON export."""
        row: dict[str, Any] = {
            "capture_id": self.capture_id,
            "record_index": self.record_index,
            "timestamp": self.timestamp,
            "can_id_hex": self.can_id_hex,
            "can_id_int": self.can_id_int,
            "dlc": self.dlc,
        }
        for idx in range(8):
            byte_val = self.payload_bytes[idx] if idx < len(self.payload_bytes) else None
            row[f"d{idx}"] = byte_val if byte_val is not None else ""
        row.update(
            {
                "payload_hex": self.payload_hex,
                "flag": self.flag.value,
                "attack_category": self.attack_category.value,
                "is_attack": int(self.is_attack),
                "source_file": self.source_file,
                "data_origin": self.data_origin.value,
                "is_synthetic": int(self.is_synthetic),
            }
        )
        return row


CANONICAL_CSV_COLUMNS: tuple[str, ...] = (
    "capture_id",
    "record_index",
    "timestamp",
    "can_id_hex",
    "can_id_int",
    "dlc",
    "d0",
    "d1",
    "d2",
    "d3",
    "d4",
    "d5",
    "d6",
    "d7",
    "payload_hex",
    "flag",
    "attack_category",
    "is_attack",
    "source_file",
    "data_origin",
    "is_synthetic",
)


@dataclass(frozen=True, slots=True)
class MalformedRecord:
    """Audit record for a line that failed schema or format validation."""

    line_number: int
    raw_line: str
    reason: str


@dataclass(slots=True)
class FileInspectionSummary:
    """Non-destructive schema and data-quality profile for a single raw file."""

    file_name: str
    relative_path: str
    file_size_bytes: int
    sha256: str
    detected_format: SourceFormat
    delimiter: str
    has_header: bool
    inferred_capture_category: AttackCategory
    total_lines: int
    parsed_frames: int
    malformed_count: int
    duplicate_exact_count: int
    duplicate_frame_key_count: int
    non_monotonic_timestamp_count: int
    missing_byte_count: int
    dlc_mismatch_count: int
    timestamp_min: Optional[float]
    timestamp_max: Optional[float]
    duration_seconds: Optional[float]
    unique_can_ids: int
    column_count_distribution: dict[str, int] = field(default_factory=dict)
    dlc_distribution: dict[str, int] = field(default_factory=dict)
    flag_distribution: dict[str, int] = field(default_factory=dict)
    category_distribution: dict[str, int] = field(default_factory=dict)
    sample_malformed: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["detected_format"] = self.detected_format.value
        payload["inferred_capture_category"] = self.inferred_capture_category.value
        return payload


@dataclass(slots=True)
class DatasetInspectionReport:
    """Top-level report covering all files discovered in the raw dataset folder."""

    inspected_at_utc: str
    raw_directory: str
    files_found: int
    dataset_available: bool
    official_dataset_url: str = "https://ocslab.hksecurity.net/Dataset/CAN-intrusion-dataset"
    files: list[FileInspectionSummary] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "inspected_at_utc": self.inspected_at_utc,
            "raw_directory": self.raw_directory,
            "files_found": self.files_found,
            "dataset_available": self.dataset_available,
            "official_dataset_url": self.official_dataset_url,
            "files": [f.to_dict() for f in self.files],
            "notes": self.notes,
        }
