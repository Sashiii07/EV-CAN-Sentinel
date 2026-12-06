"""Unified HCRL Car-Hacking Dataset loader and parser.

Supports all real HCRL raw formats without modifying source files:
1. HCRL Attack CSVs without header (variable column counts when DLC < 8,
   or fixed 12-column padded rows): Timestamp, CAN_ID, DLC, D0..Dn, Flag(R/T)
2. HCRL Attack-free CSVs without header: Timestamp, CAN_ID, DLC, D0..Dn
3. HCRL normal_run_data.txt: 'Timestamp: <ts> ID: <hex> ... DLC: <int> <bytes>'
4. Headered CSV variants & EV-CAN Sentinel canonical CSVs

Also provides an explicitly tagged `SyntheticFixtureGenerator` strictly for
unit testing when offline HCRL dataset files are unavailable.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from src.data.schema import (
    CANONICAL_CSV_COLUMNS,
    AttackCategory,
    CanonicalCANFrame,
    DataOrigin,
    MalformedRecord,
    SourceFormat,
    TrafficFlag,
)

# Regex for HCRL normal_run_data.txt lines, e.g.:
# Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2
_NORMAL_TXT_PATTERN = re.compile(
    r"Timestamp:\s*([+-]?\d+(?:\.\d+)?)\s+"
    r"ID:\s*([0-9a-fA-F]+)\s+"
    r"(?:[0-9a-fA-F]+\s+)?"
    r"DLC:\s*(\d+)"
    r"(?:\s+(.*))?$"
)

_HEX_ID_PATTERN = re.compile(r"^(?:0x)?([0-9a-fA-F]{1,8})$")
_HEX_BYTE_PATTERN = re.compile(r"^(?:0x)?([0-9a-fA-F]{1,2})$")


@dataclass(frozen=True, slots=True)
class FormatDetectionResult:
    """Result of sniffing a raw CAN capture file."""

    source_format: SourceFormat
    delimiter: str
    has_header: bool
    header_columns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ParsedFrameOutcome:
    """Single-line parse outcome carrying validation diagnostics."""

    frame: Optional[CanonicalCANFrame] = None
    malformed: Optional[MalformedRecord] = None
    column_count: int = 0
    missing_byte_count: int = 0
    dlc_mismatch: bool = False


def infer_capture_category(
    file_name: str,
    override_category: Optional[AttackCategory] = None,
) -> AttackCategory:
    """Infer capture-level attack category from metadata or filename.

    Used strictly for ground-truth label mapping—never exposed as a feature.
    """
    if override_category is not None:
        return override_category

    lowered = file_name.lower()
    if "dos" in lowered:
        return AttackCategory.DOS
    if "fuzzy" in lowered:
        return AttackCategory.FUZZY
    if "gear" in lowered:
        return AttackCategory.GEAR_SPOOFING
    if "rpm" in lowered:
        return AttackCategory.RPM_SPOOFING
    if "normal" in lowered or "attack_free" in lowered or "attack-free" in lowered:
        return AttackCategory.NORMAL
    return AttackCategory.UNKNOWN


def _normalize_can_id(raw_id: str) -> tuple[str, int]:
    cleaned = raw_id.strip()
    match = _HEX_ID_PATTERN.match(cleaned)
    if not match:
        raise ValueError(f"Invalid hexadecimal CAN ID: {raw_id!r}")
    hex_part = match.group(1).upper()
    can_int = int(hex_part, 16)
    if can_int < 0 or can_int > 0x1FFFFFFF:
        raise ValueError(f"CAN ID out of 29-bit range: {raw_id!r}")
    width = 4 if can_int <= 0xFFFF else 8
    return hex_part.zfill(width), can_int


def _parse_hex_byte(token: str) -> int:
    cleaned = token.strip()
    match = _HEX_BYTE_PATTERN.match(cleaned)
    if not match:
        raise ValueError(f"Invalid payload hex byte: {token!r}")
    val = int(match.group(1), 16)
    if val < 0 or val > 255:
        raise ValueError(f"Byte out of 0..255 range: {token!r}")
    return val


def _parse_timestamp(raw_ts: str) -> float:
    ts = float(raw_ts.strip())
    if not math.isfinite(ts) or ts < 0.0:
        raise ValueError(f"Invalid non-finite or negative timestamp: {raw_ts!r}")
    return ts


def _parse_dlc(raw_dlc: str) -> int:
    dlc_str = raw_dlc.strip()
    if not re.fullmatch(r"\d+", dlc_str):
        raise ValueError(f"Invalid DLC value: {raw_dlc!r}")
    dlc = int(dlc_str)
    if dlc < 0 or dlc > 8:
        raise ValueError(f"DLC out of range [0, 8]: {dlc}")
    return dlc


def _resolve_label(
    flag: TrafficFlag,
    capture_category: AttackCategory,
    explicit_category: Optional[AttackCategory] = None,
) -> tuple[AttackCategory, bool]:
    if explicit_category is not None:
        return explicit_category, explicit_category != AttackCategory.NORMAL

    if flag == TrafficFlag.REGULAR:
        return AttackCategory.NORMAL, False
    if flag == TrafficFlag.INJECTED:
        cat = (
            capture_category
            if capture_category not in (AttackCategory.NORMAL, AttackCategory.UNKNOWN)
            else AttackCategory.UNKNOWN
        )
        return cat, True
    # Unspecified flag (e.g., normal_run_data.txt / Attack_free_dataset.csv)
    if capture_category == AttackCategory.NORMAL:
        return AttackCategory.NORMAL, False
    if capture_category == AttackCategory.UNKNOWN:
        return AttackCategory.UNKNOWN, False
    return capture_category, True


class HCRLDatasetLoader:
    """Unified, non-destructive parser and loader for HCRL Car-Hacking files."""

    SUPPORTED_EXTENSIONS = {".csv", ".txt"}

    def sniff_format(self, file_path: Path, sample_lines: int = 40) -> FormatDetectionResult:
        """Detect layout, delimiter, and header presence from file contents."""
        non_empty: list[str] = []
        with file_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    non_empty.append(stripped)
                    if len(non_empty) >= sample_lines:
                        break

        if not non_empty:
            return FormatDetectionResult(SourceFormat.UNKNOWN, ",", False, ())

        first = non_empty[0]
        if _NORMAL_TXT_PATTERN.match(first):
            return FormatDetectionResult(SourceFormat.HCRL_NORMAL_TEXT, "whitespace", False, ())

        delimiter = "\t" if "\t" in first and "," not in first else ","
        first_cells = next(csv.reader([first], delimiter=delimiter))
        lowered_cells = tuple(c.strip().lower() for c in first_cells)

        header_keywords = {
            "timestamp",
            "time",
            "can_id",
            "canid",
            "arbitration_id",
            "id",
            "dlc",
            "flag",
            "attack_category",
        }
        has_header = any(cell in header_keywords for cell in lowered_cells)
        if has_header:
            if set(CANONICAL_CSV_COLUMNS).issubset(set(lowered_cells)):
                return FormatDetectionResult(
                    SourceFormat.CANONICAL_CSV, delimiter, True, lowered_cells
                )
            return FormatDetectionResult(
                SourceFormat.HCRL_ATTACK_CSV_HEADER, delimiter, True, lowered_cells
            )

        # Inspect remaining sample lines to check for trailing R/T flag
        has_flag = False
        for sample in non_empty[:20]:
            cells = [c.strip() for c in next(csv.reader([sample], delimiter=delimiter))]
            if len(cells) >= 4 and cells[-1].upper() in {"R", "T"}:
                has_flag = True
                break

        if has_flag:
            return FormatDetectionResult(
                SourceFormat.HCRL_ATTACK_CSV_NO_HEADER, delimiter, False, ()
            )
        return FormatDetectionResult(SourceFormat.HCRL_ATTACK_FREE_CSV, delimiter, False, ())

    def parse_line(
        self,
        raw_line: str,
        line_number: int,
        record_index: int,
        fmt: FormatDetectionResult,
        capture_id: str,
        capture_category: AttackCategory,
        source_file: str,
        data_origin: DataOrigin,
        is_synthetic: bool = False,
    ) -> ParsedFrameOutcome:
        """Parse a single non-empty, non-header raw line into CanonicalCANFrame."""
        stripped = raw_line.strip()
        if not stripped:
            return ParsedFrameOutcome(
                malformed=MalformedRecord(line_number, raw_line, "Empty line")
            )

        try:
            if fmt.source_format == SourceFormat.HCRL_NORMAL_TEXT:
                return self._parse_normal_text_line(
                    stripped=stripped,
                    line_number=line_number,
                    record_index=record_index,
                    capture_id=capture_id,
                    capture_category=capture_category,
                    source_file=source_file,
                    data_origin=data_origin,
                    is_synthetic=is_synthetic,
                )

            row = next(csv.reader(io.StringIO(stripped), delimiter=fmt.delimiter))
            row = [cell.strip() for cell in row]

            if fmt.source_format == SourceFormat.CANONICAL_CSV:
                return self._parse_canonical_csv_row(
                    row=row,
                    header=fmt.header_columns,
                    line_number=line_number,
                    record_index=record_index,
                    capture_id=capture_id,
                    source_file=source_file,
                    data_origin=data_origin,
                    is_synthetic=is_synthetic,
                )

            if fmt.source_format == SourceFormat.HCRL_ATTACK_CSV_HEADER:
                return self._parse_headered_csv_row(
                    row=row,
                    header=fmt.header_columns,
                    line_number=line_number,
                    record_index=record_index,
                    capture_id=capture_id,
                    capture_category=capture_category,
                    source_file=source_file,
                    data_origin=data_origin,
                    is_synthetic=is_synthetic,
                )

            return self._parse_hcrl_positional_csv_row(
                row=row,
                expect_flag=(fmt.source_format == SourceFormat.HCRL_ATTACK_CSV_NO_HEADER),
                line_number=line_number,
                record_index=record_index,
                capture_id=capture_id,
                capture_category=capture_category,
                source_file=source_file,
                data_origin=data_origin,
                is_synthetic=is_synthetic,
            )
        except Exception as exc:  # noqa: BLE001 - intentional row-level quarantine
            return ParsedFrameOutcome(
                malformed=MalformedRecord(
                    line_number=line_number,
                    raw_line=stripped[:240],
                    reason=str(exc),
                ),
                column_count=0,
            )

    def _build_payload(
        self, byte_tokens: list[str], dlc: int
    ) -> tuple[tuple[Optional[int], ...], str, int, bool]:
        non_empty_tokens = [t for t in byte_tokens if t != ""]
        dlc_mismatch = len(non_empty_tokens) != dlc
        missing_count = max(0, dlc - len(non_empty_tokens))

        parsed_bytes: list[Optional[int]] = [None] * 8
        hex_parts: list[str] = []
        limit = min(dlc, 8)
        for idx in range(limit):
            if idx < len(non_empty_tokens):
                bval = _parse_hex_byte(non_empty_tokens[idx])
                parsed_bytes[idx] = bval
                hex_parts.append(f"{bval:02X}")
            else:
                parsed_bytes[idx] = None

        return tuple(parsed_bytes), "".join(hex_parts), missing_count, dlc_mismatch

    def _parse_normal_text_line(
        self,
        stripped: str,
        line_number: int,
        record_index: int,
        capture_id: str,
        capture_category: AttackCategory,
        source_file: str,
        data_origin: DataOrigin,
        is_synthetic: bool,
    ) -> ParsedFrameOutcome:
        match = _NORMAL_TXT_PATTERN.match(stripped)
        if not match:
            raise ValueError("Line does not match HCRL normal_run_data text pattern")

        ts = _parse_timestamp(match.group(1))
        can_hex, can_int = _normalize_can_id(match.group(2))
        dlc = _parse_dlc(match.group(3))
        raw_bytes_str = (match.group(4) or "").strip()
        byte_tokens = raw_bytes_str.split() if raw_bytes_str else []

        payload_tuple, payload_hex, missing_count, dlc_mismatch = self._build_payload(
            byte_tokens, dlc
        )
        cat, is_attack = _resolve_label(TrafficFlag.REGULAR, capture_category)

        frame = CanonicalCANFrame(
            capture_id=capture_id,
            record_index=record_index,
            timestamp=ts,
            can_id_hex=can_hex,
            can_id_int=can_int,
            dlc=dlc,
            payload_bytes=payload_tuple,
            payload_hex=payload_hex,
            flag=TrafficFlag.REGULAR,
            attack_category=cat,
            is_attack=is_attack,
            source_file=source_file,
            data_origin=data_origin,
            is_synthetic=is_synthetic,
        )
        return ParsedFrameOutcome(
            frame=frame,
            column_count=3 + len(byte_tokens),
            missing_byte_count=missing_count,
            dlc_mismatch=dlc_mismatch,
        )

    def _parse_hcrl_positional_csv_row(
        self,
        row: list[str],
        expect_flag: bool,
        line_number: int,
        record_index: int,
        capture_id: str,
        capture_category: AttackCategory,
        source_file: str,
        data_origin: DataOrigin,
        is_synthetic: bool,
    ) -> ParsedFrameOutcome:
        if len(row) < 3:
            raise ValueError(f"Too few columns ({len(row)}); expected at least 3")

        ts = _parse_timestamp(row[0])
        can_hex, can_int = _normalize_can_id(row[1])
        dlc = _parse_dlc(row[2])

        flag = TrafficFlag.UNSPECIFIED
        data_slice = row[3:]
        if row[-1].upper() in {"R", "T"} and len(row) >= 4:
            flag = TrafficFlag(row[-1].upper())
            data_slice = row[3:-1]
        elif expect_flag:
            raise ValueError(f"Expected trailing Flag ('R' or 'T'), got {row[-1]!r}")

        payload_tuple, payload_hex, missing_count, dlc_mismatch = self._build_payload(
            data_slice, dlc
        )
        cat, is_attack = _resolve_label(flag, capture_category)

        frame = CanonicalCANFrame(
            capture_id=capture_id,
            record_index=record_index,
            timestamp=ts,
            can_id_hex=can_hex,
            can_id_int=can_int,
            dlc=dlc,
            payload_bytes=payload_tuple,
            payload_hex=payload_hex,
            flag=flag,
            attack_category=cat,
            is_attack=is_attack,
            source_file=source_file,
            data_origin=data_origin,
            is_synthetic=is_synthetic,
        )
        return ParsedFrameOutcome(
            frame=frame,
            column_count=len(row),
            missing_byte_count=missing_count,
            dlc_mismatch=dlc_mismatch,
        )

    def _parse_headered_csv_row(
        self,
        row: list[str],
        header: tuple[str, ...],
        line_number: int,
        record_index: int,
        capture_id: str,
        capture_category: AttackCategory,
        source_file: str,
        data_origin: DataOrigin,
        is_synthetic: bool,
    ) -> ParsedFrameOutcome:
        if len(row) < 3:
            raise ValueError(f"Headered row has too few columns ({len(row)})")

        mapping = {col: (row[i] if i < len(row) else "") for i, col in enumerate(header)}
        raw_ts = mapping.get("timestamp") or mapping.get("time") or ""
        raw_id = (
            mapping.get("can_id")
            or mapping.get("canid")
            or mapping.get("arbitration_id")
            or mapping.get("id")
            or ""
        )
        raw_dlc = mapping.get("dlc") or ""

        ts = _parse_timestamp(raw_ts)
        can_hex, can_int = _normalize_can_id(raw_id)
        dlc = _parse_dlc(raw_dlc)

        byte_tokens: list[str] = []
        for idx in range(8):
            key = next(
                (k for k in (f"d{idx}", f"data{idx}", f"data[{idx}]", f"byte{idx}") if k in mapping),
                None,
            )
            if key is not None and mapping[key] != "":
                byte_tokens.append(mapping[key])

        if not byte_tokens:
            payload_col = mapping.get("payload") or mapping.get("data") or mapping.get("data_field")
            if payload_col:
                cleaned_hex = re.sub(r"[\s:-]+", "", payload_col.strip())
                byte_tokens = [cleaned_hex[i : i + 2] for i in range(0, len(cleaned_hex), 2)]

        raw_flag = (mapping.get("flag") or "").upper()
        flag = TrafficFlag(raw_flag) if raw_flag in {"R", "T"} else TrafficFlag.UNSPECIFIED

        explicit_cat: Optional[AttackCategory] = None
        raw_label = (mapping.get("attack_category") or mapping.get("label") or "").strip().lower()
        if raw_label:
            label_map = {
                "normal": AttackCategory.NORMAL,
                "benign": AttackCategory.NORMAL,
                "r": AttackCategory.NORMAL,
                "0": AttackCategory.NORMAL,
                "dos": AttackCategory.DOS,
                "fuzzy": AttackCategory.FUZZY,
                "gear": AttackCategory.GEAR_SPOOFING,
                "gear spoofing": AttackCategory.GEAR_SPOOFING,
                "rpm": AttackCategory.RPM_SPOOFING,
                "rpm spoofing": AttackCategory.RPM_SPOOFING,
            }
            explicit_cat = label_map.get(raw_label)

        payload_tuple, payload_hex, missing_count, dlc_mismatch = self._build_payload(
            byte_tokens, dlc
        )
        cat, is_attack = _resolve_label(flag, capture_category, explicit_category=explicit_cat)

        frame = CanonicalCANFrame(
            capture_id=capture_id,
            record_index=record_index,
            timestamp=ts,
            can_id_hex=can_hex,
            can_id_int=can_int,
            dlc=dlc,
            payload_bytes=payload_tuple,
            payload_hex=payload_hex,
            flag=flag,
            attack_category=cat,
            is_attack=is_attack,
            source_file=source_file,
            data_origin=data_origin,
            is_synthetic=is_synthetic,
        )
        return ParsedFrameOutcome(
            frame=frame,
            column_count=len(row),
            missing_byte_count=missing_count,
            dlc_mismatch=dlc_mismatch,
        )

    def _parse_canonical_csv_row(
        self,
        row: list[str],
        header: tuple[str, ...],
        line_number: int,
        record_index: int,
        capture_id: str,
        source_file: str,
        data_origin: DataOrigin,
        is_synthetic: bool,
    ) -> ParsedFrameOutcome:
        mapping = {col: (row[i] if i < len(row) else "") for i, col in enumerate(header)}
        ts = _parse_timestamp(mapping["timestamp"])
        can_hex, can_int = _normalize_can_id(mapping["can_id_hex"])
        dlc = _parse_dlc(mapping["dlc"])

        parsed_bytes: list[Optional[int]] = []
        hex_parts: list[str] = []
        missing_count = 0
        for idx in range(8):
            val_str = mapping.get(f"d{idx}", "").strip()
            if val_str == "":
                parsed_bytes.append(None)
                if idx < dlc:
                    missing_count += 1
            else:
                bval = int(val_str)
                if bval < 0 or bval > 255:
                    raise ValueError(f"Canonical byte d{idx} out of range: {bval}")
                parsed_bytes.append(bval)
                if idx < dlc:
                    hex_parts.append(f"{bval:02X}")

        flag_str = mapping.get("flag", "U").upper()
        flag = TrafficFlag(flag_str) if flag_str in {"R", "T", "U"} else TrafficFlag.UNSPECIFIED
        cat = AttackCategory(mapping["attack_category"])
        is_attack = mapping.get("is_attack", "0") in {"1", "True", "true"}
        origin = DataOrigin(mapping.get("data_origin", data_origin.value))
        synth = mapping.get("is_synthetic", "0") in {"1", "True", "true"} or is_synthetic

        frame = CanonicalCANFrame(
            capture_id=mapping.get("capture_id") or capture_id,
            record_index=int(mapping.get("record_index") or record_index),
            timestamp=ts,
            can_id_hex=can_hex,
            can_id_int=can_int,
            dlc=dlc,
            payload_bytes=tuple(parsed_bytes),
            payload_hex="".join(hex_parts),
            flag=flag,
            attack_category=cat,
            is_attack=is_attack,
            source_file=mapping.get("source_file") or source_file,
            data_origin=origin,
            is_synthetic=synth,
        )
        return ParsedFrameOutcome(
            frame=frame,
            column_count=len(row),
            missing_byte_count=missing_count,
            dlc_mismatch=missing_count > 0,
        )

    def iter_frames(
        self,
        file_path: Path,
        capture_id: Optional[str] = None,
        override_category: Optional[AttackCategory] = None,
        data_origin: DataOrigin = DataOrigin.REAL_HCRL,
        is_synthetic: bool = False,
        max_rows: Optional[int] = None,
        malformed_out: Optional[list[MalformedRecord]] = None,
    ) -> Iterator[CanonicalCANFrame]:
        """Stream canonical frames chronologically from a single raw file."""
        fmt = self.sniff_format(file_path)
        resolved_capture_id = capture_id or file_path.stem
        capture_cat = infer_capture_category(file_path.name, override_category)
        emitted = 0

        with file_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_num, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                if fmt.has_header and line_num == 1:
                    continue
                outcome = self.parse_line(
                    raw_line=line,
                    line_number=line_num,
                    record_index=emitted,
                    fmt=fmt,
                    capture_id=resolved_capture_id,
                    capture_category=capture_cat,
                    source_file=file_path.name,
                    data_origin=data_origin,
                    is_synthetic=is_synthetic,
                )
                if outcome.malformed is not None:
                    if malformed_out is not None:
                        malformed_out.append(outcome.malformed)
                    continue
                if outcome.frame is not None:
                    yield outcome.frame
                    emitted += 1
                    if max_rows is not None and emitted >= max_rows:
                        break

    def load_file(
        self,
        file_path: Path,
        capture_id: Optional[str] = None,
        override_category: Optional[AttackCategory] = None,
        data_origin: DataOrigin = DataOrigin.REAL_HCRL,
        is_synthetic: bool = False,
        max_rows: Optional[int] = None,
    ) -> tuple[list[CanonicalCANFrame], list[MalformedRecord]]:
        """Load frames and malformed audit records from a single raw file."""
        malformed: list[MalformedRecord] = []
        frames = list(
            self.iter_frames(
                file_path=file_path,
                capture_id=capture_id,
                override_category=override_category,
                data_origin=data_origin,
                is_synthetic=is_synthetic,
                max_rows=max_rows,
                malformed_out=malformed,
            )
        )
        return frames, malformed

    def export_canonical_csv(
        self, frames: list[CanonicalCANFrame], output_path: Path
    ) -> Path:
        """Write canonical frames to a processed CSV without altering raw inputs."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CANONICAL_CSV_COLUMNS)
            writer.writeheader()
            for frame in frames:
                writer.writerow(frame.to_flat_dict())
        return output_path


class SyntheticFixtureGenerator:
    """Explicitly tagged synthetic CAN fixtures for unit testing ONLY.

    Every record generated by this class sets `is_synthetic=True` and
    `data_origin=DataOrigin.SYNTHETIC_TEST_FIXTURE`. Synthetic fixtures must
    NEVER be reported as experimental HCRL benchmark results.
    """

    @staticmethod
    def write_hcrl_format_fixture_files(target_dir: Path) -> dict[str, Path]:
        """Create minimal HCRL-formatted fixture files for parser verification."""
        target_dir.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {}

        # 1. DoS_dataset.csv: no header, includes DLC=8 and DLC=2 variable-width rows
        dos_path = target_dir / "DoS_dataset.csv"
        dos_lines = [
            "1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,R",
            "1478198376.389650,0000,8,00,00,00,00,00,00,00,00,T",
            "1478198376.390100,018f,2,1a,2b,R",
            "1478198376.390500,0000,8,00,00,00,00,00,00,00,00,T",
        ]
        dos_path.write_text("\n".join(dos_lines) + "\n", encoding="utf-8")
        files["dos"] = dos_path

        # 2. normal_run_data.txt: HCRL space-delimited attack-free format
        normal_path = target_dir / "normal_run_data.txt"
        normal_lines = [
            "Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2",
            "Timestamp: 1479121434.851040        ID: 02c0    000    DLC: 8    14 00 00 00 00 00 00 00",
            "Timestamp: 1479121434.852110        ID: 043f    000    DLC: 8    00 40 60 ff 7e a3 08 00",
        ]
        normal_path.write_text("\n".join(normal_lines) + "\n", encoding="utf-8")
        files["normal"] = normal_path

        return files
