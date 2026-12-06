"""Non-destructive HCRL Car-Hacking Dataset inspection engine.

Inspects raw dataset files line-by-line to verify format, columns, timestamps,
DLC integrity, missing bytes, duplicates, malformed records, and class counts
before preprocessing or feature extraction.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Optional

from src.data.loader import HCRLDatasetLoader, infer_capture_category
from src.data.schema import (
    DataOrigin,
    DatasetInspectionReport,
    FileInspectionSummary,
)


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class DatasetInspector:
    """Audits raw CAN capture files without modifying original files."""

    def __init__(self, loader: Optional[HCRLDatasetLoader] = None) -> None:
        self.loader = loader or HCRLDatasetLoader()

    def inspect_file(
        self,
        file_path: Path,
        base_dir: Optional[Path] = None,
        max_rows: Optional[int] = None,
        sample_malformed_limit: int = 10,
    ) -> FileInspectionSummary:
        """Profile a single raw dataset file and detect data-quality issues."""
        fmt = self.loader.sniff_format(file_path)
        capture_cat = infer_capture_category(file_path.name)
        capture_id = file_path.stem
        rel_path = (
            str(file_path.relative_to(base_dir))
            if base_dir is not None and file_path.is_relative_to(base_dir)
            else file_path.name
        )

        col_counts: Counter[str] = Counter()
        dlc_counts: Counter[str] = Counter()
        flag_counts: Counter[str] = Counter()
        cat_counts: Counter[str] = Counter()
        unique_ids: set[int] = set()

        seen_raw_lines: set[str] = set()
        seen_frame_keys: set[tuple[float, int, int, str]] = set()

        total_lines = 0
        parsed_frames = 0
        malformed_count = 0
        duplicate_exact_count = 0
        duplicate_frame_key_count = 0
        non_monotonic_count = 0
        missing_byte_total = 0
        dlc_mismatch_count = 0

        ts_min: Optional[float] = None
        ts_max: Optional[float] = None
        prev_ts: Optional[float] = None
        sample_malformed: list[dict[str, object]] = []
        warnings: list[str] = []

        with file_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                total_lines += 1

                if fmt.has_header and line_num == 1:
                    continue

                if stripped in seen_raw_lines:
                    duplicate_exact_count += 1
                else:
                    seen_raw_lines.add(stripped)

                outcome = self.loader.parse_line(
                    raw_line=stripped,
                    line_number=line_num,
                    record_index=parsed_frames,
                    fmt=fmt,
                    capture_id=capture_id,
                    capture_category=capture_cat,
                    source_file=file_path.name,
                    data_origin=DataOrigin.REAL_HCRL,
                    is_synthetic=False,
                )

                if outcome.column_count > 0:
                    col_counts[str(outcome.column_count)] += 1

                if outcome.malformed is not None:
                    malformed_count += 1
                    if len(sample_malformed) < sample_malformed_limit:
                        sample_malformed.append(
                            {
                                "line_number": outcome.malformed.line_number,
                                "reason": outcome.malformed.reason,
                                "raw_line": outcome.malformed.raw_line,
                            }
                        )
                    continue

                frame = outcome.frame
                if frame is None:
                    continue

                parsed_frames += 1
                unique_ids.add(frame.can_id_int)
                dlc_counts[str(frame.dlc)] += 1
                flag_counts[frame.flag.value] += 1
                cat_counts[frame.attack_category.value] += 1

                missing_byte_total += outcome.missing_byte_count
                if outcome.dlc_mismatch:
                    dlc_mismatch_count += 1

                frame_key = (frame.timestamp, frame.can_id_int, frame.dlc, frame.payload_hex)
                if frame_key in seen_frame_keys:
                    duplicate_frame_key_count += 1
                else:
                    seen_frame_keys.add(frame_key)

                if prev_ts is not None and frame.timestamp < prev_ts:
                    non_monotonic_count += 1
                prev_ts = frame.timestamp

                ts_min = frame.timestamp if ts_min is None else min(ts_min, frame.timestamp)
                ts_max = frame.timestamp if ts_max is None else max(ts_max, frame.timestamp)

                if max_rows is not None and parsed_frames >= max_rows:
                    break

        if len(col_counts) > 1:
            warnings.append(
                f"Heterogeneous column counts detected ({dict(col_counts)}), "
                "typical of HCRL variable-DLC rows."
            )
        if non_monotonic_count > 0:
            warnings.append(
                f"Detected {non_monotonic_count} non-monotonic timestamps; "
                "chronological sorting within capture_id required before windowing."
            )
        if malformed_count > 0:
            warnings.append(f"Quarantined {malformed_count} malformed lines during inspection.")
        if missing_byte_total > 0:
            warnings.append(
                f"Observed {missing_byte_total} missing payload bytes relative to declared DLC."
            )

        duration = (ts_max - ts_min) if (ts_min is not None and ts_max is not None) else None

        return FileInspectionSummary(
            file_name=file_path.name,
            relative_path=rel_path,
            file_size_bytes=file_path.stat().st_size,
            sha256=_sha256_file(file_path),
            detected_format=fmt.source_format,
            delimiter=fmt.delimiter,
            has_header=fmt.has_header,
            inferred_capture_category=capture_cat,
            total_lines=total_lines,
            parsed_frames=parsed_frames,
            malformed_count=malformed_count,
            duplicate_exact_count=duplicate_exact_count,
            duplicate_frame_key_count=duplicate_frame_key_count,
            non_monotonic_timestamp_count=non_monotonic_count,
            missing_byte_count=missing_byte_total,
            dlc_mismatch_count=dlc_mismatch_count,
            timestamp_min=ts_min,
            timestamp_max=ts_max,
            duration_seconds=round(duration, 6) if duration is not None else None,
            unique_can_ids=len(unique_ids),
            column_count_distribution=dict(sorted(col_counts.items())),
            dlc_distribution=dict(sorted(dlc_counts.items())),
            flag_distribution=dict(sorted(flag_counts.items())),
            category_distribution=dict(sorted(cat_counts.items())),
            sample_malformed=sample_malformed,
            warnings=warnings,
        )

    def inspect_directory(
        self,
        raw_dir: Path,
        max_rows_per_file: Optional[int] = None,
    ) -> DatasetInspectionReport:
        """Scan `raw_dir` recursively for `.csv` and `.txt` CAN capture files."""
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        if not raw_dir.exists():
            return DatasetInspectionReport(
                inspected_at_utc=timestamp_utc,
                raw_directory=str(raw_dir),
                files_found=0,
                dataset_available=False,
                notes=[
                    f"Raw dataset directory '{raw_dir}' does not exist.",
                    "Download the official HCRL Car-Hacking Dataset from "
                    "https://ocslab.hksecurity.net/Dataset/CAN-intrusion-dataset "
                    "and place files inside datasets/raw/.",
                ],
            )

        candidate_files = sorted(
            p
            for p in raw_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in HCRLDatasetLoader.SUPPORTED_EXTENSIONS
        )

        if not candidate_files:
            return DatasetInspectionReport(
                inspected_at_utc=timestamp_utc,
                raw_directory=str(raw_dir),
                files_found=0,
                dataset_available=False,
                notes=[
                    f"No .csv or .txt capture files found inside '{raw_dir}'.",
                    "Download the official HCRL Car-Hacking Dataset from "
                    "https://ocslab.hksecurity.net/Dataset/CAN-intrusion-dataset "
                    "and place DoS_dataset.csv, Fuzzy_dataset.csv, gear_dataset.csv, "
                    "RPM_dataset.csv, and normal_run_data.txt in datasets/raw/.",
                ],
            )

        summaries = [
            self.inspect_file(path, base_dir=raw_dir, max_rows=max_rows_per_file)
            for path in candidate_files
        ]
        return DatasetInspectionReport(
            inspected_at_utc=timestamp_utc,
            raw_directory=str(raw_dir),
            files_found=len(summaries),
            dataset_available=True,
            files=summaries,
            notes=[
                "Original raw files inspected in read-only mode and preserved untouched.",
            ],
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="EV-CAN Sentinel Phase 1 non-destructive HCRL dataset inspector"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("datasets/raw"),
        help="Path to raw HCRL dataset directory (default: datasets/raw)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/phase1_dataset_inspection.json"),
        help="Output JSON inspection report path",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional maximum rows to inspect per file",
    )
    args = parser.parse_args()

    inspector = DatasetInspector()
    report = inspector.inspect_directory(args.raw_dir, max_rows_per_file=args.max_rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
