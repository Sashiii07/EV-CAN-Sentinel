"""Phase 1 unit tests for HCRL dataset inspection and unified schema loading."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from src.data.inspector import DatasetInspector
from src.data.loader import HCRLDatasetLoader, SyntheticFixtureGenerator
from src.data.schema import (
    CANONICAL_CSV_COLUMNS,
    AttackCategory,
    DataOrigin,
    SourceFormat,
    TrafficFlag,
)


class TestPhase1DataPipeline(unittest.TestCase):
    """Verifies non-destructive inspection, heterogeneous HCRL parsing, and provenance."""

    def test_empty_raw_directory_reports_unavailable_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            inspector = DatasetInspector()
            report = inspector.inspect_directory(Path(tmp_dir))
            self.assertFalse(report.dataset_available)
            self.assertEqual(report.files_found, 0)
            self.assertIn("ocslab.hksecurity.net", report.notes[1])

    def test_hcrl_variable_dlc_attack_csv_and_flag_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            csv_path = tmp_path / "RPM_dataset.csv"
            csv_path.write_text(
                "\n".join(
                    [
                        "1478191030.100000,0316,8,05,21,68,09,21,21,00,6f,R",
                        "1478191030.100500,0316,8,45,ff,00,00,00,00,00,00,T",
                        # Variable-width row when DLC=2 (only 6 columns total)
                        "1478191030.101000,018f,2,aa,bb,R",
                        # Malformed row (bad hex CAN ID)
                        "1478191030.102000,ZZZZ,8,00,00,00,00,00,00,00,00,R",
                        # Duplicate exact line
                        "1478191030.100500,0316,8,45,ff,00,00,00,00,00,00,T",
                        # Non-monotonic timestamp
                        "1478191029.999000,02c0,8,14,00,00,00,00,00,00,00,R",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            inspector = DatasetInspector()
            summary = inspector.inspect_file(csv_path, base_dir=tmp_path)
            self.assertEqual(summary.detected_format, SourceFormat.HCRL_ATTACK_CSV_NO_HEADER)
            self.assertFalse(summary.has_header)
            self.assertEqual(summary.inferred_capture_category, AttackCategory.RPM_SPOOFING)
            self.assertEqual(summary.parsed_frames, 5)
            self.assertEqual(summary.malformed_count, 1)
            self.assertEqual(summary.duplicate_exact_count, 1)
            self.assertEqual(summary.non_monotonic_timestamp_count, 2)
            self.assertEqual(summary.column_count_distribution, {"6": 1, "12": 4})

            loader = HCRLDatasetLoader()
            frames, malformed = loader.load_file(csv_path)
            self.assertEqual(len(frames), 5)
            self.assertEqual(len(malformed), 1)

            # Frame 0: Regular frame inside RPM capture -> Normal
            self.assertEqual(frames[0].flag, TrafficFlag.REGULAR)
            self.assertEqual(frames[0].attack_category, AttackCategory.NORMAL)
            self.assertFalse(frames[0].is_attack)

            # Frame 1: Injected frame inside RPM capture -> RPM spoofing
            self.assertEqual(frames[1].flag, TrafficFlag.INJECTED)
            self.assertEqual(frames[1].attack_category, AttackCategory.RPM_SPOOFING)
            self.assertTrue(frames[1].is_attack)

            # Frame 2: DLC=2 variable-width row -> unused bytes 2..7 are None
            self.assertEqual(frames[2].dlc, 2)
            self.assertEqual(frames[2].payload_bytes, (0xAA, 0xBB, None, None, None, None, None, None))
            self.assertEqual(frames[2].payload_hex, "AABB")

    def test_hcrl_normal_run_text_and_canonical_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            fixtures = SyntheticFixtureGenerator.write_hcrl_format_fixture_files(tmp_path)

            loader = HCRLDatasetLoader()
            normal_frames, malformed = loader.load_file(
                fixtures["normal"],
                data_origin=DataOrigin.SYNTHETIC_TEST_FIXTURE,
                is_synthetic=True,
            )
            self.assertEqual(len(malformed), 0)
            self.assertEqual(len(normal_frames), 3)
            self.assertEqual(normal_frames[0].can_id_hex, "0350")
            self.assertEqual(normal_frames[0].dlc, 8)
            self.assertEqual(normal_frames[0].attack_category, AttackCategory.NORMAL)
            self.assertTrue(normal_frames[0].is_synthetic)
            self.assertEqual(normal_frames[0].data_origin, DataOrigin.SYNTHETIC_TEST_FIXTURE)

            # Round-trip through canonical CSV export and reload
            out_csv = tmp_path / "canonical.csv"
            loader.export_canonical_csv(normal_frames, out_csv)
            with out_csv.open("r", encoding="utf-8") as handle:
                header = next(csv.reader(handle))
            self.assertEqual(tuple(header), CANONICAL_CSV_COLUMNS)

            reloaded, reload_bad = loader.load_file(out_csv)
            self.assertEqual(len(reload_bad), 0)
            self.assertEqual(len(reloaded), 3)
            self.assertEqual(reloaded[0].payload_hex, normal_frames[0].payload_hex)
            self.assertTrue(reloaded[0].is_synthetic)


if __name__ == "__main__":
    unittest.main()
