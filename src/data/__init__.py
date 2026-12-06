"""Phase 1 dataset schema, inspection, and unified HCRL CAN loader."""

from __future__ import annotations

from typing import Any

from src.data.schema import (
    AttackCategory,
    CanonicalCANFrame,
    DataOrigin,
    DatasetInspectionReport,
    FileInspectionSummary,
    MalformedRecord,
    SourceFormat,
    TrafficFlag,
)

__all__ = [
    "AttackCategory",
    "CanonicalCANFrame",
    "DataOrigin",
    "DatasetInspectionReport",
    "DatasetInspector",
    "FileInspectionSummary",
    "HCRLDatasetLoader",
    "MalformedRecord",
    "SourceFormat",
    "SyntheticFixtureGenerator",
    "TrafficFlag",
]


def __getattr__(name: str) -> Any:
    if name == "DatasetInspector":
        from src.data.inspector import DatasetInspector

        return DatasetInspector
    if name in {"HCRLDatasetLoader", "SyntheticFixtureGenerator"}:
        from src.data import loader

        return getattr(loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
