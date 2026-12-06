"""End-to-end hybrid CAN intrusion detection orchestration service."""

from src.detection.pipeline_service import SentinelService, generate_offline_test_fixture_corpus

__all__ = ["SentinelService", "generate_offline_test_fixture_corpus"]
