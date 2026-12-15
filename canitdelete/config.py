"""Frozen configuration for the deterministic Phase 1 analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


SCHEMA_VERSION = "eoa-phase1-v2"


@dataclass(frozen=True)
class Phase1Config:
    """Pre-registered settings that may not change after outcomes are read."""

    schema_version: str = SCHEMA_VERSION
    expected_common_tasks: int = 200
    expected_models: int = 1
    completed_status: str = "completed"
    material_language_min_tasks: int = 10
    material_language_min_assessability: float = 0.80
    comment_short_target_tokens: int = 8
    comment_similarity_threshold: float = 0.90
    comment_similarity_sensitivity_low: float = 0.85
    comment_similarity_sensitivity_high: float = 0.95
    comment_anchor_window_lines: int = 20
    deletion_context_lines: int = 3
    guard_context_lines: int = 8
    bootstrap_replicates: int = 5000
    bootstrap_seed: int = 20260718
    confidence_level: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
