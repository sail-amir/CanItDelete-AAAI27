"""Isolated configuration for the Phase 1 v3 parser-coverage rerun."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Phase1Config


SCHEMA_VERSION_V3 = "eoa-phase1-v3"


@dataclass(frozen=True)
class Phase1V3Config(Phase1Config):
    schema_version: str = SCHEMA_VERSION_V3
    exact_canonical_override: bool = True
    loose_canonical_override: bool = True
    unclosed_canonical_fence_recovery: bool = True
    flow_parser_fallback: bool = True
    legacy_python2_parser_fallback: bool = True
