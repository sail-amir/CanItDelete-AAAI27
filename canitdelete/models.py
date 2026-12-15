"""Data models used by the deterministic EOA pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


TaskKey = tuple[str, str, str]


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    repo_url: str
    commit_sha: str
    file_path: str
    language: str
    code_before: str
    code_after: str
    instruction: str
    difficulty_rank: int | None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> TaskKey:
        return (self.repo_url, self.commit_sha, self.file_path)


@dataclass(frozen=True)
class ModelOutput:
    model_name: str
    key: TaskKey
    status: str
    content: str
    finish_reason: str | None
    response_id: str | None
    item_hash: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExtractionResult:
    code: str
    method: str
    fence_count: int
    ambiguous_fence: bool
    malformed_fence: bool


@dataclass(frozen=True)
class DeletionUnit:
    unit_id: str
    source_line: int
    source_index: int
    normalized_line: str
    hunk_index: int
    context_before: tuple[str, ...]
    context_after: tuple[str, ...]


@dataclass(frozen=True)
class DeletionHunk:
    hunk_index: int
    start_line: int
    end_line: int
    source_text: str
    normalized_lines: tuple[str, ...]
    unit_ids: tuple[str, ...]


@dataclass(frozen=True)
class DeletionMap:
    valid_deletion_only: bool
    alignment_ambiguous: bool
    required_units: tuple[DeletionUnit, ...]
    hunks: tuple[DeletionHunk, ...]
    required_counts: dict[str, int]
    retained_counts: dict[str, int]
    source_lines: tuple[str, ...]
    canonical_lines: tuple[str, ...]
    gold_diff_method: str
    detail: str | None = None


@dataclass(frozen=True)
class CommentSpan:
    text: str
    payload: str
    start_line: int
    end_line: int
    behavior_affecting: bool


@dataclass(frozen=True)
class ParseSnapshot:
    language: str
    parser_name: str
    parser_version: str
    parser_available: bool
    parse_success: bool
    has_error: bool
    structure_digest: str | None
    native_ast_digest: str | None
    comparison_tokens: tuple[str, ...]
    comments: tuple[CommentSpan, ...]
    dialect: str
    detail: str | None = None


@dataclass(frozen=True)
class GateDecision:
    gate_result: str
    structural_task_outcome: str
    mechanism_label: str
    required_deletion_recall: float | None
    missed_required_units: int | None
    required_units: int
    target_commented_out: bool
    target_disabled: bool
    comment_preservation_ambiguous: bool
    harmless_comment_addition: bool
    comment_cleanup_incomplete: bool
    behavior_affecting_directive_change: bool
    executable_addition_violation: bool
    guard_and_go_candidate: bool
    alignment_ambiguous: bool
    structurally_assessable: bool
    parser_unavailable: bool
    canonical_parse_success: bool
    generated_parse_success: bool | None
    strict_pass: bool
    loose_pass: bool
    detail: str
