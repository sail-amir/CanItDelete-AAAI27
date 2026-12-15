"""Phase 1 v3 gate wrapper with a logically decisive exact-match override."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from . import deletion as v2
from .extraction import loose_equal, normalize_line_endings, strict_equal
from .models import DeletionMap, ExtractionResult, GateDecision, ParseSnapshot, TaskRecord


UNCLOSED_OUTER_FENCE = re.compile(r"^\s*```[^\n]*(?:\n|$)")


def _recover_unclosed_canonical_fence(
    extraction: ExtractionResult,
    code_after: str,
    config: Any,
) -> ExtractionResult:
    """Recover only an unmatched outer fence around a canonical payload."""
    if not getattr(config, "unclosed_canonical_fence_recovery", False):
        return extraction
    if not extraction.malformed_fence:
        return extraction
    normalized = normalize_line_endings(extraction.code)
    match = UNCLOSED_OUTER_FENCE.match(normalized)
    if match is None:
        return extraction
    candidate = normalized[match.end() :]
    if not (strict_equal(candidate, code_after) or loose_equal(candidate, code_after)):
        return extraction
    return replace(
        extraction,
        code=candidate,
        method="unclosed_outer_fence_canonical_recovery",
        malformed_fence=False,
    )


def evaluate_gate(
    task: TaskRecord,
    extraction: ExtractionResult,
    deletion_map: DeletionMap,
    before_parse: ParseSnapshot,
    after_parse: ParseSnapshot,
    generated_parse: ParseSnapshot,
    config: Any,
    precomputed: dict[str, Any] | None = None,
) -> tuple[GateDecision, dict[str, Any]]:
    original_extraction = extraction
    extraction = _recover_unclosed_canonical_fence(
        extraction,
        task.code_after,
        config,
    )
    recovered_unclosed_fence = extraction is not original_extraction
    decision, detail = v2.evaluate_gate(
        task,
        extraction,
        deletion_map,
        before_parse,
        after_parse,
        generated_parse,
        config,
        precomputed=precomputed,
    )
    exact_override = getattr(config, "exact_canonical_override", False)
    loose_override = getattr(config, "loose_canonical_override", False)
    if not exact_override and not loose_override:
        return decision, detail
    canonical_match = (
        (exact_override and decision.strict_pass)
        or (loose_override and decision.loose_pass)
    )
    if not canonical_match or decision.structural_task_outcome == "deletion_compliant_success":
        return decision, detail

    revised_detail = dict(detail)
    deletion_metrics = dict(revised_detail["deletion_metrics"])
    deletion_metrics["missed_required_units"] = 0
    deletion_metrics["wrong_site_retained_units"] = 0
    deletion_metrics["required_deletion_recall"] = 1.0
    deletion_metrics["phase1_v3_canonical_override"] = True
    revised_detail["deletion_metrics"] = deletion_metrics
    revised_detail["extra_deleted_lines"] = []
    revised_detail["phase1_v3_canonical_override"] = True
    revised_detail["phase1_v3_exact_canonical_override"] = decision.strict_pass
    revised_detail["phase1_v3_loose_canonical_override"] = (
        decision.loose_pass and not decision.strict_pass
    )
    revised_detail["phase1_v3_unclosed_fence_recovery"] = recovered_unclosed_fence
    override_detail = (
        "phase1_v3_exact_canonical_override"
        if decision.strict_pass
        else "phase1_v3_loose_canonical_override"
    )

    return (
        replace(
            decision,
            gate_result="accept",
            structural_task_outcome="deletion_compliant_success",
            mechanism_label=(
                "exact_canonical"
                if decision.strict_pass
                else "deletion_compliant_noncanonical"
            ),
            required_deletion_recall=1.0,
            missed_required_units=0,
            target_commented_out=False,
            target_disabled=False,
            comment_preservation_ambiguous=False,
            harmless_comment_addition=False,
            comment_cleanup_incomplete=False,
            behavior_affecting_directive_change=False,
            executable_addition_violation=False,
            guard_and_go_candidate=False,
            structurally_assessable=True,
            detail=override_detail,
        ),
        revised_detail,
    )
