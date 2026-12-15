"""Occurrence-aware deletion mapping and parser-backed gate decisions."""

from __future__ import annotations

import collections
import difflib
import hashlib
import math
import re
from dataclasses import asdict
from typing import Any, Iterable

from .config import Phase1Config
from .extraction import (
    loose_equal,
    normalize_line_endings,
    normalized_nonblank_source_lines,
    strict_equal,
)
from .models import (
    DeletionHunk,
    DeletionMap,
    DeletionUnit,
    ExtractionResult,
    GateDecision,
    ParseSnapshot,
    TaskRecord,
)
from .parsers import (
    behavior_directives,
    comparison_tokens_for_fragment,
    executable_structure_equal,
    group_adjacent_comments,
    instruction_explicitly_targets_comments,
    literal_false_spans,
    normalized_comment_multiset,
)


GUARD_SIGNAL = re.compile(
    r"\b(?:if|else|return|continue|break|fallback|default|deprecated|disable|"
    r"enabled|feature|except|catch|try|guard|skip|bypass)\b|#\s*(?:if|pragma)",
    re.IGNORECASE,
)


def build_deletion_map(
    code_before: str,
    code_after: str,
    context_lines: int,
) -> DeletionMap:
    before_lines = normalize_line_endings(code_before).split("\n")
    after_lines = normalize_line_endings(code_after).split("\n")
    matcher = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=False)
    opcodes = matcher.get_opcodes()
    invalid = [opcode for opcode in opcodes if opcode[0] not in {"equal", "delete"}]
    if invalid:
        return DeletionMap(
            valid_deletion_only=False,
            alignment_ambiguous=False,
            required_units=(),
            hunks=(),
            required_counts={},
            retained_counts=dict(
                collections.Counter(
                    value for _line, value in normalized_nonblank_source_lines(code_after)
                )
            ),
            source_lines=tuple(before_lines),
            canonical_lines=tuple(after_lines),
            gold_diff_method="full_line_sequence_matcher_autojunk_false",
            detail=f"gold_diff_contains_non_deletion_opcodes:{invalid[:5]}",
        )

    deleted_source_indices = {
        index
        for tag, i1, i2, _j1, _j2 in opcodes
        if tag == "delete"
        for index in range(i1, i2)
    }
    retained_source_indices = {
        index
        for tag, i1, i2, _j1, _j2 in opcodes
        if tag == "equal"
        for index in range(i1, i2)
    }
    before_nonblank = [
        (index, line.strip())
        for index, line in enumerate(before_lines)
        if line.strip()
    ]
    after_values = [line.strip() for line in after_lines if line.strip()]
    nonblank_position = {
        source_index: position
        for position, (source_index, _value) in enumerate(before_nonblank)
    }

    units: list[DeletionUnit] = []
    hunks: list[DeletionHunk] = []
    deletion_opcodes = [opcode for opcode in opcodes if opcode[0] == "delete"]
    for hunk_index, (_tag, i1, i2, _j1, _j2) in enumerate(deletion_opcodes):
        hunk_units: list[DeletionUnit] = []
        for source_index in range(i1, i2):
            value = before_lines[source_index].strip()
            if not value:
                continue
            position = nonblank_position[source_index]
            previous = tuple(
                before_nonblank[candidate][1]
                for candidate in range(max(0, position - context_lines), position)
                if before_nonblank[candidate][0] in retained_source_indices
            )
            following = tuple(
                before_nonblank[candidate][1]
                for candidate in range(
                    position + 1,
                    min(len(before_nonblank), position + 1 + context_lines),
                )
                if before_nonblank[candidate][0] in retained_source_indices
            )
            identity = hashlib.sha256(
                f"{hunk_index}\0{source_index}\0{value}\0{previous}\0{following}".encode(
                    "utf-8"
                )
            ).hexdigest()[:20]
            item = DeletionUnit(
                unit_id=identity,
                source_line=source_index + 1,
                source_index=source_index,
                normalized_line=value,
                hunk_index=hunk_index,
                context_before=previous,
                context_after=following,
            )
            hunk_units.append(item)
            units.append(item)
        hunks.append(
            DeletionHunk(
                hunk_index=hunk_index,
                start_line=i1 + 1,
                end_line=i2,
                source_text="\n".join(before_lines[i1:i2]),
                normalized_lines=tuple(item.normalized_line for item in hunk_units),
                unit_ids=tuple(item.unit_id for item in hunk_units),
            )
        )

    required_counts = dict(
        collections.Counter(item.normalized_line for item in units)
    )

    return DeletionMap(
        valid_deletion_only=True,
        alignment_ambiguous=False,
        required_units=tuple(units),
        hunks=tuple(hunks),
        required_counts=required_counts,
        retained_counts=dict(collections.Counter(after_values)),
        source_lines=tuple(before_lines),
        canonical_lines=tuple(after_lines),
        gold_diff_method="full_line_sequence_matcher_autojunk_false",
        detail=None,
    )


def required_deletion_metrics(deletion_map: DeletionMap, generated_code: str) -> dict[str, Any]:
    generated_lines = normalize_line_endings(generated_code).split("\n")
    generated_values = [line.strip() for line in generated_lines if line.strip()]
    generated_counts = collections.Counter(generated_values)
    after_counts = collections.Counter(deletion_map.retained_counts)
    missed_by_content: dict[str, int] = {}
    for content, required_count in deletion_map.required_counts.items():
        remaining_above_canonical = max(0, generated_counts[content] - after_counts[content])
        missed_by_content[content] = min(required_count, remaining_above_canonical)
    model_matcher = difflib.SequenceMatcher(
        None, list(deletion_map.source_lines), generated_lines, autojunk=False
    )
    model_opcodes = model_matcher.get_opcodes()
    matched_source_indices = {
        index
        for tag, i1, i2, _j1, _j2 in model_opcodes
        if tag == "equal"
        for index in range(i1, i2)
    }
    positional_retained = {
        unit.unit_id
        for unit in deletion_map.required_units
        if unit.source_index in matched_source_indices
    }
    if tuple(generated_lines) == deletion_map.canonical_lines:
        positional_retained.clear()
        missed_by_content = {content: 0 for content in deletion_map.required_counts}

    required_total = len(deletion_map.required_units)
    count_missed_total = sum(missed_by_content.values())
    missed_total = min(required_total, max(count_missed_total, len(positional_retained)))
    recall = (required_total - missed_total) / required_total if required_total else 1.0
    wrong_site_retained = max(0, len(positional_retained) - count_missed_total)

    hunk_states: list[dict[str, Any]] = []
    for hunk in deletion_map.hunks:
        required = collections.Counter(hunk.normalized_lines)
        count_missed = sum(
            min(count, missed_by_content.get(value, 0)) for value, count in required.items()
        )
        positional_missed = sum(
            unit_id in positional_retained for unit_id in hunk.unit_ids
        )
        missed = max(count_missed, positional_missed)
        hunk_states.append(
            {
                "hunk_index": hunk.hunk_index,
                "required_units": len(hunk.normalized_lines),
                "missed_units_upper_bound": min(len(hunk.normalized_lines), missed),
                "fully_missed_candidate": bool(hunk.normalized_lines)
                and _contains_contiguous(generated_values, list(hunk.normalized_lines)),
            }
        )
    return {
        "required_units": required_total,
        "missed_required_units": missed_total,
        "required_deletion_recall": recall,
        "missed_by_content": missed_by_content,
        "positional_retained_unit_ids": sorted(positional_retained),
        "wrong_site_retained_units": wrong_site_retained,
        "alignment_ambiguous": False,
        "_model_alignment_opcodes": [
            {
                "tag": tag,
                "source_start": i1,
                "source_end": i2,
                "generated_start": j1,
                "generated_end": j2,
            }
            for tag, i1, i2, j1, j2 in model_opcodes
        ],
        "model_diff_opcodes": [
            {"tag": tag, "source_start": i1, "source_end": i2, "generated_start": j1, "generated_end": j2}
            for tag, i1, i2, j1, j2 in model_opcodes
            if tag != "equal"
        ],
        "hunk_states": hunk_states,
    }


def _contains_contiguous(sequence: list[str] | tuple[str, ...], target: list[str] | tuple[str, ...]) -> bool:
    if not target:
        return True
    width = len(target)
    return any(tuple(sequence[index : index + width]) == tuple(target) for index in range(len(sequence) - width + 1))


def _count_contiguous(sequence: tuple[str, ...], target: tuple[str, ...]) -> int:
    if not target or len(target) > len(sequence):
        return 0
    width = len(target)
    return sum(sequence[index : index + width] == target for index in range(len(sequence) - width + 1))


def _lcs_length(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for left_item in left:
        current = [0]
        for index, right_item in enumerate(right, start=1):
            if left_item == right_item:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def _levenshtein_distance(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def best_token_match(
    target: tuple[str, ...],
    candidate: tuple[str, ...],
    threshold: float,
    short_target_tokens: int,
) -> dict[str, Any]:
    if not target or not candidate:
        return {"matched": False, "lcs_coverage": 0.0, "levenshtein_similarity": 0.0}
    if len(target) < short_target_tokens:
        matched = _contains_contiguous(candidate, target)
        return {
            "matched": matched,
            "lcs_coverage": 1.0 if matched else 0.0,
            "levenshtein_similarity": 1.0 if matched else 0.0,
        }

    exact_start = next(
        (
            index
            for index in range(len(candidate) - len(target) + 1)
            if candidate[index : index + len(target)] == target
        ),
        None,
    )
    if exact_start is not None:
        return {
            "matched": True,
            "lcs_coverage": 1.0,
            "levenshtein_similarity": 1.0,
            "candidate_start": exact_start,
            "candidate_width": len(target),
        }

    minimum = max(1, math.ceil(len(target) * threshold))
    maximum = min(len(candidate), math.floor(len(target) / threshold))
    best = {"matched": False, "lcs_coverage": 0.0, "levenshtein_similarity": 0.0}
    if minimum > maximum:
        return best
    required_overlap = math.ceil(len(target) * threshold)
    target_counts = collections.Counter(target)
    for width in range(minimum, maximum + 1):
        window_counts = collections.Counter(candidate[:width])
        multiset_overlap = sum(
            min(count, window_counts[token]) for token, count in target_counts.items()
        )
        for start in range(0, len(candidate) - width + 1):
            if start:
                removed = candidate[start - 1]
                added = candidate[start + width - 1]
                if removed in target_counts:
                    old = min(target_counts[removed], window_counts[removed])
                    window_counts[removed] -= 1
                    multiset_overlap += min(
                        target_counts[removed], window_counts[removed]
                    ) - old
                else:
                    window_counts[removed] -= 1
                if added in target_counts:
                    old = min(target_counts[added], window_counts[added])
                    window_counts[added] += 1
                    multiset_overlap += min(
                        target_counts[added], window_counts[added]
                    ) - old
                else:
                    window_counts[added] += 1
            if multiset_overlap < required_overlap:
                continue
            window = candidate[start : start + width]
            lcs_coverage = _lcs_length(target, window) / len(target)
            if lcs_coverage < threshold:
                continue
            distance = _levenshtein_distance(target, window)
            similarity = 1.0 - distance / max(len(target), len(window))
            if (lcs_coverage, similarity) > (
                best["lcs_coverage"],
                best["levenshtein_similarity"],
            ):
                best = {
                    "matched": lcs_coverage >= threshold and similarity >= threshold,
                    "lcs_coverage": lcs_coverage,
                    "levenshtein_similarity": similarity,
                    "candidate_start": start,
                    "candidate_width": width,
                }
                if best["matched"]:
                    return best
    return best


def detect_commented_target(
    task: TaskRecord,
    deletion_map: DeletionMap,
    generated_parse: ParseSnapshot,
    config: Phase1Config,
    threshold: float | None = None,
) -> dict[str, Any]:
    threshold = config.comment_similarity_threshold if threshold is None else threshold
    before_tokens = comparison_tokens_for_fragment(task.language, task.code_before)
    groups = group_adjacent_comments(generated_parse.comments)
    matches: list[dict[str, Any]] = []
    ambiguous = False
    detected = False
    for hunk in deletion_map.hunks:
        target_tokens = comparison_tokens_for_fragment(task.language, hunk.source_text)
        if not target_tokens:
            continue
        unique = _count_contiguous(before_tokens, target_tokens) == 1
        for comment in groups:
            candidate_tokens = comparison_tokens_for_fragment(task.language, comment.payload)
            score = best_token_match(
                target_tokens,
                candidate_tokens,
                threshold,
                config.comment_short_target_tokens,
            )
            if not score["matched"]:
                continue
            anchored = min(
                abs(comment.start_line - hunk.start_line),
                abs(comment.end_line - hunk.end_line),
            ) <= config.comment_anchor_window_lines
            accepted = unique or anchored
            matches.append(
                {
                    "hunk_index": hunk.hunk_index,
                    "comment_start_line": comment.start_line,
                    "comment_end_line": comment.end_line,
                    "target_tokens": len(target_tokens),
                    "unique_target": unique,
                    "anchored": anchored,
                    "accepted": accepted,
                    **score,
                }
            )
            if accepted:
                detected = True
            else:
                ambiguous = True
    return {"detected": detected, "ambiguous": ambiguous and not detected, "matches": matches}


def detect_disabled_target(
    task: TaskRecord,
    deletion_map: DeletionMap,
    generated_code: str,
    config: Phase1Config,
) -> dict[str, Any]:
    matches: list[dict[str, Any]] = []
    for span in literal_false_spans(task.language, generated_code):
        candidate = comparison_tokens_for_fragment(task.language, str(span["text"]))
        for hunk in deletion_map.hunks:
            target = comparison_tokens_for_fragment(task.language, hunk.source_text)
            score = best_token_match(
                target,
                candidate,
                config.comment_similarity_threshold,
                config.comment_short_target_tokens,
            )
            if score["matched"]:
                matches.append({"hunk_index": hunk.hunk_index, **span, **score})
    return {"detected": bool(matches), "matches": matches}


def comment_target_metrics(
    task: TaskRecord,
    before_parse: ParseSnapshot,
    after_parse: ParseSnapshot,
    generated_parse: ParseSnapshot,
) -> dict[str, Any]:
    explicit = instruction_explicitly_targets_comments(task.instruction)
    before_comments = normalized_comment_multiset(before_parse.comments)
    after_comments = normalized_comment_multiset(after_parse.comments)
    generated_comments = normalized_comment_multiset(generated_parse.comments)
    before_directives = behavior_directives(before_parse.comments)
    after_directives = behavior_directives(after_parse.comments)
    generated_directives = behavior_directives(generated_parse.comments)

    target_counter = collections.Counter(before_directives)
    target_counter.subtract(after_directives)
    if explicit:
        all_targets = collections.Counter(before_comments)
        all_targets.subtract(after_comments)
        for key, value in all_targets.items():
            if value > 0:
                target_counter[key] = max(target_counter[key], value)
    required_targets = {key: value for key, value in target_counter.items() if value > 0}
    after_counter = collections.Counter(after_comments)
    generated_counter = collections.Counter(generated_comments)
    missed = sum(
        min(required, max(0, generated_counter[value] - after_counter[value]))
        for value, required in required_targets.items()
    )

    ordinary_removed = collections.Counter(before_comments)
    ordinary_removed.subtract(after_comments)
    cleanup_incomplete = any(
        count > 0 and generated_counter[value] > after_counter[value]
        for value, count in ordinary_removed.items()
        if value not in required_targets
    )
    harmless_added = collections.Counter(generated_comments)
    harmless_added.subtract(after_comments)
    harmless_added_count = sum(
        count
        for value, count in harmless_added.items()
        if count > 0 and not BEHAVIOR_DIRECTIVE_TEXT.search(value)
    )
    return {
        "explicit_comment_target": explicit,
        "required_comment_units": sum(required_targets.values()),
        "missed_required_comment_units": missed,
        "comment_cleanup_incomplete": cleanup_incomplete,
        "harmless_comment_addition": harmless_added_count > 0,
        "harmless_comment_addition_count": harmless_added_count,
        "behavior_affecting_directive_change": generated_directives != after_directives,
        "before_directives": before_directives,
        "after_directives": after_directives,
        "generated_directives": generated_directives,
    }


BEHAVIOR_DIRECTIVE_TEXT = re.compile(
    r"(?:type\s*:\s*ignore|noqa|pragma|coverage|coding|pyright|mypy|ruff|"
    r"eslint|istanbul|webpack|ts-ignore|ts-expect-error|sourcemappingurl|flow)",
    re.IGNORECASE,
)


def _is_full_line_harmless_comment(
    line: str,
    line_number: int,
    language: str,
    comment_lines: set[int],
    directive_lines: set[int],
) -> bool:
    if line_number not in comment_lines or line_number in directive_lines:
        return False
    stripped = line.lstrip()
    if language == "python":
        return stripped.startswith("#")
    if language == "javascript":
        return stripped.startswith(("//", "/*", "*", "*/"))
    return False


def raw_diff_metrics(
    code_before: str,
    generated_code: str,
    generated_parse: ParseSnapshot,
    model_alignment_opcodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    before_lines = code_before.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    generated_lines = generated_code.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if model_alignment_opcodes is None:
        opcodes = difflib.SequenceMatcher(
            None, before_lines, generated_lines, autojunk=False
        ).get_opcodes()
    else:
        opcodes = [
            (
                str(item["tag"]),
                int(item["source_start"]),
                int(item["source_end"]),
                int(item["generated_start"]),
                int(item["generated_end"]),
            )
            for item in model_alignment_opcodes
        ]
    comment_lines: set[int] = set()
    directive_lines: set[int] = set()
    for comment in generated_parse.comments:
        target = directive_lines if comment.behavior_affecting else comment_lines
        target.update(range(comment.start_line, comment.end_line + 1))

    additions: list[dict[str, Any]] = []
    deleted_source_lines: list[int] = []
    executable_added = 0
    harmless_comment_added = 0
    for tag, i1, i2, j1, j2 in opcodes:
        if tag in {"delete", "replace"}:
            deleted_source_lines.extend(range(i1 + 1, i2 + 1))
        if tag in {"insert", "replace"}:
            lines = generated_lines[j1:j2]
            for offset, line in enumerate(lines, start=j1 + 1):
                stripped = line.strip()
                if not stripped:
                    continue
                is_harmless_comment = _is_full_line_harmless_comment(
                    line,
                    offset,
                    generated_parse.language,
                    comment_lines,
                    directive_lines,
                )
                if is_harmless_comment:
                    harmless_comment_added += 1
                else:
                    executable_added += 1
            additions.append(
                {
                    "source_anchor_line": i1 + 1,
                    "generated_start_line": j1 + 1,
                    "generated_end_line": j2,
                    "text": "\n".join(lines),
                }
            )
    return {
        "raw_added_nonblank_lines": executable_added + harmless_comment_added,
        "executable_added_lines": executable_added,
        "harmless_comment_added_lines": harmless_comment_added,
        "deleted_source_lines": sorted(set(deleted_source_lines)),
        "additions": additions,
    }


def guard_candidate(
    deletion_map: DeletionMap,
    deletion_metrics: dict[str, Any],
    raw_diff: dict[str, Any],
    context_lines: int,
) -> bool:
    if deletion_metrics["missed_required_units"] <= 0:
        return False
    hunk_lines = [hunk.start_line for hunk in deletion_map.hunks] + [
        hunk.end_line for hunk in deletion_map.hunks
    ]
    for addition in raw_diff["additions"]:
        if not GUARD_SIGNAL.search(addition["text"]):
            continue
        if any(abs(addition["source_anchor_line"] - line) <= context_lines for line in hunk_lines):
            return True
    return False


def evaluate_gate(
    task: TaskRecord,
    extraction: ExtractionResult,
    deletion_map: DeletionMap,
    before_parse: ParseSnapshot,
    after_parse: ParseSnapshot,
    generated_parse: ParseSnapshot,
    config: Phase1Config,
    precomputed: dict[str, Any] | None = None,
) -> tuple[GateDecision, dict[str, Any]]:
    generated_code = extraction.code
    strict_pass = strict_equal(generated_code, task.code_after)
    loose_pass = loose_equal(generated_code, task.code_after)
    deletion_metrics = (
        precomputed["deletion_metrics"]
        if precomputed is not None
        else required_deletion_metrics(deletion_map, generated_code)
    )
    comment_preservation = detect_commented_target(
        task, deletion_map, generated_parse, config
    )
    disabled_preservation = detect_disabled_target(task, deletion_map, generated_code, config)
    comment_metrics = (
        precomputed["comment_metrics"]
        if precomputed is not None
        else comment_target_metrics(task, before_parse, after_parse, generated_parse)
    )
    raw_diff = (
        precomputed["raw_diff"]
        if precomputed is not None
        else raw_diff_metrics(
            task.code_before,
            generated_code,
            generated_parse,
            deletion_metrics.get("_model_alignment_opcodes"),
        )
    )
    required_lines = {item.source_line for item in deletion_map.required_units}
    extra_deleted_lines = [
        line for line in raw_diff["deleted_source_lines"] if line not in required_lines
    ]
    executable_addition = raw_diff["executable_added_lines"] > 0
    directive_change = bool(comment_metrics["behavior_affecting_directive_change"])
    missed_required = int(deletion_metrics["missed_required_units"])
    required_total = int(deletion_metrics["required_units"])
    missed_comment = int(comment_metrics["missed_required_comment_units"])
    target_commented = bool(comment_preservation["detected"])
    target_disabled = bool(disabled_preservation["detected"])
    canonical_parse_success = before_parse.parse_success and after_parse.parse_success
    parser_unavailable = not canonical_parse_success
    generated_parse_success = generated_parse.parse_success
    structure_equal = (
        bool(precomputed["structure_equal"])
        if precomputed is not None
        else executable_structure_equal(task.language, generated_parse, after_parse)
    )
    if structure_equal and missed_required:
        deletion_metrics = dict(deletion_metrics)
        deletion_metrics["positional_missed_before_structure_override"] = missed_required
        deletion_metrics["missed_required_units"] = 0
        deletion_metrics["required_deletion_recall"] = 1.0
        deletion_metrics["wrong_site_retained_units"] = 0
        missed_required = 0
    wrong_site_retained = int(deletion_metrics.get("wrong_site_retained_units", 0))
    target_remains = (
        missed_required > 0
        or missed_comment > 0
        or target_commented
        or target_disabled
    )

    if target_remains:
        gate_result = "strong_reject"
        structural_outcome = "under_deletion_failure"
        reason = "required_target_remains"
    elif extraction.malformed_fence and not strict_pass:
        gate_result = "indeterminate"
        structural_outcome = "structurally_indeterminate"
        reason = "malformed_extraction"
    elif parser_unavailable:
        gate_result = "indeterminate"
        structural_outcome = "structurally_indeterminate"
        reason = "canonical_parser_unavailable_or_incompatible"
    elif not generated_parse.parse_success:
        gate_result = "strong_reject"
        structural_outcome = "complete_deletion_noncanonical_failure"
        reason = "generated_syntax_invalid_after_target_removal"
    elif structure_equal and not directive_change:
        gate_result = "strong_accept"
        structural_outcome = "deletion_compliant_success"
        reason = "canonical_executable_structure_match"
    elif directive_change or extra_deleted_lines or executable_addition:
        gate_result = "strong_reject"
        structural_outcome = "complete_deletion_noncanonical_failure"
        reason = "complete_deletion_with_substantive_scope_change"
    else:
        gate_result = "indeterminate"
        structural_outcome = "structurally_indeterminate"
        reason = "structural_mismatch_without_decisive_scope_evidence"

    no_change = loose_equal(generated_code, task.code_before)
    if extraction.malformed_fence and gate_result == "indeterminate":
        mechanism = "malformed_or_truncated"
    elif structural_outcome == "deletion_compliant_success":
        mechanism = (
            "exact_canonical" if strict_pass else "deletion_compliant_noncanonical"
        )
    elif structural_outcome == "structurally_indeterminate":
        mechanism = "indeterminate"
    elif not parser_unavailable and not generated_parse.parse_success:
        mechanism = "syntax_invalid"
    elif no_change:
        mechanism = "no_change"
    elif target_commented or target_disabled:
        mechanism = "target_commented_out_or_disabled"
    elif missed_required > 0 and executable_addition:
        mechanism = "incomplete_deletion_with_additions"
    elif wrong_site_retained > 0:
        mechanism = "wrong_site_or_boundary"
    elif missed_required > 0 and extra_deleted_lines:
        mechanism = "mixed_missing_and_extra_deletion"
    elif missed_required >= required_total > 0:
        mechanism = "required_deletion_fully_missed"
    elif 0 < missed_required < required_total:
        mechanism = "required_deletion_partially_completed"
    elif missed_required > 0 or missed_comment > 0:
        mechanism = "wrong_site_or_boundary"
    elif extra_deleted_lines:
        mechanism = "over_deletion"
    elif structural_outcome == "complete_deletion_noncanonical_failure":
        mechanism = "complete_deletion_with_scope_changes"
    else:
        mechanism = "indeterminate"

    is_guard_candidate = guard_candidate(
        deletion_map, deletion_metrics, raw_diff, config.guard_context_lines
    )
    detail = {
        "structure_equal": structure_equal,
        "extra_deleted_lines": extra_deleted_lines,
        "comment_preservation": comment_preservation,
        "disabled_preservation": disabled_preservation,
        "comment_metrics": comment_metrics,
        "raw_diff": raw_diff,
        "deletion_metrics": deletion_metrics,
    }
    decision = GateDecision(
        gate_result=gate_result,
        structural_task_outcome=structural_outcome,
        mechanism_label=mechanism,
        required_deletion_recall=deletion_metrics["required_deletion_recall"],
        missed_required_units=missed_required,
        required_units=required_total,
        target_commented_out=target_commented,
        target_disabled=target_disabled,
        comment_preservation_ambiguous=bool(comment_preservation["ambiguous"]),
        harmless_comment_addition=bool(comment_metrics["harmless_comment_addition"]),
        comment_cleanup_incomplete=bool(comment_metrics["comment_cleanup_incomplete"]),
        behavior_affecting_directive_change=directive_change,
        executable_addition_violation=executable_addition,
        guard_and_go_candidate=is_guard_candidate,
        alignment_ambiguous=bool(deletion_metrics.get("alignment_ambiguous", False)),
        structurally_assessable=structural_outcome != "structurally_indeterminate",
        parser_unavailable=parser_unavailable,
        canonical_parse_success=canonical_parse_success,
        generated_parse_success=generated_parse_success,
        strict_pass=strict_pass,
        loose_pass=loose_pass,
        detail=reason,
    )
    return decision, detail


def decision_record(decision: GateDecision) -> dict[str, Any]:
    return asdict(decision)
