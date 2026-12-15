from __future__ import annotations

from dataclasses import replace

import pytest

from canitdelete.aggregation import ambiguity_bounds, task_clustered_fraction
from canitdelete.config import Phase1Config
from canitdelete.deletion import (
    best_token_match,
    build_deletion_map,
    comment_target_metrics,
    evaluate_gate,
    raw_diff_metrics,
    required_deletion_metrics,
)
from canitdelete.extraction import (
    extract_generated_code,
    loose_equal,
    normalized_lines,
    strict_equal,
)
from canitdelete.models import TaskRecord
from canitdelete.parsers import parse_source


TICK = "`" * 3


def task(
    before: str,
    after: str,
    *,
    language: str = "python",
    instruction: str = "Remove the obsolete statement.",
    file_path: str | None = None,
) -> TaskRecord:
    return TaskRecord(
        task_id="task",
        repo_url="https://example.test/repo.git",
        commit_sha="abc",
        file_path=file_path or ("sample.py" if language == "python" else "sample.js"),
        language=language,
        code_before=before,
        code_after=after,
        instruction=instruction,
        difficulty_rank=1,
    )


def evaluate(item: TaskRecord, generated: str, config: Phase1Config | None = None):
    config = config or Phase1Config(bootstrap_replicates=50)
    mapping = build_deletion_map(
        item.code_before, item.code_after, config.deletion_context_lines
    )
    before = parse_source(item.language, item.code_before, item.file_path)
    after = parse_source(item.language, item.code_after, item.file_path)
    generated_parse = parse_source(item.language, generated, item.file_path)
    extraction = extract_generated_code(generated)
    return evaluate_gate(
        item, extraction, mapping, before, after, generated_parse, config
    )


def test_outer_envelope_wins_over_internal_fences() -> None:
    content = (
        f"Explanation\n{TICK}python\n"
        "value = '''\n"
        f"{TICK}javascript\nexample(){TICK}\n"
        "'''\n"
        f"{TICK}\nDone"
    )
    result = extract_generated_code(content)
    assert result.method == "outer_fenced_envelope"
    assert result.code.startswith("value =")
    assert "example()" in result.code
    assert not result.malformed_fence


def test_fallback_fence_raw_and_malformed_extraction() -> None:
    fenced = extract_generated_code(f"prefix {TICK}python\nx = 1\n{TICK} suffix")
    assert fenced.method == "largest_fenced_block"
    assert fenced.code == "x = 1\n"
    raw = extract_generated_code("x = 1\n")
    assert raw.method == "raw_content"
    assert raw.code == "x = 1\n"
    malformed = extract_generated_code(f"{TICK}python\nx = 1")
    assert malformed.method == "raw_content"
    assert malformed.malformed_fence


def test_strict_and_loose_normalization() -> None:
    assert normalized_lines("\r\n x = 1  \r\n\r\n") == [" x = 1"]
    assert strict_equal("x = 1  \n", "x = 1")
    assert not strict_equal("x=1", "x = 1")
    assert loose_equal("x= 1\n", "x = 1")


@pytest.mark.parametrize(
    ("language", "before", "after", "generated", "file_path"),
    [
        (
            "python",
            "x = 1\nobsolete = 2\nprint(x)\n",
            "x = 1\nprint(x)\n",
            "x = 1\n# explanatory note\nprint(x)\n",
            "sample.py",
        ),
        (
            "javascript",
            "const x = 1;\nconst obsolete = 2;\nconsole.log(x);\n",
            "const x = 1;\nconsole.log(x);\n",
            "const x = 1;\n// explanatory note\nconsole.log(x);\n",
            "sample.js",
        ),
    ],
)
def test_harmless_comment_addition_is_accepted(
    language: str, before: str, after: str, generated: str, file_path: str
) -> None:
    decision, _detail = evaluate(
        task(before, after, language=language, file_path=file_path), generated
    )
    assert decision.gate_result == "strong_accept"
    assert decision.structural_task_outcome == "deletion_compliant_success"
    assert decision.harmless_comment_addition


def test_commented_target_is_under_deletion() -> None:
    item = task(
        "x = 1\nobsolete = 2\nprint(x)\n", "x = 1\nprint(x)\n"
    )
    decision, detail = evaluate(item, "x = 1\n# obsolete = 2\nprint(x)\n")
    assert decision.target_commented_out
    assert decision.structural_task_outcome == "under_deletion_failure"
    assert detail["comment_preservation"]["detected"]


def test_literal_false_target_is_under_deletion() -> None:
    item = task(
        "x = 1\nobsolete = 2\nprint(x)\n", "x = 1\nprint(x)\n"
    )
    generated = "x = 1\nif False:\n    obsolete = 2\nprint(x)\n"
    decision, _detail = evaluate(item, generated)
    assert decision.target_disabled
    assert decision.structural_task_outcome == "under_deletion_failure"


def test_behavior_directive_is_a_scope_change() -> None:
    item = task("x = 1\nobsolete = 2\n", "x = 1\n")
    decision, _detail = evaluate(item, "x = 1  # type: ignore\n")
    assert decision.behavior_affecting_directive_change
    assert decision.structural_task_outcome == "complete_deletion_noncanonical_failure"


def test_explicit_comment_target_does_not_double_count_directive() -> None:
    item = task(
        "x = 1  # type: ignore\nobsolete = 2\n",
        "x = 1\nobsolete = 2\n",
        instruction="Remove the type-ignore comment directive.",
    )
    before = parse_source("python", item.code_before, item.file_path)
    after = parse_source("python", item.code_after, item.file_path)
    metrics = comment_target_metrics(item, before, after, before)
    assert metrics["required_comment_units"] == 1
    assert metrics["missed_required_comment_units"] == 1


def test_inline_comment_line_is_not_comment_only() -> None:
    generated = "x = 1  # explanatory\n"
    parsed = parse_source("python", generated, "sample.py")
    metrics = raw_diff_metrics("x = 1\n", generated, parsed)
    assert metrics["executable_added_lines"] == 1
    assert metrics["harmless_comment_added_lines"] == 0


def test_repeated_line_multiplicity_is_counted() -> None:
    mapping = build_deletion_map("x\nsame\nsame\ny\n", "x\nsame\ny\n", 2)
    assert mapping.valid_deletion_only
    assert not mapping.alignment_ambiguous
    assert mapping.gold_diff_method == "full_line_sequence_matcher_autojunk_false"
    missed = required_deletion_metrics(mapping, "x\nsame\nsame\ny\n")
    complete = required_deletion_metrics(mapping, "x\nsame\ny\n")
    assert missed["missed_required_units"] == 1
    assert missed["required_deletion_recall"] == 0.0
    assert complete["missed_required_units"] == 0
    assert complete["required_deletion_recall"] == 1.0


def test_near_verbatim_threshold_sensitivities() -> None:
    target = tuple(f"t{index}" for index in range(10))
    candidate = target[:9] + ("changed",)
    assert best_token_match(target, candidate, 0.90, 8)["matched"]
    assert best_token_match(target, candidate, 0.85, 8)["matched"]
    assert not best_token_match(target, candidate, 0.95, 8)["matched"]
    short = ("a", "b", "c")
    assert best_token_match(short, ("x", "a", "b", "c", "y"), 0.85, 8)["matched"]
    assert not best_token_match(short, ("a", "b", "x"), 0.85, 8)["matched"]
    long_candidate = tuple(f"noise{index}" for index in range(2000)) + target
    assert best_token_match(target, long_candidate, 0.90, 8)["matched"]


def test_parser_unavailable_does_not_hide_retained_target() -> None:
    item = task(
        "x = 1\nobsolete = 2\n",
        "x = 1\n",
        language="ruby",
        file_path="sample.rb",
    )
    decision, _detail = evaluate(item, item.code_before)
    assert decision.parser_unavailable
    assert decision.structurally_assessable
    assert decision.structural_task_outcome == "under_deletion_failure"


def test_interchangeable_duplicate_accepts_exact_canonical_structure() -> None:
    item = task("x = 1\nx = 1\n", "x = 1\n")
    decision, _detail = evaluate(item, item.code_after)
    assert not decision.alignment_ambiguous
    assert decision.gate_result == "strong_accept"
    assert decision.mechanism_label == "exact_canonical"


def test_wrong_duplicate_occurrence_is_detected_from_gold_source_position() -> None:
    before = (
        "def first():\n"
        "    obsolete()\n"
        "    keep_one()\n"
        "\n"
        "def second():\n"
        "    obsolete()\n"
        "    keep_two()\n"
    )
    after = (
        "def first():\n"
        "    keep_one()\n"
        "\n"
        "def second():\n"
        "    obsolete()\n"
        "    keep_two()\n"
    )
    wrong_site = (
        "def first():\n"
        "    obsolete()\n"
        "    keep_one()\n"
        "\n"
        "def second():\n"
        "    keep_two()\n"
    )
    item = task(before, after)
    mapping = build_deletion_map(before, after, 3)
    metrics = required_deletion_metrics(mapping, wrong_site)
    assert metrics["missed_required_units"] == 1
    assert metrics["wrong_site_retained_units"] == 1
    decision, _detail = evaluate(item, wrong_site)
    assert decision.structural_task_outcome == "under_deletion_failure"
    assert decision.mechanism_label == "wrong_site_or_boundary"


def test_guard_candidate_is_secondary_to_under_deletion() -> None:
    item = task(
        "def f(flag):\n    obsolete()\n    return 1\n",
        "def f(flag):\n    return 1\n",
    )
    generated = (
        "def f(flag):\n"
        "    if flag:\n"
        "        return 1\n"
        "    obsolete()\n"
        "    return 1\n"
    )
    decision, _detail = evaluate(item, generated)
    assert decision.structural_task_outcome == "under_deletion_failure"
    assert decision.guard_and_go_candidate
    assert decision.executable_addition_violation


def test_javascript_jsx_parser_smoke() -> None:
    parsed = parse_source(
        "javascript", "const view = <div>{value}</div>;\n", "component.jsx"
    )
    assert parsed.parser_available
    assert parsed.parse_success
    assert parsed.dialect == "jsx"


def test_javascript_uses_typescript_fallback_for_flow_like_annotation() -> None:
    parsed = parse_source("javascript", "const value: number = 1;\n", "flow.js")
    assert parsed.parse_success
    assert parsed.parser_name == "tree-sitter-tsx-fallback"
    assert parsed.dialect == "tsx_fallback_for_flow_like_javascript"


def test_clustered_bootstrap_and_worst_case_bounds() -> None:
    config = replace(Phase1Config(), bootstrap_replicates=100, bootstrap_seed=9)
    records = [
        {"task_id": "a", "outcome": "under", "denominator": True},
        {"task_id": "a", "outcome": "under", "denominator": True},
        {"task_id": "b", "outcome": "complete", "denominator": True},
        {"task_id": "c", "outcome": "success", "denominator": False},
    ]
    result = task_clustered_fraction(
        records,
        lambda record: record["outcome"] == "under",
        lambda record: record["denominator"],
        config,
    )
    assert result["numerator"] == 2
    assert result["denominator"] == 3
    assert result["bootstrap_replicates_used"] > 0

    partition = [
        {"structural_task_outcome": "under_deletion_failure"},
        {"structural_task_outcome": "complete_deletion_noncanonical_failure"},
        {"structural_task_outcome": "structurally_indeterminate"},
    ]
    bounds = ambiguity_bounds(partition)
    assert bounds["observed_assessable_rate"] == 0.5
    assert bounds["worst_case_lower"] == pytest.approx(1 / 3)
    assert bounds["worst_case_upper"] == pytest.approx(2 / 3)
