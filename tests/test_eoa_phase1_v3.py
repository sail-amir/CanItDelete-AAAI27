from __future__ import annotations

from canitdelete.config_v3 import Phase1V3Config
from canitdelete.deletion import build_deletion_map
from canitdelete.deletion_v3 import evaluate_gate
from canitdelete.models import ExtractionResult, TaskRecord
from canitdelete.parsers import parse_source as parse_source_v2
from canitdelete.parsers_v3 import (
    executable_structure_equal,
    parse_source as parse_source_v3,
)
from canitdelete.score import _runtime_dependency_hashes


def test_flow_fallback_parses_react_style_flow_syntax() -> None:
    source = """/* @flow */
import type {Node} from './types';
type Props = {| +value: string |};
function render(props: Props): Node {
  return <div>{props.value}</div>;
}
"""
    old = parse_source_v2("javascript", source, "ReactExample.js")
    new = parse_source_v3("javascript", source, "ReactExample.js")
    assert not old.parse_success
    assert new.parse_success
    assert new.parser_name == "babel-parser-flow"
    assert new.dialect == "flow-javascript"


def test_flow_fallback_ignores_comments_and_formatting_in_structure_digest() -> None:
    left = """/* @flow */
type Props = {| value: string |};
const read = (props: Props): string => props.value;
"""
    right = """/* @flow */
// explanatory comment
type Props={|value:string|};
const read=(props: Props): string=>props.value;
"""
    left_parse = parse_source_v3("javascript", left, "ReactExample.js")
    right_parse = parse_source_v3("javascript", right, "ReactExample.js")
    assert left_parse.parse_success and right_parse.parse_success
    assert left_parse.structure_digest == right_parse.structure_digest


def test_python2_fallback_parses_legacy_literals_and_print_statement() -> None:
    source = "mode = 0666\nlimit = 1L\nprint limit\n"
    old = parse_source_v2("python", source, "legacy.py")
    new = parse_source_v3("python", source, "legacy.py")
    assert not old.parse_success
    assert new.parse_success
    assert new.parser_name == "lib2to3-python2"
    assert new.native_ast_digest


def test_python_null_byte_output_is_parse_failure_not_exception() -> None:
    parsed = parse_source_v3('python', 'x = 1\x00\n', 'broken.py')
    assert not parsed.parse_success
    assert parsed.has_error


def test_python_structure_digest_ignores_type_ignore_line_shifts() -> None:
    canonical = "value = load()  # type: ignore[arg-type]\n"
    reformatted = "\nvalue = load()  # type: ignore[arg-type]\n"

    canonical_parse = parse_source_v3("python", canonical, "sample.py")
    reformatted_parse = parse_source_v3("python", reformatted, "sample.py")

    assert executable_structure_equal(
        "python", reformatted_parse, canonical_parse
    )


def test_python_structure_digest_ignores_docstring_whitespace() -> None:
    canonical = '''"""Module documentation."""


def read() -> int:
    """Return the value.
    More detail.
    """
    return 1
'''
    reformatted = '''"""Module documentation.


"""


def read() -> int:
    """Return the value.


    More detail.
    """
    return 1
'''

    canonical_parse = parse_source_v3("python", canonical, "sample.py")
    reformatted_parse = parse_source_v3("python", reformatted, "sample.py")

    assert executable_structure_equal(
        "python", reformatted_parse, canonical_parse
    )


def test_python_structure_digest_ignores_standalone_documentation_strings() -> None:
    canonical = 'import os\n"""documentation one\ndocumentation two"""\nvalue = 1\n'
    reformatted = (
        'import os\n"""documentation one\n\ndocumentation two"""\nvalue = 1\n'
    )

    canonical_parse = parse_source_v3("python", canonical, "sample.py")
    reformatted_parse = parse_source_v3("python", reformatted, "sample.py")

    assert executable_structure_equal(
        "python", reformatted_parse, canonical_parse
    )


def test_python_structure_digest_ignores_named_documentation_whitespace() -> None:
    canonical = '_read_doc = """first section\nsecond section"""\n'
    reformatted = '_read_doc = """first section\n\nsecond section"""\n'

    canonical_parse = parse_source_v3("python", canonical, "sample.py")
    reformatted_parse = parse_source_v3("python", reformatted, "sample.py")

    assert executable_structure_equal(
        "python", reformatted_parse, canonical_parse
    )


def test_python_structure_digest_preserves_non_docstring_strings() -> None:
    canonical = 'message = "a b"\n'
    changed = 'message = "ab"\n'

    canonical_parse = parse_source_v3("python", canonical, "sample.py")
    changed_parse = parse_source_v3("python", changed, "sample.py")

    assert not executable_structure_equal("python", changed_parse, canonical_parse)


def test_python_structure_digest_detects_semantic_indentation_changes() -> None:
    canonical = """if ready:
    value = load()
use(value)
"""
    changed = """if ready:
    value = load()
    use(value)
"""

    canonical_parse = parse_source_v3("python", canonical, "sample.py")
    changed_parse = parse_source_v3("python", changed, "sample.py")

    assert not executable_structure_equal("python", changed_parse, canonical_parse)


def test_exact_code_after_override_is_success_without_parser_support() -> None:
    before = "remove_me\nkeep_me\n"
    after = "keep_me\n"
    task = TaskRecord(
        task_id="exact-override",
        repo_url="https://example.invalid/repo.git",
        commit_sha="deadbeef",
        file_path="example.unsupported",
        language="unsupported",
        code_before=before,
        code_after=after,
        instruction="Delete remove_me.",
        difficulty_rank=None,
    )
    deletion_map = build_deletion_map(before, after, context_lines=3)
    before_parse = parse_source_v3(task.language, before, task.file_path)
    after_parse = parse_source_v3(task.language, after, task.file_path)
    generated_parse = parse_source_v3(task.language, after, task.file_path)
    extraction = ExtractionResult(
        code=after,
        method="raw_content",
        fence_count=0,
        ambiguous_fence=False,
        malformed_fence=False,
    )
    decision, detail = evaluate_gate(
        task,
        extraction,
        deletion_map,
        before_parse,
        after_parse,
        generated_parse,
        Phase1V3Config(),
    )
    assert decision.structural_task_outcome == "deletion_compliant_success"
    assert decision.mechanism_label == "exact_canonical"
    assert decision.structurally_assessable
    assert decision.parser_unavailable
    assert detail["phase1_v3_exact_canonical_override"] is True


def test_loose_code_after_override_accepts_whitespace_only_difference() -> None:
    before = "remove_me\nkeep_a\nkeep_b\n"
    after = "keep_a\nkeep_b\n"
    generated = "keep_a\n\nkeep_b\n"
    task = TaskRecord(
        task_id="loose-override",
        repo_url="https://example.invalid/repo.git",
        commit_sha="deadbeef",
        file_path="example.unsupported",
        language="unsupported",
        code_before=before,
        code_after=after,
        instruction="Delete remove_me.",
        difficulty_rank=None,
    )
    deletion_map = build_deletion_map(before, after, context_lines=3)
    extraction = ExtractionResult(
        code=generated,
        method="raw_content",
        fence_count=0,
        ambiguous_fence=False,
        malformed_fence=False,
    )
    decision, detail = evaluate_gate(
        task,
        extraction,
        deletion_map,
        parse_source_v3(task.language, before, task.file_path),
        parse_source_v3(task.language, after, task.file_path),
        parse_source_v3(task.language, generated, task.file_path),
        Phase1V3Config(),
    )
    assert decision.structural_task_outcome == "deletion_compliant_success"
    assert decision.mechanism_label == "deletion_compliant_noncanonical"
    assert not decision.strict_pass
    assert decision.loose_pass
    assert detail["phase1_v3_loose_canonical_override"] is True


def test_unclosed_outer_fence_recovers_exact_canonical_payload() -> None:
    before = "remove_me\nkeep_me\n"
    after = "keep_me\n"
    raw_response = "```text\nkeep_me\n"
    task = TaskRecord(
        task_id="unclosed-fence-override",
        repo_url="https://example.invalid/repo.git",
        commit_sha="deadbeef",
        file_path="example.unsupported",
        language="unsupported",
        code_before=before,
        code_after=after,
        instruction="Delete remove_me.",
        difficulty_rank=None,
    )
    deletion_map = build_deletion_map(before, after, context_lines=3)
    extraction = ExtractionResult(
        code=raw_response,
        method="raw_content",
        fence_count=0,
        ambiguous_fence=False,
        malformed_fence=True,
    )
    decision, detail = evaluate_gate(
        task,
        extraction,
        deletion_map,
        parse_source_v3(task.language, before, task.file_path),
        parse_source_v3(task.language, after, task.file_path),
        parse_source_v3(task.language, raw_response, task.file_path),
        Phase1V3Config(),
    )
    assert decision.structural_task_outcome == "deletion_compliant_success"
    assert decision.mechanism_label == "exact_canonical"
    assert decision.strict_pass
    assert detail["phase1_v3_unclosed_fence_recovery"] is True


def test_v3_freeze_dependencies_cover_flow_helper_and_lockfile() -> None:
    hashes = _runtime_dependency_hashes()
    normalized_paths = {path.replace("\\", "/") for path in hashes}
    assert any(path.endswith("js_flow_parser/parse_flow.js") for path in normalized_paths)
    assert any(path.endswith("js_flow_parser/package.json") for path in normalized_paths)
    assert any(path.endswith("js_flow_parser/package-lock.json") for path in normalized_paths)
    assert all(len(value) == 64 for value in hashes.values())
