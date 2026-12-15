#!/usr/bin/env python3
"""Measure deletion-localization overlap between gold and model patches.

For every model configured in `config/failure_matrix_config.json`, and for
every "pure" gold deletion (a deleted line whose normalized text does not
reappear as an added line in the same AST scope of the same file -- see
`filter_by_deleted_lines.analyze_patch`), this script checks whether the
model's patch also:

  - touched the same FILE (any add/modify/delete)
  - touched the same AST SCOPE: the innermost enclosing function/class or
    module scope (any add/modify/delete)
  - deleted the EXACT same source line

Gold and model patches both apply against the same `base_commit`, so
pre-patch source line numbers are directly comparable between them without
fuzzy text matching. Line-level matching uses a positionally-verified hunk
placement (context/removed lines are checked against the actual source, with
a relocation search on mismatch) so that malformed or offset model-patch
hunk headers don't silently corrupt the exact-line comparison.

Each instance is also classified against every configured model's resolved
status (`report.json`, same convention as `export_failure_matrix_excel.py`)
into a task group -- "all_passed" (every model resolved it), "all_failed"
(every model failed it), "mixed", or "unknown" (a model's resolved status
couldn't be read) -- so the elbow curve can be compared across "all tasks",
"all models failed", and "all models passed" subsets.

Outputs (under data/):
  deletion_localization_elbow_detail.csv    - one row per (task_group, instance, model, file, scope)
  deletion_localization_elbow_summary.csv   - one row per (task_group, model) with F/ff/D counts and rates
  deletion_localization_elbow_problem.png   - 1x3 elbow line chart (problem-level): all
    tasks / all models failed / all models passed
  deletion_localization_elbow_unit.png      - 1x3 elbow line chart (unit-level): same
    three columns
  deletion_localization_elbow_problem_all_passed.png - standalone problem-level
    chart for the all-models-passed cohort
  deletion_localization_elbow_unit_all_passed.png - standalone unit-level chart
    for the all-models-passed cohort
  deletion_localization_elbow_unit_all_passed.pdf - title-free, publication-quality
    vector version of the standalone all-models-passed unit-level chart
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "Times New Roman"
import matplotlib.pyplot as plt
from unidiff import PatchSet

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_failure_matrix_excel import (  # noqa: E402
    Config,
    ModelConfig,
    read_config,
    read_resolved,
    report_path_for,
)
from filter_by_deleted_lines import (  # noqa: E402
    SourceFetcher,
    is_comment_or_blank,
    normalize_code_line,
)
from deletion_test_lib import find_patched_file, parse_patch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "failure_matrix_config.json"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "SWE-bench_Verified.jsonl"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / ".source_cache"
DEFAULT_DETAIL_OUTPUT = PROJECT_ROOT / "data" / "deletion_localization_elbow_detail.csv"
DEFAULT_SUMMARY_OUTPUT = PROJECT_ROOT / "data" / "deletion_localization_elbow_summary.csv"
DEFAULT_PROBLEM_PLOT_OUTPUT = PROJECT_ROOT / "data" / "deletion_localization_elbow_problem.png"
DEFAULT_UNIT_PLOT_OUTPUT = PROJECT_ROOT / "data" / "deletion_localization_elbow_unit.png"
DEFAULT_ALL_PASSED_PROBLEM_PLOT_OUTPUT = (
    PROJECT_ROOT / "data" / "deletion_localization_elbow_problem_all_passed.png"
)
DEFAULT_ALL_PASSED_UNIT_PLOT_OUTPUT = (
    PROJECT_ROOT / "data" / "deletion_localization_elbow_unit_all_passed.png"
)
DEFAULT_ALL_PASSED_UNIT_PDF_OUTPUT = (
    PROJECT_ROOT / "data" / "deletion_localization_elbow_unit_all_passed.pdf"
)

# Paper palette and neutrals.
PALETTE = ["#007A5A", "#9A5B00", "#005A8D", "#7A416B", "#202020"]
TEXT_PRIMARY = "#202020"
TEXT_SECONDARY = "#555555"
GRID_COLOR = "#CFCFCF"
BACKGROUND_COLOR = "#F7F7F7"
SPINE_COLOR = "#CFCFCF"
MARKERS = ["o", "s", "^", "D", "*"]
PYTHON_EXTENSIONS = {".py", ".pyw"}
GOLD_DIAGNOSTIC_KEYS = (
    "gold_patch_empty",
    "gold_patch_parse_failed",
    "gold_test_file_excluded",
    "gold_non_python_file_excluded",
    "gold_source_missing",
    "gold_apply_failed",
    "gold_apply_ambiguous",
    "gold_pre_ast_failed",
    "gold_post_ast_failed",
)


def is_test_path(path: str) -> bool:
    """Return True for test files/dirs excluded by the PDB methodology."""
    parts = [part.lower() for part in PurePosixPath(path).parts]
    name = PurePosixPath(path).name.lower()
    if any(part in {"test", "tests", "testing"} for part in parts):
        return True
    if any(part.startswith("test_") or part.endswith("_tests") for part in parts):
        return True
    return name.startswith("test_") or name.endswith("_test.py") or name.endswith("_tests.py")


def is_python_source_path(path: str) -> bool:
    """Return whether path is a non-test Python source path used by this metric."""
    return PurePosixPath(path).suffix in PYTHON_EXTENSIONS and not is_test_path(path)


def strip_diff_prefix(path: str) -> str:
    path = path.rstrip("\r")
    return path[2:] if path.startswith(("a/", "b/")) else path


def source_path_for(patched_file) -> str:
    """Return the base-side path, including for renamed/removed files."""
    source = strip_diff_prefix(patched_file.source_file or "")
    if source and source != "/dev/null":
        return source
    return strip_diff_prefix(patched_file.path or "")


@dataclass(frozen=True)
class ScopeRef:
    kind: str
    qualname: str


MODULE_SCOPE = ScopeRef("module", "<module>")


def build_code_scope_map(source: str) -> dict[int, ScopeRef] | None:
    """Map lines to the deepest function/class/module scope, including decorators."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None

    scope_map: dict[int, ScopeRef] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualname = f"{prefix}.{child.name}" if prefix else child.name
                kind = "class" if isinstance(child, ast.ClassDef) else "function"
                start = min(
                    [child.lineno]
                    + [decorator.lineno for decorator in child.decorator_list]
                )
                end = getattr(child, "end_lineno", child.lineno) or child.lineno
                scope = ScopeRef(kind, qualname)
                for lineno in range(start, end + 1):
                    scope_map[lineno] = scope
                visit(child, qualname)
            else:
                visit(child, prefix)

    visit(tree, "")
    return scope_map


@dataclass
class LocatedChanges:
    post_source: str | None
    removed_lines: list[tuple[int, str]] = field(default_factory=list)
    added_lines: list[tuple[int, str]] = field(default_factory=list)
    # Immutable base-source line -> reconstructed post-source line. Removed
    # lines are intentionally absent.  This lets downstream analyses keep
    # repeated text occurrences distinct instead of matching by text alone.
    pre_to_post: dict[int, int] = field(default_factory=dict)
    apply_status: str = "failed"


@dataclass
class GoldFileDeletions:
    path: str
    pure_lines: list[tuple[int, ScopeRef, str]]
    pre_scope_map: dict[int, ScopeRef]
    pre_lines: list[str]
    gold_apply_status: str


@dataclass
class GoldInstance:
    instance_id: str
    repo: str | None
    base_commit: str | None
    files: dict[str, GoldFileDeletions] = field(default_factory=dict)
    exclusions: Counter[str] = field(default_factory=Counter)


@dataclass
class ModelOverlapResult:
    file_touched: bool
    apply_status: str
    scope_status: str = "not_applicable"
    touched_scopes: set[ScopeRef] = field(default_factory=set)
    removed_linenos: set[int] = field(default_factory=set)


def load_dataset(dataset_path: Path) -> list[dict]:
    records: list[dict] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def compute_gold_instance(record: dict, fetcher: SourceFetcher) -> GoldInstance:
    """Parse eligible gold files into verified, scope-aware pure deletions."""
    instance_id = record["instance_id"]
    repo = record.get("repo")
    base_commit = record.get("base_commit")
    gold = GoldInstance(instance_id=instance_id, repo=repo, base_commit=base_commit)

    patch_text = record.get("patch", "")
    if not patch_text or not str(patch_text).strip():
        gold.exclusions["gold_patch_empty"] += 1
        return gold
    patch, _parse_status = parse_patch(patch_text)
    if patch is None:
        gold.exclusions["gold_patch_parse_failed"] += 1
        return gold

    for patched_file in patch:
        if not any(
            line.is_removed and not is_comment_or_blank(line.value)
            for hunk in patched_file
            for line in hunk
        ):
            continue

        file_path = source_path_for(patched_file)
        if is_test_path(file_path):
            gold.exclusions["gold_test_file_excluded"] += 1
            continue
        if PurePosixPath(file_path).suffix not in PYTHON_EXTENSIONS:
            gold.exclusions["gold_non_python_file_excluded"] += 1
            continue
        if not repo or not base_commit or patched_file.is_added_file:
            gold.exclusions["gold_source_missing"] += 1
            continue
        pre_source = fetcher.fetch(repo, base_commit, file_path)
        if pre_source is None:
            gold.exclusions["gold_source_missing"] += 1
            continue

        pre_lines = pre_source.splitlines(keepends=True)
        located = locate_patch_changes(pre_lines, patched_file)
        if located.post_source is None:
            gold.exclusions[f"gold_apply_{located.apply_status}"] += 1
            continue
        pre_scope_map = build_code_scope_map(pre_source)
        if pre_scope_map is None:
            gold.exclusions["gold_pre_ast_failed"] += 1
            continue
        post_scope_map = build_code_scope_map(located.post_source)
        if post_scope_map is None:
            gold.exclusions["gold_post_ast_failed"] += 1
            continue

        deleted_records: list[tuple[int, ScopeRef, str]] = []
        added_counts: Counter[tuple[ScopeRef, str]] = Counter()

        for lineno, text in located.removed_lines:
            if not is_comment_or_blank(text):
                scope = pre_scope_map.get(lineno, MODULE_SCOPE)
                deleted_records.append((lineno, scope, normalize_code_line(text)))
        for lineno, text in located.added_lines:
            if not is_comment_or_blank(text):
                scope = post_scope_map.get(lineno, MODULE_SCOPE)
                added_counts[(scope, normalize_code_line(text))] += 1

        # Occurrence-level cancellation: each added occurrence of a (scope,
        # normalized-text) key cancels exactly one deleted occurrence of that
        # key, not every occurrence sharing it. Without this, a line deleted
        # 3x and re-added once (e.g. a repeated `return None`, `pass`, or
        # closing delimiter) would incorrectly cancel all 3 deletions instead
        # of leaving 2 as pure.
        remaining_adds = added_counts.copy()
        pure: list[tuple[int, ScopeRef, str]] = []
        for lineno, scope, norm in deleted_records:
            key = (scope, norm)
            if remaining_adds.get(key, 0) > 0:
                remaining_adds[key] -= 1
            else:
                pure.append((lineno, scope, norm))
        if pure:
            gold.files[file_path] = GoldFileDeletions(
                path=file_path,
                pure_lines=pure,
                pre_scope_map=pre_scope_map,
                pre_lines=pre_lines,
                gold_apply_status=located.apply_status,
            )

    return gold


def _lines_match(pre_lines: list[str], pos: int, seq: list[str]) -> bool:
    if pos < 0 or pos + len(seq) > len(pre_lines):
        return False
    return all(pre_lines[pos + k].rstrip("\r\n") == seq[k] for k in range(len(seq)))


def locate_patch_changes(pre_lines: list[str], patched_file) -> LocatedChanges:
    """Verify hunk placement and return pre-removal/post-addition positions."""
    placements: list[tuple[int, object]] = []
    min_pos = 0
    any_relocated = False
    for hunk in patched_file:
        seq = [line.value.rstrip("\r\n") for line in hunk if line.is_context or line.is_removed]
        expected = max(hunk.source_start - 1, 0)
        if not seq:
            pos = max(expected, min_pos)
            if pos > len(pre_lines):
                return LocatedChanges(None, apply_status="failed")
        elif expected >= min_pos and _lines_match(pre_lines, expected, seq):
            pos = expected
        else:
            matches = [
                p
                for p in range(min_pos, len(pre_lines) - len(seq) + 1)
                if _lines_match(pre_lines, p, seq)
            ]
            if len(matches) == 1:
                pos = matches[0]
                any_relocated = True
            elif not matches:
                return LocatedChanges(None, apply_status="failed")
            else:
                return LocatedChanges(None, apply_status="ambiguous")
        placements.append((pos, hunk))
        min_pos = pos + len(seq)

    post_lines: list[str] = []
    removed: list[tuple[int, str]] = []
    added: list[tuple[int, str]] = []
    pre_to_post: dict[int, int] = {}
    pre_cursor = 0
    for pos, hunk in placements:
        for untouched_line in pre_lines[pre_cursor:pos]:
            post_lines.append(untouched_line)
            pre_to_post[pre_cursor + 1] = len(post_lines)
            pre_cursor += 1
        pre_cursor = pos
        for line in hunk:
            if line.is_context:
                post_lines.append(pre_lines[pre_cursor])
                pre_to_post[pre_cursor + 1] = len(post_lines)
                pre_cursor += 1
            elif line.is_removed:
                removed.append((pre_cursor + 1, line.value))
                pre_cursor += 1
            elif line.is_added:
                post_lines.append(line.value)
                added.append((len(post_lines), line.value))
    for untouched_line in pre_lines[pre_cursor:]:
        post_lines.append(untouched_line)
        pre_to_post[pre_cursor + 1] = len(post_lines)
        pre_cursor += 1
    return LocatedChanges(
        post_source="".join(post_lines),
        removed_lines=removed,
        added_lines=added,
        pre_to_post=pre_to_post,
        apply_status="relocated" if any_relocated else "exact",
    )


def _has_real_changes(patched_file) -> bool:
    """Whether a patched-file diff entry carries at least one added/removed line.

    A path match from `find_patched_file` alone isn't a usable change -- a
    rename-only or mode-change-only entry (or an empty hunk) carries no code
    change, so it must not count as the model touching the file.
    """
    return any(line.is_added or line.is_removed for hunk in patched_file for line in hunk)


def analyze_model_overlap(
    gold_file: GoldFileDeletions, model_patch: PatchSet | None
) -> ModelOverlapResult:
    if model_patch is None:
        return ModelOverlapResult(file_touched=False, apply_status="no_model_patch")

    patched_file = find_patched_file(model_patch, gold_file.path)
    if patched_file is None:
        return ModelOverlapResult(file_touched=False, apply_status="file_not_touched")

    if not _has_real_changes(patched_file):
        return ModelOverlapResult(file_touched=False, apply_status="no_op_diff_entry")

    located = locate_patch_changes(gold_file.pre_lines, patched_file)
    if located.post_source is None:
        return ModelOverlapResult(
            file_touched=True,
            apply_status=located.apply_status,
            scope_status="position_unverified",
        )

    removed_linenos = {lineno for lineno, _text in located.removed_lines}
    touched_scopes = {
        gold_file.pre_scope_map.get(lineno, MODULE_SCOPE)
        for lineno in removed_linenos
    }
    post_scope_map = build_code_scope_map(located.post_source)
    if post_scope_map is None:
        scope_status = "post_ast_failed"
    else:
        scope_status = "verified"
        touched_scopes.update(
            post_scope_map.get(lineno, MODULE_SCOPE)
            for lineno, _text in located.added_lines
        )
    # file_touched is already established above from real +/- content, so it
    # stays True here even when apply_status is "failed"/"ambiguous" -- that's
    # a syntactic touch whose positional placement couldn't be verified, kept
    # distinct from verified scope/line overlap (touch_linenos and
    # removed_linenos are empty in that case, so ff2/d2 correctly see no
    # overlap for this file).
    return ModelOverlapResult(
        file_touched=True,
        apply_status=located.apply_status,
        scope_status=scope_status,
        touched_scopes=touched_scopes,
        removed_linenos=removed_linenos,
    )


def model_patch_path(model: ModelConfig, instance_id: str) -> Path:
    return model.root_path / model.layout / instance_id / "patch.diff"


def read_model_patch(model: ModelConfig, instance_id: str) -> tuple[PatchSet | None, str]:
    """Read and parse a model's patch.diff, distinguishing why it may be unusable.

    Status is one of: "missing_file" (no patch.diff on disk), "empty_patch"
    (file exists but is blank/whitespace-only), "parse_failed" (non-empty but
    unparseable as a diff even after header repair), "direct" (parsed as-is),
    or "header_repaired" (parsed only after recovering malformed hunk headers).
    """
    path = model_patch_path(model, instance_id)
    if not path.exists():
        return None, "missing_file"
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return None, "empty_patch"
    patch, parse_status = parse_patch(text)
    if patch is None:
        return None, "parse_failed"
    return patch, parse_status


def new_model_stats() -> dict[str, int]:
    return {
        "F2": 0,
        "ff2": 0,
        "d2": 0,
        "P_file": 0,
        "P_scope": 0,
        "P_line": 0,
        "missing_patch_file": 0,
        "empty_patch": 0,
        "parse_failed": 0,
        "header_repaired": 0,
        "apply_failed": 0,
        "model_post_ast_failed": 0,
    }


def compute_task_groups(gold_instances: list[GoldInstance], config: Config) -> dict[str, str]:
    """Classify each dataset instance by cross-model resolved status.

    "all_passed": every configured model's report.json has resolved=True.
    "all_failed": every configured model's report.json has resolved=False.
    "mixed": every model's resolved status is known, but they disagree.
    "unknown": at least one model's resolved status couldn't be read
    (missing/invalid report.json) -- excluded from all_passed/all_failed
    since we can't confirm every model actually passed/failed.
    """
    groups: dict[str, str] = {}
    for gold in gold_instances:
        statuses = [
            read_resolved(report_path_for(model, gold.instance_id), gold.instance_id)
            for model in config.models
        ]
        if any(status is None for status in statuses):
            groups[gold.instance_id] = "unknown"
        elif all(status is True for status in statuses):
            groups[gold.instance_id] = "all_passed"
        elif all(status is False for status in statuses):
            groups[gold.instance_id] = "all_failed"
        else:
            groups[gold.instance_id] = "mixed"
    return groups


def aggregate_group(
    gold_instances: list[GoldInstance],
    config: Config,
    patch_cache: dict[str, dict[str, tuple[PatchSet | None, str]]],
    overlap_cache: dict[str, dict[str, dict[str, ModelOverlapResult]]],
    task_group: str,
    instance_filter: set[str] | None,
) -> tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str], list[dict]]:
    """Aggregate F/ff/D/P and per-model overlap stats over a subset of instances.

    instance_filter=None means every instance with >=1 gold pure deletion
    (the unrestricted "all" group); otherwise only instances whose id is in
    the filter set are considered. Reuses patch_cache/overlap_cache computed
    once for every instance, so this only redoes cheap aggregation -- not the
    expensive patch parsing/positional-matching -- once per task group.
    """
    selected = [
        gold
        for gold in gold_instances
        if instance_filter is None or gold.instance_id in instance_filter
    ]
    relevant = [gold for gold in selected if gold.files]
    gold_diagnostics: Counter[str] = Counter()
    for gold in selected:
        gold_diagnostics.update(gold.exclusions)

    F = ff = D = P = 0
    for gold in relevant:
        P += 1
        F += len(gold.files)
        for gf in gold.files.values():
            scopes = {scope for _, scope, _ in gf.pure_lines}
            ff += len(scopes)
            D += len(gf.pure_lines)

    detail_rows: list[dict] = []
    summary_stats = {model.model_name: new_model_stats() for model in config.models}

    for model in config.models:
        stats = summary_stats[model.model_name]
        for gold in relevant:
            patch_status = patch_cache[model.model_name][gold.instance_id][1]
            if patch_status == "missing_file":
                stats["missing_patch_file"] += 1
            elif patch_status == "empty_patch":
                stats["empty_patch"] += 1
            elif patch_status == "parse_failed":
                stats["parse_failed"] += 1
            elif patch_status == "header_repaired":
                stats["header_repaired"] += 1

            instance_file_touch = False
            instance_scope_touch = False
            instance_line_touch = False

            for file_path, gf in gold.files.items():
                overlap = overlap_cache[model.model_name][gold.instance_id][file_path]
                if overlap.apply_status in ("failed", "ambiguous"):
                    stats["apply_failed"] += 1
                if overlap.scope_status == "post_ast_failed":
                    stats["model_post_ast_failed"] += 1
                if overlap.file_touched:
                    stats["F2"] += 1
                    instance_file_touch = True

                scopes_by_line: dict[ScopeRef, list[int]] = {}
                for lineno, scope, _norm in gf.pure_lines:
                    scopes_by_line.setdefault(scope, []).append(lineno)

                for scope, linenos in scopes_by_line.items():
                    scope_touched = scope in overlap.touched_scopes
                    if scope_touched:
                        stats["ff2"] += 1
                        instance_scope_touch = True
                    matched = sum(1 for ln in linenos if ln in overlap.removed_linenos)
                    stats["d2"] += matched
                    if matched > 0:
                        instance_line_touch = True

                    detail_rows.append(
                        {
                            "task_group": task_group,
                            "instance_id": gold.instance_id,
                            "model": model.model_name,
                            "file": file_path,
                            "gold_eligibility_status": "eligible",
                            "scope_kind": scope.kind,
                            "scope": scope.qualname,
                            "gold_pure_deletion_lines": len(linenos),
                            "file_touched": int(overlap.file_touched),
                            "scope_touched": int(scope_touched),
                            "exact_lines_matched": matched,
                            "gold_apply_status": gf.gold_apply_status,
                            "apply_status": overlap.apply_status,
                            "model_scope_status": overlap.scope_status,
                        }
                    )

            if instance_file_touch:
                stats["P_file"] += 1
            if instance_scope_touch:
                stats["P_scope"] += 1
            if instance_line_touch:
                stats["P_line"] += 1

    return F, ff, D, P, summary_stats, gold_diagnostics, detail_rows


def run_analysis(
    config: Config, dataset_records: list[dict], fetcher: SourceFetcher
) -> tuple[
    list[GoldInstance],
    list[dict],
    dict[str, str],
    dict[str, tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str]]],
]:
    """Run the full analysis, then aggregate it for the "all"/"all_failed"/"all_passed" task groups.

    Returns (gold_instances, detail_rows, task_groups, group_results):
      - detail_rows covers all three groups combined (tagged by task_group).
      - task_groups maps instance_id -> "all_passed"/"all_failed"/"mixed"/"unknown".
      - group_results maps each group to totals, model stats, and gold diagnostics.
    """
    gold_instances = [compute_gold_instance(record, fetcher) for record in dataset_records]

    # Expensive per-(model, instance, file) work happens exactly once here;
    # aggregate_group() below reuses it for every task group.
    patch_cache: dict[str, dict[str, tuple[PatchSet | None, str]]] = {}
    overlap_cache: dict[str, dict[str, dict[str, ModelOverlapResult]]] = {}
    for model in config.models:
        patch_cache[model.model_name] = {}
        overlap_cache[model.model_name] = {}
        for gold in gold_instances:
            if not gold.files:
                continue
            model_patch, patch_status = read_model_patch(model, gold.instance_id)
            patch_cache[model.model_name][gold.instance_id] = (model_patch, patch_status)
            overlap_cache[model.model_name][gold.instance_id] = {
                file_path: analyze_model_overlap(gf, model_patch)
                for file_path, gf in gold.files.items()
            }

    task_groups = compute_task_groups(gold_instances, config)
    all_failed_ids = {iid for iid, group in task_groups.items() if group == "all_failed"}
    all_passed_ids = {iid for iid, group in task_groups.items() if group == "all_passed"}

    group_results: dict[
        str, tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str]]
    ] = {}
    detail_rows: list[dict] = []
    for group_name, instance_filter in (
        ("all", None),
        ("all_failed", all_failed_ids),
        ("all_passed", all_passed_ids),
    ):
        F, ff, D, P, summary_stats, gold_diagnostics, group_detail_rows = aggregate_group(
            gold_instances, config, patch_cache, overlap_cache, group_name, instance_filter
        )
        group_results[group_name] = (F, ff, D, P, summary_stats, gold_diagnostics)
        detail_rows.extend(group_detail_rows)

    return gold_instances, detail_rows, task_groups, group_results


def write_detail_csv(detail_rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task_group",
        "instance_id",
        "model",
        "file",
        "gold_eligibility_status",
        "scope_kind",
        "scope",
        "gold_pure_deletion_lines",
        "file_touched",
        "scope_touched",
        "exact_lines_matched",
        "gold_apply_status",
        "apply_status",
        "model_scope_status",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detail_rows)


def rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def write_summary_csv(
    config: Config,
    group_results: dict[
        str, tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str]]
    ],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task_group",
        "model",
        "F",
        "F2",
        "F2_rate",
        "ff",
        "ff2",
        "ff2_rate",
        "D",
        "d2",
        "d2_rate",
        "P",
        "P_file",
        "P_file_rate",
        "P_scope",
        "P_scope_rate",
        "P_line",
        "P_line_rate",
        "missing_patch_file_count",
        "empty_patch_count",
        "parse_failed_count",
        "header_repaired_count",
        "apply_failed_count",
        "model_post_ast_failed_count",
        *[f"{key}_count" for key in GOLD_DIAGNOSTIC_KEYS],
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for group_name in ("all", "all_failed", "all_passed"):
            F, ff, D, P, summary_stats, gold_diagnostics = group_results[group_name]
            for model in config.models:
                stats = summary_stats[model.model_name]
                writer.writerow(
                    {
                        "task_group": group_name,
                        "model": model.model_name,
                        "F": F,
                        "F2": stats["F2"],
                        "F2_rate": rate(stats["F2"], F),
                        "ff": ff,
                        "ff2": stats["ff2"],
                        "ff2_rate": rate(stats["ff2"], ff),
                        "D": D,
                        "d2": stats["d2"],
                        "d2_rate": rate(stats["d2"], D),
                        "P": P,
                        "P_file": stats["P_file"],
                        "P_file_rate": rate(stats["P_file"], P),
                        "P_scope": stats["P_scope"],
                        "P_scope_rate": rate(stats["P_scope"], P),
                        "P_line": stats["P_line"],
                        "P_line_rate": rate(stats["P_line"], P),
                        "missing_patch_file_count": stats["missing_patch_file"],
                        "empty_patch_count": stats["empty_patch"],
                        "parse_failed_count": stats["parse_failed"],
                        "header_repaired_count": stats["header_repaired"],
                        "apply_failed_count": stats["apply_failed"],
                        "model_post_ast_failed_count": stats["model_post_ast_failed"],
                        **{
                            f"{key}_count": gold_diagnostics.get(key, 0)
                            for key in GOLD_DIAGNOSTIC_KEYS
                        },
                    }
                )


def plot_elbow_level(
    config: Config,
    group_results: dict[
        str, tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str]]
    ],
    level: str,
    output_path: Path,
) -> None:
    """Render a 1x3 row of elbow panels (All tasks / All models failed / All models passed)
    for one level: "problem" (P_file/P_scope/P_line as % of P) or "unit"
    (F2/ff2/d2 as % of F/ff/D). Kept as two separate figures rather than one
    2x3 grid so each is legible on its own.
    """
    models = [model.model_name for model in config.models]
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(models)}
    markers = {name: MARKERS[i % len(MARKERS)] for i, name in enumerate(models)}
    stages = ["File", "Scope", "Line"]
    x = list(range(len(stages)))

    columns = (
        ("all", "All tasks"),
        ("all_failed", "All models failed"),
        ("all_passed", "All models passed"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    fig.patch.set_facecolor(BACKGROUND_COLOR)

    for col_idx, (group_key, group_title) in enumerate(columns):
        F, ff, D, P, summary_stats, _gold_diagnostics = group_results[group_key]
        if level == "problem":
            keys = ("P_file", "P_scope", "P_line")
            denom: int | None = P
            title = f"{group_title} (P={P})"
        else:
            keys = ("F2", "ff2", "d2")
            denom = None
            title = f"{group_title} (F={F}, scopes={ff}, D={D})"
        unit_denoms = {"F2": F, "ff2": ff, "d2": D}

        ax = axes[col_idx]
        for name in models:
            stats = summary_stats[name]
            if denom is not None:
                ys = [100.0 * stats[k] / denom if denom else 0.0 for k in keys]
            else:
                ys = [100.0 * stats[k] / unit_denoms[k] if unit_denoms[k] else 0.0 for k in keys]
            ax.plot(
                x,
                ys,
                color=colors[name],
                marker=markers[name],
                markersize=8,
                linewidth=2,
                solid_capstyle="round",
                label=name,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(stages, color=TEXT_PRIMARY)
        if col_idx == 0:
            ax.set_ylabel("Overlap rate (%)", color=TEXT_SECONDARY)
        ax.set_ylim(0, 105)
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE_COLOR)
        ax.spines["bottom"].set_color(SPINE_COLOR)
        ax.tick_params(colors=TEXT_SECONDARY)
        ax.set_facecolor(BACKGROUND_COLOR)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(models),
        frameon=False,
        bbox_to_anchor=(0.5, 0.90),
        fontsize=9,
    )
    level_label = "Problem-level" if level == "problem" else "Unit-level (files / scopes / lines)"
    fig.suptitle(
        f"Deletion localization elbow -- {level_label}: file -> scope -> exact line",
        color=TEXT_PRIMARY,
        fontsize=13,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_all_passed_level(
    config: Config,
    group_results: dict[
        str, tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str]]
    ],
    level: str,
    output_path: Path,
    pdf_output_path: Path | None = None,
) -> None:
    """Render one count-free-title elbow chart for the all-passed cohort."""
    F, ff, D, P, summary_stats, _gold_diagnostics = group_results["all_passed"]
    models = [model.model_name for model in config.models]
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(models)}
    markers = {name: MARKERS[i % len(MARKERS)] for i, name in enumerate(models)}
    stages = ["File", "Scope", "Line"]
    x = list(range(len(stages)))

    if level == "problem":
        keys = ("P_file", "P_scope", "P_line")
        denominators = (P, P, P)
        level_label = "Problem-level"
    elif level == "unit":
        keys = ("F2", "ff2", "d2")
        denominators = (F, ff, D)
        level_label = "Unit-level"
    else:
        raise ValueError(f"Unknown plot level: {level}")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    values_by_stage: list[list[float]] = [[] for _stage in stages]
    for name in models:
        stats = summary_stats[name]
        ys = [
            100.0 * stats[key] / denominator if denominator else 0.0
            for key, denominator in zip(keys, denominators)
        ]
        for stage_values, value in zip(values_by_stage, ys):
            stage_values.append(value)
        ax.plot(
            x,
            ys,
            color=colors[name],
            marker=markers[name],
            markersize=8,
            linewidth=2,
            solid_capstyle="round",
            label=name,
        )

    for stage_index, stage_values in enumerate(values_by_stage):
        highest = max(stage_values)
        lowest = min(stage_values)
        ax.annotate(
            f"High {highest:.1f}%",
            (stage_index, highest),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=16,
            color=TEXT_PRIMARY,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": BACKGROUND_COLOR, "edgecolor": "none"},
        )
        ax.annotate(
            f"Low {lowest:.1f}%",
            (stage_index, lowest),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=16,
            color=TEXT_SECONDARY,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": BACKGROUND_COLOR, "edgecolor": "none"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(stages, color=TEXT_PRIMARY, fontsize=16)
    ax.set_ylabel("Overlap rate (%)", color=TEXT_SECONDARY, fontsize=16)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=16)
    ax.set_facecolor(BACKGROUND_COLOR)
    ax.legend(frameon=False, fontsize=16, loc="lower left")
    if level != "unit":
        fig.suptitle(
            f"Deletion localization elbow -- {level_label}",
            color="#0b0b0b",
            fontsize=13,
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    if pdf_output_path is not None:
        pdf_output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            pdf_output_path,
            format="pdf",
            dpi=600,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not fetch sources from GitHub; use only cached files.",
    )
    parser.add_argument("--detail-output", type=Path, default=DEFAULT_DETAIL_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument("--problem-plot-output", type=Path, default=DEFAULT_PROBLEM_PLOT_OUTPUT)
    parser.add_argument("--unit-plot-output", type=Path, default=DEFAULT_UNIT_PLOT_OUTPUT)
    parser.add_argument(
        "--all-passed-problem-plot-output",
        type=Path,
        default=DEFAULT_ALL_PASSED_PROBLEM_PLOT_OUTPUT,
    )
    parser.add_argument(
        "--all-passed-unit-plot-output",
        type=Path,
        default=DEFAULT_ALL_PASSED_UNIT_PLOT_OUTPUT,
    )
    parser.add_argument(
        "--all-passed-unit-pdf-output",
        type=Path,
        default=DEFAULT_ALL_PASSED_UNIT_PDF_OUTPUT,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    dataset_records = load_dataset(args.dataset)
    fetcher = SourceFetcher(args.cache_dir, offline=args.offline)

    gold_instances, detail_rows, task_groups, group_results = run_analysis(
        config, dataset_records, fetcher
    )

    write_detail_csv(detail_rows, args.detail_output)
    write_summary_csv(config, group_results, args.summary_output)
    plot_elbow_level(config, group_results, "problem", args.problem_plot_output)
    plot_elbow_level(config, group_results, "unit", args.unit_plot_output)
    plot_all_passed_level(
        config, group_results, "problem", args.all_passed_problem_plot_output
    )
    plot_all_passed_level(
        config,
        group_results,
        "unit",
        args.all_passed_unit_plot_output,
        args.all_passed_unit_pdf_output,
    )

    group_counts = Counter(task_groups.values())
    F_all, ff_all, D_all, P_all, _, gold_diagnostics_all = group_results["all"]
    print(f"Dataset records: {len(dataset_records)}")
    print(f"Problems with >=1 pure gold deletion (P): {P_all}")
    print(f"Files with pure gold deletion (F): {F_all}")
    print(f"AST scopes (function/class/module) with pure gold deletion (ff): {ff_all}")
    print(f"Total pure gold deletion lines (D): {D_all}")
    print(
        f"Task-group breakdown of all {len(dataset_records)} dataset problems: "
        f"all_passed={group_counts['all_passed']} all_failed={group_counts['all_failed']} "
        f"mixed={group_counts['mixed']} unknown={group_counts['unknown']}"
    )
    print(f"Source fetch failures (excluded): {fetcher.failures}")
    print(
        "Gold eligibility diagnostics: "
        + " ".join(f"{key}={gold_diagnostics_all.get(key, 0)}" for key in GOLD_DIAGNOSTIC_KEYS)
    )

    for group_name in ("all", "all_failed", "all_passed"):
        F, ff, D, P, summary_stats, _gold_diagnostics = group_results[group_name]
        print(f"\n[{group_name}] P={P} F={F} ff={ff} D={D}")
        for model in config.models:
            stats = summary_stats[model.model_name]
            print(
                f"  {model.model_name:16s} "
                f"F2={stats['F2']:4d}/{F} ff2={stats['ff2']:4d}/{ff} d2={stats['d2']:4d}/{D} | "
                f"missing_file={stats['missing_patch_file']} empty_patch={stats['empty_patch']} "
                f"parse_failed={stats['parse_failed']} header_repaired={stats['header_repaired']} "
                f"apply_failed={stats['apply_failed']} post_ast_failed={stats['model_post_ast_failed']}"
            )

    print(f"\nWrote detail CSV: {args.detail_output}")
    print(f"Wrote summary CSV: {args.summary_output}")
    print(f"Wrote problem-level elbow plot: {args.problem_plot_output}")
    print(f"Wrote unit-level elbow plot: {args.unit_plot_output}")
    print(f"Wrote all-passed problem-level plot: {args.all_passed_problem_plot_output}")
    print(f"Wrote all-passed unit-level plot: {args.all_passed_unit_plot_output}")
    print(f"Wrote all-passed unit-level PDF: {args.all_passed_unit_pdf_output}")


if __name__ == "__main__":
    main()
