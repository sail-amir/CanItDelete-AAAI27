#!/usr/bin/env python3
"""Calculate position-verified deletion precision and recall by task cohort.

The human SWE-bench patch is the reference and each model ``patch.diff`` is a
candidate.  This calculator reuses the deletion-localization elbow machinery:

* only non-test Python source files are eligible;
* gold deletions are occurrence-aware "pure" deletions in an AST scope;
* gold and model hunks are verified against the same ``base_commit`` source;
* an exact match is the same source-file path and original base line number.

Tasks are grouped as ``all_passed`` when every configured model resolved them,
``all_failed`` when none did, ``mixed`` when known outcomes disagree, and
``unknown`` when any outcome is unavailable.  Only the first two cohorts are
summarized.  Similarity never determines task outcome.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from export_failure_matrix_excel import (
    DEFAULT_CONFIG_PATH,
    ModelConfig,
    read_config,
    read_resolved,
    report_path_for,
)
from export_localization_elbow import (
    MODULE_SCOPE,
    GoldInstance,
    ScopeRef,
    build_code_scope_map,
    compute_gold_instance,
    is_python_source_path,
    is_test_path,
    locate_patch_changes,
    read_model_patch,
    source_path_for,
)
from filter_by_deleted_lines import SourceFetcher, is_comment_or_blank, normalize_code_line


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "SWE-bench_Verified.jsonl"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / ".source_cache"
DEFAULT_DETAIL_OUTPUT = PROJECT_ROOT / "data" / "deletion_precision_recall_by_problem.csv"
DEFAULT_SUMMARY_OUTPUT = PROJECT_ROOT / "data" / "deletion_precision_recall_summary.csv"

MODEL_DISPLAY_NAMES = {
    "glm-4_6": "GLM-4.6",
    "gpt5": "GPT-5",
    "kimi_k2": "Kimi-K2",
    "opus-4_5": "Opus-4.5",
    "SalesForce_Sage": "Salesforce SAGE",
}
NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}

Coordinate = tuple[str, int]
GOLD_TECHNICAL_EXCLUSIONS = {
    "gold_patch_parse_failed",
    "gold_source_missing",
    "gold_apply_failed",
    "gold_apply_ambiguous",
    "gold_pre_ast_failed",
    "gold_post_ast_failed",
}


@dataclass(frozen=True)
class DeletionLocation:
    """One deletion identified by its immutable base-source coordinate."""

    file: str
    line: int
    scope: ScopeRef
    normalized_text: str

    @property
    def coordinate(self) -> Coordinate:
        return self.file, self.line

    def as_dict(self) -> dict[str, object]:
        return {
            "file": self.file,
            "line": self.line,
            "scope_kind": self.scope.kind,
            "scope": self.scope.qualname,
            "normalized_text": self.normalized_text,
        }


@dataclass
class ModelDeletionResult:
    """Verified model deletions and file-level eligibility diagnostics."""

    locations: dict[Coordinate, DeletionLocation] = field(default_factory=dict)
    verification_status: str = "verified"
    diagnostics: Counter[str] = field(default_factory=Counter)


def read_dataset(dataset_path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    with dataset_path.open("r", encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {dataset_path}: {error}") from error
            instance_id = record.get("instance_id")
            patch = record.get("patch")
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(f"Missing instance_id on line {line_number} of {dataset_path}")
            if instance_id in seen:
                raise ValueError(f"Duplicate instance_id {instance_id!r} in {dataset_path}")
            if not isinstance(patch, str):
                raise ValueError(f"Missing patch for {instance_id!r} in {dataset_path}")
            seen.add(instance_id)
            records.append(record)
    return records


def outcome_label(resolved: bool | None) -> str:
    if resolved is True:
        return "PASS"
    if resolved is False:
        return "FAIL"
    return "UNKNOWN"


def classify_task_group(resolved_values: Iterable[bool | None]) -> str:
    """Classify a task using every configured model's evaluation outcome."""
    values = list(resolved_values)
    if not values or any(value is None for value in values):
        return "unknown"
    if all(value is True for value in values):
        return "all_passed"
    if all(value is False for value in values):
        return "all_failed"
    return "mixed"


def gold_locations(gold: GoldInstance) -> dict[Coordinate, DeletionLocation]:
    """Flatten elbow gold units into exact base-source coordinates."""
    locations: dict[Coordinate, DeletionLocation] = {}
    for gold_file in gold.files.values():
        for line, scope, normalized_text in gold_file.pure_lines:
            location = DeletionLocation(gold_file.path, line, scope, normalized_text)
            locations[location.coordinate] = location
    return locations


def gold_verification_status(gold: GoldInstance) -> str:
    """Return whether the complete relevant gold reference is safe to score."""
    if any(gold.exclusions.get(key, 0) for key in GOLD_TECHNICAL_EXCLUSIONS):
        return "unverified"
    if not gold.files:
        return "no_pure_gold_deletions"
    return "verified"


def _patched_file_has_code_deletion(patched_file) -> bool:
    return any(
        line.is_removed and not is_comment_or_blank(line.value)
        for hunk in patched_file
        for line in hunk
    )


def extract_model_deletions(
    model_patch,
    patch_status: str,
    repo: str | None,
    base_commit: str | None,
    fetcher: SourceFetcher,
) -> ModelDeletionResult:
    """Locate all eligible model deletions at verified base-source positions.

    Unlike the elbow overlap pass, this scans every model-deleted non-test
    Python file.  Deletions in files absent from the gold patch therefore stay
    in the candidate denominator and correctly count as false positives.
    """
    if patch_status == "missing_file":
        return ModelDeletionResult(verification_status="missing_patch")
    if patch_status == "parse_failed":
        return ModelDeletionResult(verification_status="parse_failed")
    if model_patch is None:
        # An existing empty patch is a verified candidate with zero deletions.
        return ModelDeletionResult(verification_status="verified")

    result = ModelDeletionResult()
    for patched_file in model_patch:
        if not _patched_file_has_code_deletion(patched_file):
            continue

        file_path = source_path_for(patched_file)
        if not is_python_source_path(file_path):
            if is_test_path(file_path):
                result.diagnostics["test_file_excluded"] += 1
            else:
                result.diagnostics["non_python_file_excluded"] += 1
            continue

        if not repo or not base_commit or patched_file.is_added_file:
            result.diagnostics["source_missing"] += 1
            continue
        pre_source = fetcher.fetch(repo, base_commit, file_path)
        if pre_source is None:
            result.diagnostics["source_missing"] += 1
            continue

        pre_scope_map = build_code_scope_map(pre_source)
        if pre_scope_map is None:
            result.diagnostics["pre_ast_failed"] += 1
            continue

        located = locate_patch_changes(pre_source.splitlines(keepends=True), patched_file)
        if located.post_source is None:
            result.diagnostics[f"apply_{located.apply_status}"] += 1
            continue

        for line_number, text in located.removed_lines:
            if is_comment_or_blank(text):
                continue
            scope = pre_scope_map.get(line_number, MODULE_SCOPE)
            location = DeletionLocation(
                file=file_path,
                line=line_number,
                scope=scope,
                normalized_text=normalize_code_line(text),
            )
            result.locations[location.coordinate] = location

    technical_failures = sum(
        count
        for key, count in result.diagnostics.items()
        if key in {"source_missing", "pre_ast_failed", "apply_failed", "apply_ambiguous"}
    )
    if technical_failures:
        result.verification_status = "unverified"
    return result


def metric_status(gold_status: str, model_status: str) -> str:
    if gold_status == "unverified":
        return "gold_unverified"
    if gold_status == "no_pure_gold_deletions":
        return "no_pure_gold_deletions"
    if model_status == "missing_patch":
        return "model_missing_patch"
    if model_status == "parse_failed":
        return "model_parse_failed"
    if model_status == "unverified":
        return "model_unverified"
    return "eligible"


def precision_recall_counts(
    gold: dict[Coordinate, DeletionLocation],
    model: dict[Coordinate, DeletionLocation],
) -> tuple[int, int, int, float, float]:
    """Return matched/missed/extra counts and exact-position precision/recall."""
    gold_coordinates = set(gold)
    model_coordinates = set(model)
    matched = len(gold_coordinates & model_coordinates)
    missed = len(gold_coordinates - model_coordinates)
    extra = len(model_coordinates - gold_coordinates)
    precision = matched / len(model_coordinates) if model_coordinates else 0.0
    recall = matched / len(gold_coordinates) if gold_coordinates else 0.0
    return matched, missed, extra, precision, recall


def serialize_locations(locations: Iterable[DeletionLocation]) -> str:
    ordered = sorted(locations, key=lambda item: (item.file, item.line))
    return json.dumps([location.as_dict() for location in ordered], ensure_ascii=False)


def build_detail_rows(
    dataset_records: Iterable[dict[str, object]],
    models: Iterable[ModelConfig],
    fetcher: SourceFetcher,
) -> list[dict[str, object]]:
    """Build one position-verified metric row per dataset problem and model."""
    model_list = list(models)
    rows: list[dict[str, object]] = []

    for record in dataset_records:
        instance_id = str(record["instance_id"])
        repo = record.get("repo") if isinstance(record.get("repo"), str) else None
        base_commit = (
            record.get("base_commit") if isinstance(record.get("base_commit"), str) else None
        )
        resolved_by_model = {
            model.model_name: read_resolved(report_path_for(model, instance_id), instance_id)
            for model in model_list
        }
        task_group = classify_task_group(resolved_by_model.values())

        gold = compute_gold_instance(record, fetcher)
        gold_status = gold_verification_status(gold)
        reference = gold_locations(gold)
        gold_scope_count = len({location.scope for location in reference.values()})

        for model in model_list:
            resolved = resolved_by_model[model.model_name]
            model_patch, patch_status = read_model_patch(model, instance_id)
            candidate_result = extract_model_deletions(
                model_patch, patch_status, repo, base_commit, fetcher
            )
            status = metric_status(gold_status, candidate_result.verification_status)
            eligible = status == "eligible"

            if eligible:
                matched, missed, extra, precision, recall = precision_recall_counts(
                    reference, candidate_result.locations
                )
                matched_locations = [
                    reference[coordinate]
                    for coordinate in reference.keys() & candidate_result.locations.keys()
                ]
                metric_values: dict[str, object] = {
                    "model_deleted": len(candidate_result.locations),
                    "matched_deleted": matched,
                    "missed_deleted": missed,
                    "extra_deleted": extra,
                    "model_scope_count": len(
                        {location.scope for location in candidate_result.locations.values()}
                    ),
                    "deletion_precision": precision,
                    "deletion_recall": recall,
                    "model_deletion_locations": serialize_locations(
                        candidate_result.locations.values()
                    ),
                    "matched_deletion_locations": serialize_locations(matched_locations),
                }
            else:
                metric_values = {
                    "model_deleted": "",
                    "matched_deleted": "",
                    "missed_deleted": "",
                    "extra_deleted": "",
                    "model_scope_count": "",
                    "deletion_precision": "",
                    "deletion_recall": "",
                    "model_deletion_locations": "",
                    "matched_deletion_locations": "",
                }

            rows.append(
                {
                    "instance_id": instance_id,
                    "repo": repo or "",
                    "base_commit": base_commit or "",
                    "task_group": task_group,
                    "model": model.model_name,
                    "status": outcome_label(resolved),
                    "resolved": "" if resolved is None else str(resolved).lower(),
                    "patch_status": patch_status,
                    "gold_verification_status": gold_status,
                    "model_verification_status": candidate_result.verification_status,
                    "metric_status": status,
                    "included_in_summary": int(eligible),
                    "gold_deleted": len(reference),
                    "gold_scope_count": gold_scope_count,
                    **metric_values,
                    "gold_exclusions": json.dumps(dict(gold.exclusions), sort_keys=True),
                    "model_diagnostics": json.dumps(
                        dict(candidate_result.diagnostics), sort_keys=True
                    ),
                    "gold_deletion_locations": serialize_locations(reference.values()),
                }
            )
    return rows


def _mean(values: list[float]) -> float | str:
    return statistics.fmean(values) if values else ""


def _median(values: list[float]) -> float | str:
    return statistics.median(values) if values else ""


def build_summary(detail_rows: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate exact-position metrics for all-passed/all-failed cohorts."""
    detail = list(detail_rows)
    model_names = list(dict.fromkeys(str(row["model"]) for row in detail))
    summary: list[dict[str, object]] = []

    for model_name in model_names:
        model_rows = [row for row in detail if row["model"] == model_name]
        for group_name in ("all_passed", "all_failed"):
            cohort = [row for row in model_rows if row["task_group"] == group_name]
            eligible = [row for row in cohort if row["included_in_summary"] == 1]
            precision_values = [float(row["deletion_precision"]) for row in eligible]
            recall_values = [float(row["deletion_recall"]) for row in eligible]
            status_counts = Counter(str(row["metric_status"]) for row in cohort)
            summary.append(
                {
                    "model": model_name,
                    "outcome_group": group_name,
                    "cohort_problem_count": len(cohort),
                    "eligible_problem_count": len(eligible),
                    "excluded_problem_count": len(cohort) - len(eligible),
                    "total_gold_deletions": sum(int(row["gold_deleted"]) for row in eligible),
                    "total_model_deletions": sum(int(row["model_deleted"]) for row in eligible),
                    "total_matched_deletions": sum(
                        int(row["matched_deleted"]) for row in eligible
                    ),
                    "mean_deletion_precision": _mean(precision_values),
                    "median_deletion_precision": _median(precision_values),
                    "mean_deletion_recall": _mean(recall_values),
                    "median_deletion_recall": _median(recall_values),
                    "no_pure_gold_deletions_count": status_counts[
                        "no_pure_gold_deletions"
                    ],
                    "gold_unverified_count": status_counts["gold_unverified"],
                    "model_missing_patch_count": status_counts["model_missing_patch"],
                    "model_parse_failed_count": status_counts["model_parse_failed"],
                    "model_unverified_count": status_counts["model_unverified"],
                }
            )
    return summary


DETAIL_FIELDS = [
    "instance_id",
    "repo",
    "base_commit",
    "task_group",
    "model",
    "status",
    "resolved",
    "patch_status",
    "gold_verification_status",
    "model_verification_status",
    "metric_status",
    "included_in_summary",
    "gold_deleted",
    "model_deleted",
    "matched_deleted",
    "missed_deleted",
    "extra_deleted",
    "gold_scope_count",
    "model_scope_count",
    "deletion_precision",
    "deletion_recall",
    "gold_exclusions",
    "model_diagnostics",
    "gold_deletion_locations",
    "model_deletion_locations",
    "matched_deletion_locations",
]

SUMMARY_FIELDS = [
    "model",
    "outcome_group",
    "cohort_problem_count",
    "eligible_problem_count",
    "excluded_problem_count",
    "total_gold_deletions",
    "total_model_deletions",
    "total_matched_deletions",
    "mean_deletion_precision",
    "median_deletion_precision",
    "mean_deletion_recall",
    "median_deletion_recall",
    "no_pure_gold_deletions_count",
    "gold_unverified_count",
    "model_missing_patch_count",
    "model_parse_failed_count",
    "model_unverified_count",
]


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_percentage(value: object) -> str:
    """Format a ratio as a one-decimal percentage for the CLI table."""
    return "n/a" if value == "" else f"{float(value) * 100:.1f}%"


def _cohort_size_label(
    summary_rows: list[dict[str, object]], outcome_group: str
) -> str:
    """Describe the eligible per-model sample size used by a cohort."""
    sizes = sorted(
        {
            int(row["eligible_problem_count"])
            for row in summary_rows
            if row["outcome_group"] == outcome_group
        }
    )
    if not sizes:
        return "n = 0"
    if len(sizes) == 1:
        return f"n = {sizes[0]}"
    return f"n = {sizes[0]}-{sizes[-1]} across models"


def render_summary_table(
    summary_rows: Iterable[dict[str, object]], configured_model_count: int
) -> str:
    """Render mean precision/recall with grouped failed/solved columns."""
    rows = list(summary_rows)
    model_names = list(dict.fromkeys(str(row["model"]) for row in rows))
    display_names = {
        name: MODEL_DISPLAY_NAMES.get(name, name) for name in model_names
    }
    by_model_and_group = {
        (str(row["model"]), str(row["outcome_group"])): row for row in rows
    }

    model_width = max([len("Model"), *(len(name) for name in display_names.values())])
    precision_width = len("Precision")
    recall_width = len("Recall")
    group_width = precision_width + 2 + recall_width
    group_gap = "    "
    left_gap = "  "
    model_count = NUMBER_WORDS.get(configured_model_count, str(configured_model_count))
    failed_heading = f"Failed by all {model_count}"
    solved_heading = f"Solved by all {model_count}"
    group_width = max(group_width, len(failed_heading), len(solved_heading))

    def group_columns(precision: str, recall: str) -> str:
        columns = f"{precision:>{precision_width}}  {recall:>{recall_width}}"
        return columns.center(group_width)

    indent = " " * (model_width + len(left_gap))
    lines = [
        "Mean per-task deletion precision and recall",
        "",
        indent
        + failed_heading.center(group_width)
        + group_gap
        + solved_heading.center(group_width),
        indent
        + f"({_cohort_size_label(rows, 'all_failed')})".center(group_width)
        + group_gap
        + f"({_cohort_size_label(rows, 'all_passed')})".center(group_width),
        indent + "-" * group_width + group_gap + "-" * group_width,
        f"{'Model':<{model_width}}{left_gap}"
        + group_columns("Precision", "Recall")
        + group_gap
        + group_columns("Precision", "Recall"),
    ]
    rule = "-" * len(lines[-1])
    lines.append(rule)

    for model_name in model_names:
        failed = by_model_and_group.get((model_name, "all_failed"), {})
        passed = by_model_and_group.get((model_name, "all_passed"), {})
        lines.append(
            f"{display_names[model_name]:<{model_width}}{left_gap}"
            + group_columns(
                format_percentage(failed.get("mean_deletion_precision", "")),
                format_percentage(failed.get("mean_deletion_recall", "")),
            )
            + group_gap
            + group_columns(
                format_percentage(passed.get("mean_deletion_precision", "")),
                format_percentage(passed.get("mean_deletion_recall", "")),
            )
        )

    lines.append(rule)
    return "\n".join(lines)


def run(args: argparse.Namespace) -> None:
    config = read_config(Path(args.config))
    records = read_dataset(Path(args.dataset))
    fetcher = SourceFetcher(Path(args.cache_dir), offline=args.offline)
    detail_rows = build_detail_rows(records, config.models, fetcher)
    summary_rows = build_summary(detail_rows)

    write_csv(Path(args.detail_output), detail_rows, DETAIL_FIELDS)
    write_csv(Path(args.summary_output), summary_rows, SUMMARY_FIELDS)

    print(f"Dataset problems: {len(records)}")
    print(f"Configured models: {len(config.models)}")
    print(f"Detail rows: {len(detail_rows)}")
    print(f"Source fetch failures: {fetcher.failures}")
    print(f"Wrote detail: {Path(args.detail_output)}")
    print(f"Wrote summary: {Path(args.summary_output)}")
    print()
    print(render_summary_table(summary_rows, len(config.models)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--detail-output", type=Path, default=DEFAULT_DETAIL_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only base sources already present in --cache-dir.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
