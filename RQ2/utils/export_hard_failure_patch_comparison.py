#!/usr/bin/env python3
"""Export gold and model patches side by side for hard-failure tasks."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from export_failure_matrix_excel import DEFAULT_CONFIG_PATH, ModelConfig, read_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX_PATH = PROJECT_ROOT / "data" / "model_failure_matrix.xlsx"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "hard_failure_patch_comparison.csv"
DEFAULT_SUCCESS_SAMPLE_SIZE = 35
DEFAULT_RANDOM_SEED = 42


def read_hard_failure_ids(matrix_path: Path, summary_sheet: str) -> list[str]:
    """Read hard-failure instance IDs from the failure matrix summary sheet."""
    workbook = load_workbook(matrix_path, read_only=True, data_only=True)
    if summary_sheet not in workbook.sheetnames:
        raise ValueError(f"Sheet {summary_sheet!r} not found in {matrix_path}")

    worksheet = workbook[summary_sheet]
    instance_ids: list[str] = []
    for row in worksheet.iter_rows(min_row=2, values_only=True):
        instance_id = row[0]
        if isinstance(instance_id, str) and instance_id:
            instance_ids.append(instance_id)
    return instance_ids


def read_matrix_rows(matrix_path: Path, matrix_sheet: str) -> list[dict[str, Any]]:
    """Read rows from the failure matrix sheet."""
    workbook = load_workbook(matrix_path, read_only=True, data_only=True)
    if matrix_sheet not in workbook.sheetnames:
        raise ValueError(f"Sheet {matrix_sheet!r} not found in {matrix_path}")

    worksheet = workbook[matrix_sheet]
    rows = worksheet.iter_rows(values_only=True)
    headers = next(rows, None)
    if not headers:
        return []

    return [dict(zip(headers, row)) for row in rows if row and row[0]]


def find_all_model_success_ids(matrix_path: Path, matrix_sheet: str) -> list[str]:
    """Find tasks where every model has IS_FAILED=0."""
    success_ids: list[str] = []
    for row in read_matrix_rows(matrix_path, matrix_sheet):
        failure_columns = [key for key in row if isinstance(key, str) and key.endswith("_IS_FAILED")]
        if failure_columns and all(row.get(column) == 0 for column in failure_columns):
            instance_id = row.get("instance_id")
            if isinstance(instance_id, str):
                success_ids.append(instance_id)
    return success_ids


def read_filtered_records(filtered_path: Path) -> dict[str, dict[str, str]]:
    """Read gold patches and problem statements keyed by instance ID."""
    filtered_records: dict[str, dict[str, str]] = {}
    with filtered_path.open("r", encoding="utf-8") as filtered_file:
        for line_number, line in enumerate(filtered_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error

            instance_id = record.get("instance_id")
            patch = record.get("patch", "")
            problem_statement = record.get("problem_statement", "")
            if isinstance(instance_id, str) and isinstance(patch, str):
                filtered_records[instance_id] = {
                    "gold_patch": patch,
                    "problem_statement": problem_statement
                    if isinstance(problem_statement, str)
                    else "",
                }
    return filtered_records


def repository_name(instance_id: str) -> str:
    """Return the repository slug from an instance ID."""
    return instance_id.rsplit("-", maxsplit=1)[0]


def patch_size_bin(patch: str) -> str:
    """Bucket patches by changed non-empty diff lines."""
    changed_lines = sum(
        1
        for line in patch.splitlines()
        if (line.startswith("+") or line.startswith("-"))
        and not line.startswith(("+++", "---"))
        and line[1:].strip()
    )
    if changed_lines <= 10:
        return "small"
    if changed_lines <= 30:
        return "medium"
    return "large"


def representative_success_sample(
    success_ids: list[str],
    filtered_records: dict[str, dict[str, str]],
    sample_size: int,
    random_seed: int,
) -> list[str]:
    """Sample solved-by-all tasks across repo and patch-size strata."""
    if sample_size <= 0:
        return []
    if len(success_ids) <= sample_size:
        return sorted(success_ids)

    random_generator = random.Random(random_seed)
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for instance_id in success_ids:
        patch = filtered_records.get(instance_id, {}).get("gold_patch", "")
        strata[(repository_name(instance_id), patch_size_bin(patch))].append(instance_id)

    selected: list[str] = []
    sorted_strata = sorted(strata.items(), key=lambda item: (-len(item[1]), item[0]))

    for _, stratum_ids in sorted_strata:
        if len(selected) >= sample_size:
            break
        selected.append(random_generator.choice(sorted(stratum_ids)))

    remaining_pool = sorted(set(success_ids) - set(selected))
    random_generator.shuffle(remaining_pool)
    selected.extend(remaining_pool[: sample_size - len(selected)])

    return sorted(selected)


def read_model_patch(model: ModelConfig, instance_id: str) -> str:
    """Read a generated model patch for one instance."""
    patch_path = model.root_path / model.layout / instance_id / "patch.diff"
    if not patch_path.exists():
        return ""
    return patch_path.read_text(encoding="utf-8", errors="replace")


def read_model_resolved(model: ModelConfig, instance_id: str) -> bool | None:
    """Read a model's resolved status for one instance."""
    report_path = model.root_path / model.layout / instance_id / "report.json"
    if not report_path.exists():
        return None

    try:
        with report_path.open("r", encoding="utf-8") as report_file:
            report = json.load(report_file)
    except json.JSONDecodeError:
        return None

    instance_report = report.get(instance_id)
    if not isinstance(instance_report, dict):
        return None
    resolved = instance_report.get("resolved")
    return resolved if isinstance(resolved, bool) else None


def status_label(resolved: bool | None) -> str:
    """Convert resolved status to a compact CSV label."""
    if resolved is True:
        return "PASS"
    if resolved is False:
        return "FAIL"
    return "UNKNOWN"


def write_patch_comparison_csv(
    rows_to_write: list[tuple[str, str]],
    filtered_records: dict[str, dict[str, str]],
    models: list[ModelConfig],
    output_path: Path,
) -> None:
    """Write gold and generated patches side by side to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["task_group", "instance_id", "problem_statement", "gold_patch"]
    for model in models:
        fieldnames.extend(
            [
                f"{model.model_name}_status",
                f"{model.model_name}_IS_FAILED",
                f"{model.model_name}_patch",
            ]
        )

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()

        for task_group, instance_id in rows_to_write:
            filtered_record = filtered_records.get(instance_id, {})
            row = {
                "task_group": task_group,
                "instance_id": instance_id,
                "problem_statement": filtered_record.get("problem_statement", ""),
                "gold_patch": filtered_record.get("gold_patch", ""),
            }
            for model in models:
                resolved = read_model_resolved(model, instance_id)
                row[f"{model.model_name}_status"] = status_label(resolved)
                row[f"{model.model_name}_IS_FAILED"] = int(resolved is False)
                row[f"{model.model_name}_patch"] = read_model_patch(model, instance_id)
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export gold and model patches for hard-failure tasks to CSV."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"JSON config path. Defaults to {DEFAULT_CONFIG_PATH}.",
    )
    parser.add_argument(
        "--matrix",
        type=Path,
        default=DEFAULT_MATRIX_PATH,
        help=f"Failure matrix Excel path. Defaults to {DEFAULT_MATRIX_PATH}.",
    )
    parser.add_argument(
        "--summary-sheet",
        default="summary",
        help="Sheet containing hard-failure instance IDs. Defaults to summary.",
    )
    parser.add_argument(
        "--matrix-sheet",
        default="failure_matrix",
        help="Sheet containing per-model failure columns. Defaults to failure_matrix.",
    )
    parser.add_argument(
        "--success-sample-size",
        type=int,
        default=DEFAULT_SUCCESS_SAMPLE_SIZE,
        help=f"Solved-by-all sample size to include. Defaults to {DEFAULT_SUCCESS_SAMPLE_SIZE}.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for representative success sampling. Defaults to {DEFAULT_RANDOM_SEED}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"CSV output path. Defaults to {DEFAULT_OUTPUT_PATH}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    hard_failure_ids = read_hard_failure_ids(args.matrix, args.summary_sheet)
    filtered_records = read_filtered_records(config.filtered_path)
    success_ids = find_all_model_success_ids(args.matrix, args.matrix_sheet)
    sampled_success_ids = representative_success_sample(
        success_ids,
        filtered_records,
        args.success_sample_size,
        args.random_seed,
    )
    rows_to_write = [("hard_failure", instance_id) for instance_id in hard_failure_ids]
    rows_to_write.extend(
        ("all_models_success_sample", instance_id) for instance_id in sampled_success_ids
    )
    write_patch_comparison_csv(rows_to_write, filtered_records, config.models, args.output)

    print(f"Hard-failure problems: {len(hard_failure_ids)}")
    print(f"All-model success candidates: {len(success_ids)}")
    print(f"All-model success sample: {len(sampled_success_ids)}")
    print(f"Models included: {len(config.models)}")
    print(f"CSV rows: {len(rows_to_write)}")
    print(f"CSV columns: {4 + (3 * len(config.models))}")
    print(f"Wrote patch comparison CSV: {args.output}")


if __name__ == "__main__":
    main()
