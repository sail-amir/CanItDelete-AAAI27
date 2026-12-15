#!/usr/bin/env python3
"""Create an Excel failure matrix for filtered SWE-bench tasks across models."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "failure_matrix_config.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "model_failure_matrix.xlsx"
DEFAULT_FAILED_MODEL_THRESHOLD = 3


@dataclass(frozen=True)
class ModelConfig:
    model_name: str
    root_path: Path
    layout: str


@dataclass(frozen=True)
class Config:
    filtered_path: Path
    models: list[ModelConfig]


def resolve_path(path_value: str) -> Path:
    """Resolve config paths, treating /data as the project data directory if needed."""
    if path_value == '/data':
        return PROJECT_ROOT / 'data'
    if path_value.startswith('/data/'):
        return PROJECT_ROOT / 'data' / path_value.removeprefix('/data/')

    path = Path(path_value).expanduser()
    if path.is_absolute() and path.exists():
        return path
    if path.is_absolute() and path.parts[:2] == ("/", "data"):
        return PROJECT_ROOT / "data" / Path(*path.parts[2:])
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def read_config(config_path: Path) -> Config:
    """Read the JSON config file."""
    with config_path.open("r", encoding="utf-8") as config_file:
        raw_config = json.load(config_file)

    filtered_config = raw_config.get("filtered") or raw_config.get("filtered_")
    if not isinstance(filtered_config, dict):
        raise ValueError("Config must contain a filtered or filtered_ object")

    filtered_root = filtered_config.get("root_path")
    if not isinstance(filtered_root, str):
        raise ValueError("filtered.root_path must be a string")

    raw_models = raw_config.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError("Config must contain a non-empty models list")

    models: list[ModelConfig] = []
    for index, raw_model in enumerate(raw_models, start=1):
        if not isinstance(raw_model, dict):
            raise ValueError(f"models[{index}] must be an object")
        model_name = raw_model.get("model_name")
        root_path = raw_model.get("root_path")
        layout = raw_model.get("layout", "logs")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError(f"models[{index}].model_name must be a non-empty string")
        if not isinstance(root_path, str) or not root_path:
            raise ValueError(f"models[{index}].root_path must be a non-empty string")
        if not isinstance(layout, str) or not layout:
            raise ValueError(f"models[{index}].layout must be a non-empty string")
        models.append(ModelConfig(model_name, resolve_path(root_path), layout))

    return Config(resolve_path(filtered_root), models)


def read_filtered_instance_ids(filtered_path: Path) -> list[str]:
    """Read instance IDs from the filtered JSONL file."""
    instance_ids: list[str] = []
    with filtered_path.open("r", encoding="utf-8") as filtered_file:
        for line_number, line in enumerate(filtered_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error

            instance_id = record.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(f"Missing instance_id on line {line_number}")
            instance_ids.append(instance_id)
    return instance_ids


def report_path_for(model: ModelConfig, instance_id: str) -> Path:
    """Return the report.json path for one model and instance."""
    return model.root_path / model.layout / instance_id / "report.json"


def read_resolved(report_path: Path, instance_id: str) -> bool | None:
    """Read resolved status from report.json, returning None for missing/invalid reports."""
    if not report_path.exists():
        return None

    try:
        with report_path.open("r", encoding="utf-8") as report_file:
            report = json.load(report_file)
    except json.JSONDecodeError:
        return None

    instance_report: Any = report.get(instance_id)
    if not isinstance(instance_report, dict):
        return None

    resolved = instance_report.get("resolved")
    return resolved if isinstance(resolved, bool) else None


def build_failure_matrix(
    instance_ids: list[str], models: list[ModelConfig]
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, int]]:
    """Build per-problem failure rows and collection stats."""
    rows: list[dict[str, Any]] = []
    summary_candidates: list[dict[str, str]] = []
    stats = {"missing_or_invalid_reports": 0, "failed_reports": 0, "solved_reports": 0}

    for instance_id in instance_ids:
        row: dict[str, Any] = {"instance_id": instance_id}
        failed_models: list[str] = []

        for model in models:
            resolved = read_resolved(report_path_for(model, instance_id), instance_id)
            is_failed = int(resolved is False)
            row[f"{model.model_name}_IS_FAILED"] = is_failed

            if resolved is True:
                stats["solved_reports"] += 1
            elif resolved is False:
                stats["failed_reports"] += 1
                failed_models.append(model.model_name)
            else:
                stats["missing_or_invalid_reports"] += 1

        row["failed_model_count"] = len(failed_models)
        row["failed_models"] = ", ".join(failed_models)
        rows.append(row)
        summary_candidates.append(
            {"instance_id": instance_id, "failed_models": ", ".join(failed_models)}
        )

    return rows, summary_candidates, stats


def autosize_columns(workbook: Workbook) -> None:
    """Adjust column widths based on cell contents."""
    for worksheet in workbook.worksheets:
        for column_cells in worksheet.columns:
            max_length = max(len(str(cell.value or "")) for cell in column_cells)
            worksheet.column_dimensions[get_column_letter(column_cells[0].column)].width = min(
                max_length + 2, 80
            )


def write_excel(
    rows: list[dict[str, Any]],
    models: list[ModelConfig],
    output_path: Path,
    failed_model_threshold: int,
) -> int:
    """Write the per-problem matrix and summary sheet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()

    matrix_sheet = workbook.active
    matrix_sheet.title = "failure_matrix"
    matrix_headers = (
        ["instance_id"]
        + [f"{model.model_name}_IS_FAILED" for model in models]
        + ["failed_model_count", "failed_models"]
    )
    matrix_sheet.append(matrix_headers)
    for cell in matrix_sheet[1]:
        cell.font = Font(bold=True)

    for row in rows:
        matrix_sheet.append([row.get(header, "") for header in matrix_headers])

    summary_sheet = workbook.create_sheet("summary")
    summary_sheet.append(["instance_id", "failed_models"])
    for cell in summary_sheet[1]:
        cell.font = Font(bold=True)

    summary_count = 0
    for row in rows:
        if row["failed_model_count"] >= failed_model_threshold:
            summary_sheet.append([row["instance_id"], row["failed_models"]])
            summary_count += 1

    autosize_columns(workbook)
    workbook.save(output_path)
    return summary_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an Excel matrix of model failures for filtered SWE-bench tasks."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"JSON config path. Defaults to {DEFAULT_CONFIG_PATH}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Excel output path. Defaults to {DEFAULT_OUTPUT_PATH}.",
    )
    parser.add_argument(
        "--failed-model-threshold",
        type=int,
        default=DEFAULT_FAILED_MODEL_THRESHOLD,
        help=f"Minimum failed models for summary sheet. Defaults to {DEFAULT_FAILED_MODEL_THRESHOLD}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.failed_model_threshold < 1:
        raise ValueError("--failed-model-threshold must be at least 1")

    config = read_config(args.config)
    instance_ids = read_filtered_instance_ids(config.filtered_path)
    rows, _, stats = build_failure_matrix(instance_ids, config.models)
    summary_count = write_excel(rows, config.models, args.output, args.failed_model_threshold)

    print(f"Filtered problems: {len(instance_ids)}")
    print(f"Models analyzed: {len(config.models)}")
    print(f"Solved reports: {stats['solved_reports']}")
    print(f"Failed reports: {stats['failed_reports']}")
    print(f"Missing or invalid reports: {stats['missing_or_invalid_reports']}")
    print(
        "Problems failed by at least "
        f"{args.failed_model_threshold} models: {summary_count}"
    )
    print(f"Wrote Excel: {args.output}")


if __name__ == "__main__":
    main()
