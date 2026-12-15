#!/usr/bin/env python3
"""Back up and reduce the strategy CSV to analysis-required columns."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "openai_strategy_classification 2.5K.csv"
ANALYSIS_COLUMNS = (
    "classification_id",
    "modelname",
    "problem_id",
    "strategy",
    "model_outcome",
    "proof_validation",
    "classifier_model",
)


def default_backup_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_backup{input_path.suffix}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not fieldnames:
        raise ValueError(f"CSV has no header: {path}")
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return fieldnames, rows


def validate_required_columns(fieldnames: list[str]) -> None:
    missing = [column for column in ANALYSIS_COLUMNS if column not in fieldnames]
    if missing:
        raise ValueError(
            "CSV is missing analysis-required columns: " + ", ".join(missing)
        )


def assert_analysis_values_equal(
    expected_rows: list[dict[str, str]],
    actual_rows: list[dict[str, str]],
    label: str,
) -> None:
    if len(actual_rows) != len(expected_rows):
        raise ValueError(
            f"{label} has {len(actual_rows)} rows; expected {len(expected_rows)}"
        )
    for line_number, (expected, actual) in enumerate(
        zip(expected_rows, actual_rows, strict=True), start=2
    ):
        for column in ANALYSIS_COLUMNS:
            if actual[column] != expected[column]:
                raise ValueError(
                    f"{label} line {line_number}: analysis column {column!r} changed"
                )


def write_analysis_csv(path: Path, rows: list[dict[str, str]], encoding: str) -> None:
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(ANALYSIS_COLUMNS),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def verify_analysis_csv(path: Path, original_rows: list[dict[str, str]]) -> None:
    fieldnames, rows = read_csv(path)
    if fieldnames != list(ANALYSIS_COLUMNS):
        raise ValueError("sanitized CSV does not contain exactly the analysis columns")
    assert_analysis_values_equal(original_rows, rows, "sanitized CSV")


def verify_or_create_backup(
    input_path: Path,
    backup_path: Path,
    input_rows: list[dict[str, str]],
) -> bool:
    """Return True when a new backup is created, False when one is reused."""
    if backup_path.exists():
        backup_fields, backup_rows = read_csv(backup_path)
        validate_required_columns(backup_fields)
        assert_analysis_values_equal(input_rows, backup_rows, "existing backup")
        return False
    shutil.copy2(input_path, backup_path)
    backup_fields, backup_rows = read_csv(backup_path)
    validate_required_columns(backup_fields)
    assert_analysis_values_equal(input_rows, backup_rows, "new backup")
    return True


def sanitize(
    input_path: Path, backup_path: Path
) -> tuple[int, int, list[str], bool]:
    input_path = input_path.resolve()
    backup_path = backup_path.resolve()
    if input_path == backup_path:
        raise ValueError("input and backup paths must be different")
    if not input_path.is_file():
        raise FileNotFoundError(f"input CSV does not exist: {input_path}")

    fieldnames, rows = read_csv(input_path)
    validate_required_columns(fieldnames)
    removed = [column for column in fieldnames if column not in ANALYSIS_COLUMNS]
    if not removed and fieldnames == list(ANALYSIS_COLUMNS):
        return len(rows), len(fieldnames), [], False

    backup_created = verify_or_create_backup(input_path, backup_path, rows)
    has_bom = input_path.read_bytes().startswith(b"\xef\xbb\xbf")
    output_encoding = "utf-8-sig" if has_bom else "utf-8"
    temporary_path = input_path.with_name(f".{input_path.name}.sanitizing.tmp")
    if temporary_path.exists():
        temporary_path.unlink()

    try:
        write_analysis_csv(temporary_path, rows, output_encoding)
        verify_analysis_csv(temporary_path, rows)
        os.replace(temporary_path, input_path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    verify_analysis_csv(input_path, rows)
    return len(rows), len(ANALYSIS_COLUMNS), removed, backup_created


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"CSV to sanitize in place. Defaults to {DEFAULT_INPUT}.",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        help="Backup path. Defaults to the input name with _backup before .csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input
    backup_path = args.backup or default_backup_path(input_path)
    original_hash = sha256(input_path)
    rows, columns, removed, backup_created = sanitize(input_path, backup_path)
    if removed:
        action = "Created" if backup_created else "Reused"
        print(f"{action} original backup: {backup_path.resolve()}")
        print(f"Input SHA-256 before reduction: {original_hash}")
        print(f"Reduced CSV: {input_path.resolve()}")
        print(f"Rows preserved: {rows}")
        print(f"Columns retained: {columns}")
        print("Removed columns: " + ", ".join(removed))
    else:
        print(f"CSV is already analysis-only: {input_path.resolve()}")
        print(f"Rows: {rows}")
        print(f"Columns: {columns}")


if __name__ == "__main__":
    main()
