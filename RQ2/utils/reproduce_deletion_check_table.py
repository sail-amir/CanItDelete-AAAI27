#!/usr/bin/env python3
"""Reproduce the paper's original-suite versus deletion-check results table."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "verifier_failures.csv"

MODEL_ORDER = (
    "gpt-5.6-sol",
    "opus-4.8",
    "glm-5.2",
    "deepseek-v4-pro",
)
MODEL_LABELS = {
    "gpt-5.6-sol": "GPT-5.6 Sol",
    "opus-4.8": "Opus 4.8",
    "glm-5.2": "GLM-5.2",
    "deepseek-v4-pro": "DeepSeek-V4-Pro",
}
EXPECTED_TASKS_PER_MODEL = 34
REQUIRED_COLUMNS = {
    "model",
    "task_name",
    "task_status",
    "number_of_test_cases_failed",
    "number_of_oracle_deletion_test_case_failed",
    "deletion_f2p_status",
}


@dataclass(frozen=True)
class Attempt:
    model: str
    task_name: str
    total_failed: int
    oracle_failed: int

    @property
    def passed_original_suite(self) -> bool:
        return self.total_failed - self.oracle_failed == 0

    @property
    def passed_with_deletion_check(self) -> bool:
        return self.total_failed == 0


@dataclass(frozen=True)
class ResultRow:
    model: str
    tasks: int
    original_passed: int
    deletion_passed: int

    @property
    def original_rate(self) -> float:
        return 100.0 * self.original_passed / self.tasks

    @property
    def deletion_rate(self) -> float:
        return 100.0 * self.deletion_passed / self.tasks

    @property
    def drop_pp(self) -> float:
        return self.original_rate - self.deletion_rate


def parse_nonnegative_int(value: str, field: str, line_number: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"line {line_number}: {field} must be an integer, got {value!r}"
        ) from error
    if parsed < 0:
        raise ValueError(f"line {line_number}: {field} cannot be negative")
    return parsed


def read_attempts(input_path: Path) -> list[Attempt]:
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_COLUMNS - columns)
        if missing:
            raise ValueError(f"missing required CSV columns: {', '.join(missing)}")

        attempts: list[Attempt] = []
        seen_pairs: set[tuple[str, str]] = set()
        for line_number, row in enumerate(reader, start=2):
            model = (row.get("model") or "").strip()
            task_name = (row.get("task_name") or "").strip()
            if not model or not task_name:
                raise ValueError(f"line {line_number}: model and task_name are required")

            pair = (model, task_name)
            if pair in seen_pairs:
                raise ValueError(f"line {line_number}: duplicate task-model pair {pair!r}")
            seen_pairs.add(pair)

            total_failed = parse_nonnegative_int(
                row["number_of_test_cases_failed"],
                "number_of_test_cases_failed",
                line_number,
            )
            oracle_failed = parse_nonnegative_int(
                row["number_of_oracle_deletion_test_case_failed"],
                "number_of_oracle_deletion_test_case_failed",
                line_number,
            )
            if oracle_failed > total_failed:
                raise ValueError(
                    f"line {line_number}: oracle failures exceed total failures"
                )

            expected_task_status = "succeeded" if total_failed == 0 else "failed"
            if row["task_status"].strip().lower() != expected_task_status:
                raise ValueError(
                    f"line {line_number}: task_status disagrees with total failures"
                )
            expected_oracle_status = "failed" if oracle_failed else "passed"
            if row["deletion_f2p_status"].strip().lower() != expected_oracle_status:
                raise ValueError(
                    f"line {line_number}: deletion_f2p_status disagrees with oracle failures"
                )

            attempts.append(Attempt(model, task_name, total_failed, oracle_failed))

    if not attempts:
        raise ValueError(f"input CSV has no result rows: {input_path}")
    return attempts


def summarize(attempts: list[Attempt]) -> list[ResultRow]:
    grouped: dict[str, list[Attempt]] = defaultdict(list)
    for attempt in attempts:
        grouped[attempt.model].append(attempt)

    actual_models = set(grouped)
    expected_models = set(MODEL_ORDER)
    if actual_models != expected_models:
        missing = sorted(expected_models - actual_models)
        unexpected = sorted(actual_models - expected_models)
        details = []
        if missing:
            details.append(f"missing models: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected models: {', '.join(unexpected)}")
        raise ValueError("; ".join(details))

    rows: list[ResultRow] = []
    for model in MODEL_ORDER:
        model_attempts = grouped[model]
        if len(model_attempts) != EXPECTED_TASKS_PER_MODEL:
            raise ValueError(
                f"{model} has {len(model_attempts)} tasks; "
                f"expected {EXPECTED_TASKS_PER_MODEL}"
            )
        rows.append(
            ResultRow(
                model=MODEL_LABELS[model],
                tasks=len(model_attempts),
                original_passed=sum(
                    attempt.passed_original_suite for attempt in model_attempts
                ),
                deletion_passed=sum(
                    attempt.passed_with_deletion_check for attempt in model_attempts
                ),
            )
        )
    return rows


def count_and_rate(count: int, tasks: int) -> str:
    return f"{count} ({100.0 * count / tasks:.1f}%)"


def print_table(rows: list[ResultRow]) -> None:
    overall = ResultRow(
        model="Overall",
        tasks=sum(row.tasks for row in rows),
        original_passed=sum(row.original_passed for row in rows),
        deletion_passed=sum(row.deletion_passed for row in rows),
    )

    header = (
        f"{'Model':<18} {'Tasks':>7} {'Original suite':>19} "
        f"{'With deletion check':>22} {'Drop (pp)':>10}"
    )
    separator = "-" * len(header)
    print("Passing attempts")
    print(separator)
    print(header)
    print(separator)
    for row in rows:
        print(
            f"{row.model:<18} {row.tasks:>7} "
            f"{count_and_rate(row.original_passed, row.tasks):>19} "
            f"{count_and_rate(row.deletion_passed, row.tasks):>22} "
            f"{row.drop_pp:>10.1f}"
        )
    print(separator)
    print(
        f"{overall.model:<18} {overall.tasks:>7} "
        f"{count_and_rate(overall.original_passed, overall.tasks):>19} "
        f"{count_and_rate(overall.deletion_passed, overall.tasks):>22} "
        f"{overall.drop_pp:>10.1f}"
    )
    print(separator)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Verifier result CSV. Defaults to {DEFAULT_INPUT}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print_table(summarize(read_attempts(args.input)))


if __name__ == "__main__":
    main()
