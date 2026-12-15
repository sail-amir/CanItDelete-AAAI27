#!/usr/bin/env python3
"""Reproduce the paper's Guard-and-Go structural-form distribution table."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = PROJECT_ROOT / "data" / "guard_and_go_subtypes" / "closed_labels.jsonl"
DEFAULT_TAXONOMY = PROJECT_ROOT / "data" / "guard_and_go_subtypes" / "final_taxonomy.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "guard_and_go_subtype_distribution.csv"

ABSTENTION_LABELS = {"_none", "_other"}
EXPECTED_TOTAL = 684
EXPECTED_TYPED = 550
EXPECTED_ABSTAINED = 134

# Raw label, paper display name, expected count, expected passing count.
PAPER_ROWS = (
    ("retained_path_as_live_fallback", "Retained Path as Live Fallback", 221, 151),
    ("special_case_carve_out_bypass", "Special-Case Carve-Out Bypass", 95, 50),
    ("missing_element_existence_bypass", "Missing-Element Existence Bypass", 60, 49),
    ("failure_site_symptom_patch", "Failure-Site Symptom Patch", 51, 34),
    ("exception_capture_bypass", "Exception Capture Bypass", 43, 23),
    ("missing_functionality_injection", "Missing-Functionality Injection", 35, 26),
    ("post-hoc_output_correction", "Post-Hoc Output Correction", 20, 16),
    (
        "upstream_reroute_around_retained_branch",
        "Upstream Reroute Around Retained Branch",
        10,
        9,
    ),
    ("parallel_duplicate_path_retention", "Parallel Duplicate-Path Retention", 8, 7),
    ("value_compatibility_shim", "Value-Compatibility Shim", 7, 5),
)


@dataclass(frozen=True)
class LabelRow:
    artifact_id: str
    category: str
    outcome: str


@dataclass(frozen=True)
class SummaryRow:
    category: str
    structural_form: str
    count: int
    passed: int

    @property
    def share(self) -> float:
        return 100.0 * self.count / EXPECTED_TYPED

    @property
    def pass_rate(self) -> float:
        return 100.0 * self.passed / self.count


def read_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def read_taxonomy_categories(path: Path) -> set[str]:
    taxonomy = read_json_object(path)
    if taxonomy.get("frozen") is not True:
        raise ValueError("the supplied taxonomy is not marked frozen")
    categories = taxonomy.get("categories")
    if not isinstance(categories, list):
        raise ValueError("taxonomy.categories must be a list")
    names = {
        category.get("name")
        for category in categories
        if isinstance(category, dict) and isinstance(category.get("name"), str)
    }
    expected = {row[0] for row in PAPER_ROWS}
    if names != expected:
        raise ValueError(
            "frozen taxonomy categories do not match the ten paper categories"
        )
    return names


def read_closed_labels(path: Path, taxonomy_categories: set[str]) -> list[LabelRow]:
    rows: list[LabelRow] = []
    seen_artifacts: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number}: row must be a JSON object")

            artifact_id = value.get("artifact_id")
            if not isinstance(artifact_id, str) or not artifact_id:
                raise ValueError(f"line {line_number}: artifact_id is required")
            if artifact_id in seen_artifacts:
                raise ValueError(f"line {line_number}: duplicate artifact_id {artifact_id}")
            seen_artifacts.add(artifact_id)

            if value.get("parse_error") is not None:
                raise ValueError(f"line {line_number}: closed label has a parse error")
            labels = value.get("labels")
            if not isinstance(labels, list) or len(labels) != 1:
                raise ValueError(f"line {line_number}: expected exactly one closed label")
            label = labels[0]
            category = label.get("category") if isinstance(label, dict) else None
            if not isinstance(category, str):
                raise ValueError(f"line {line_number}: label category is required")
            if category not in taxonomy_categories | ABSTENTION_LABELS:
                raise ValueError(f"line {line_number}: unknown category {category!r}")

            metadata = value.get("metadata")
            if not isinstance(metadata, dict):
                raise ValueError(f"line {line_number}: metadata is required")
            if metadata.get("strategy") != "Guard-and-Go":
                raise ValueError(f"line {line_number}: row is not Guard-and-Go")
            outcome = metadata.get("outcome")
            if outcome not in {"Pass", "Fail"}:
                raise ValueError(f"line {line_number}: outcome must be Pass or Fail")
            rows.append(LabelRow(artifact_id, category, outcome))

    return rows


def summarize(rows: list[LabelRow]) -> tuple[list[SummaryRow], int]:
    if len(rows) != EXPECTED_TOTAL:
        raise ValueError(f"expected {EXPECTED_TOTAL} rows, found {len(rows)}")

    abstained = sum(row.category in ABSTENTION_LABELS for row in rows)
    typed = [row for row in rows if row.category not in ABSTENTION_LABELS]
    if len(typed) != EXPECTED_TYPED or abstained != EXPECTED_ABSTAINED:
        raise ValueError(
            f"expected {EXPECTED_TYPED} typed and {EXPECTED_ABSTAINED} abstained pairs; "
            f"found {len(typed)} typed and {abstained} abstained"
        )

    counts = Counter(row.category for row in typed)
    passing = Counter(row.category for row in typed if row.outcome == "Pass")
    summaries: list[SummaryRow] = []
    for category, display, expected_count, expected_passed in PAPER_ROWS:
        actual = (counts[category], passing[category])
        expected = (expected_count, expected_passed)
        if actual != expected:
            raise ValueError(
                f"{category}: expected count/pass {expected}, found {actual}"
            )
        summaries.append(
            SummaryRow(category, display, counts[category], passing[category])
        )
    return summaries, abstained


def write_csv(rows: list[SummaryRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["structural_form", "n", "share_percent", "pass_rate_percent"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "structural_form": row.structural_form,
                    "n": row.count,
                    "share_percent": f"{row.share:.1f}",
                    "pass_rate_percent": f"{row.pass_rate:.1f}",
                }
            )
        total_passed = sum(row.passed for row in rows)
        writer.writerow(
            {
                "structural_form": "All typed pairs",
                "n": EXPECTED_TYPED,
                "share_percent": "100.0",
                "pass_rate_percent": f"{100.0 * total_passed / EXPECTED_TYPED:.1f}",
            }
        )


def print_table(rows: list[SummaryRow], abstained: int, output_path: Path) -> None:
    total_passed = sum(row.passed for row in rows)
    header = f"{'Structural form':<43} {'n':>5} {'Share':>9} {'Pass rate':>11}"
    separator = "-" * len(header)
    print("Guard-and-Go structural forms")
    print(separator)
    print(header)
    print(separator)
    for row in rows:
        print(
            f"{row.structural_form:<43} {row.count:>5} "
            f"{row.share:>8.1f}% {row.pass_rate:>10.1f}%"
        )
    print(separator)
    print(
        f"{'All typed pairs':<43} {EXPECTED_TYPED:>5} "
        f"{100.0:>8.1f}% {100.0 * total_passed / EXPECTED_TYPED:>10.1f}%"
    )
    print(separator)
    print(f"Abstained pairs: {abstained} of {EXPECTED_TOTAL}")
    print(f"Wrote CSV: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    taxonomy_categories = read_taxonomy_categories(args.taxonomy)
    rows, abstained = summarize(read_closed_labels(args.labels, taxonomy_categories))
    write_csv(rows, args.output)
    print_table(rows, abstained, args.output)


if __name__ == "__main__":
    main()
