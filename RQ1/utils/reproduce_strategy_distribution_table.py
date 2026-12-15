#!/usr/bin/env python3
"""Reproduce the paper's three-strategy distribution table.

The source CSV contains 2,487 classifier responses. The paper table retains
only rows whose cited gold and model evidence was recovered
(``proof_validation == "ok"``), leaving 2,358 labelled task-model pairs.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "openai_strategy_classification 2.5K.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "strategy_distribution_table.csv"

STRATEGY_ORDER = (
    "Delete-and-Replace",
    "Guard-and-Go",
    "Non-gold alternative",
)
PAPER_STRATEGY_NAMES = {
    "Delete-and-Replace": "Delete-and-Replace",
    "Guard-and-Go": "Guard-and-Go",
    "Non-gold alternative": "Non-reference alternative",
}
REQUIRED_COLUMNS = {
    "classification_id",
    "modelname",
    "problem_id",
    "strategy",
    "model_outcome",
    "proof_validation",
    "classifier_model",
}
EXPECTED_PAPER_ROWS = (
    ("Delete-and-Replace", 1197, "50.8%", "85.2%"),
    ("Guard-and-Go", 684, "29.0%", "72.2%"),
    ("Non-reference alternative", 477, "20.2%", "39.6%"),
)


@dataclass(frozen=True)
class StrategyRow:
    strategy: str
    n: int
    share: str
    pass_rate: str

    def as_csv_row(self) -> dict[str, object]:
        return {
            "Strategy": self.strategy,
            "n": self.n,
            "Share": self.share,
            "Pass rate": self.pass_rate,
        }


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read and validate the classifier CSV."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_COLUMNS - columns)
        if missing:
            raise ValueError(
                "Classification CSV is missing required columns: "
                + ", ".join(missing)
            )
        rows = list(reader)

    classification_ids = [row["classification_id"].strip() for row in rows]
    if len(classification_ids) != len(set(classification_ids)):
        raise ValueError("classification_id must be unique")

    pairs = [
        (row["problem_id"].strip(), row["modelname"].strip()) for row in rows
    ]
    if len(pairs) != len(set(pairs)):
        raise ValueError("Expected one classification per problem/model pair")

    unknown_strategies = sorted(
        {row["strategy"].strip() for row in rows} - set(STRATEGY_ORDER)
    )
    if unknown_strategies:
        raise ValueError("Unknown strategies: " + ", ".join(unknown_strategies))

    unknown_outcomes = sorted(
        {row["model_outcome"].strip() for row in rows} - {"Pass", "Fail"}
    )
    if unknown_outcomes:
        raise ValueError("Unknown model outcomes: " + ", ".join(unknown_outcomes))
    return rows


def build_table(rows: list[dict[str, str]]) -> tuple[list[StrategyRow], list[dict[str, str]]]:
    """Filter grounded classifications and calculate the paper table."""
    valid = [row for row in rows if row["proof_validation"].strip() == "ok"]
    if not valid:
        raise ValueError("No rows have proof_validation=ok")

    table: list[StrategyRow] = []
    for strategy in STRATEGY_ORDER:
        strategy_rows = [row for row in valid if row["strategy"].strip() == strategy]
        passed = sum(row["model_outcome"].strip() == "Pass" for row in strategy_rows)
        n = len(strategy_rows)
        table.append(
            StrategyRow(
                strategy=PAPER_STRATEGY_NAMES[strategy],
                n=n,
                share=f"{100 * n / len(valid):.1f}%",
                pass_rate=f"{100 * passed / n:.1f}%" if n else "n/a",
            )
        )
    return table, valid


def verify_paper_values(table: list[StrategyRow]) -> None:
    """Fail loudly if the computed table no longer matches the paper."""
    observed = tuple(
        (row.strategy, row.n, row.share, row.pass_rate) for row in table
    )
    if observed != EXPECTED_PAPER_ROWS:
        raise ValueError(
            "Computed strategy table does not match the paper. "
            f"Expected {EXPECTED_PAPER_ROWS!r}; observed {observed!r}"
        )


def write_table(path: Path, table: list[StrategyRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Strategy", "n", "Share", "Pass rate"])
        writer.writeheader()
        writer.writerows(row.as_csv_row() for row in table)


def render_table(table: list[StrategyRow]) -> str:
    strategy_width = max(len("Strategy"), *(len(row.strategy) for row in table))
    n_width = max(len("n"), *(len(f"{row.n:,}") for row in table))
    share_width = len("Share")
    pass_width = len("Pass rate")
    gap = "  "
    header = (
        f"{'Strategy':<{strategy_width}}{gap}"
        f"{'n':>{n_width}}{gap}"
        f"{'Share':>{share_width}}{gap}"
        f"{'Pass rate':>{pass_width}}"
    )
    lines = [header, "-" * len(header)]
    for row in table:
        lines.append(
            f"{row.strategy:<{strategy_width}}{gap}"
            f"{row.n:>{n_width},}{gap}"
            f"{row.share:>{share_width}}{gap}"
            f"{row.pass_rate:>{pass_width}}"
        )
    lines.append("-" * len(header))
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input)
    table, valid = build_table(rows)
    verify_paper_values(table)
    write_table(args.output, table)

    validation_counts = Counter(row["proof_validation"].strip() for row in rows)
    outcome_counts = Counter(row["model_outcome"].strip() for row in valid)
    classifier_models = sorted({row["classifier_model"].strip() for row in rows})

    print(f"Candidate task-model pairs: {len(rows):,}")
    print(f"Evidence-validated labelled pairs: {len(valid):,}")
    print(f"Excluded pairs: {len(rows) - len(valid):,}")
    print(
        "Validation exclusions: "
        + ", ".join(
            f"{status}={count:,}"
            for status, count in sorted(validation_counts.items())
            if status != "ok"
        )
    )
    print(
        f"Validated outcomes: Pass={outcome_counts['Pass']:,}, "
        f"Fail={outcome_counts['Fail']:,}"
    )
    print(f"CSV classifier_model metadata: {', '.join(classifier_models)}")
    print("\nPatch strategies among 2,358 classifier-labelled pairs\n")
    print(render_table(table))
    print("\nPaper-value check: PASS")
    print(f"Wrote table: {args.output}")


if __name__ == "__main__":
    main()
