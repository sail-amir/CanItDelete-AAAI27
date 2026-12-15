#!/usr/bin/env python3
"""Reproduce patch-size results for passing Guard-and-Go pairs only.

Patch size is changed LOC: the number of added plus deleted lines in a unified
diff, excluding diff metadata. The analysis retains classifications with
strategy=Guard-and-Go, model_outcome=Pass, and proof_validation=ok.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from export_failure_matrix_excel import ModelConfig, read_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASSIFICATIONS = (
    PROJECT_ROOT / "data" / "openai_strategy_classification 2.5K.csv"
)
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "failure_matrix_config.json"
DEFAULT_DATASET = PROJECT_ROOT / "data" / "SWE-bench_Verified.jsonl"
DEFAULT_DETAIL_OUTPUT = (
    PROJECT_ROOT / "data" / "passing_guard_and_go_patch_size_detail.csv"
)
DEFAULT_TABLE_OUTPUT = (
    PROJECT_ROOT / "data" / "passing_guard_and_go_patch_size_table.csv"
)

MODEL_DISPLAY_NAMES = {
    "glm-4_6": "GLM-4.6",
    "gpt5": "GPT-5",
    "kimi_k2": "Kimi-K2",
    "opus-4_5": "Opus-4.5",
    "SalesForce_Sage": "Salesforce SAGE",
}
EXPECTED_PAPER_ROWS = (
    ("GLM-4.6", 91, 89, 0, 2),
    ("GPT-5", 120, 58, 10, 52),
    ("Kimi-K2", 92, 75, 3, 14),
    ("Opus-4.5", 91, 30, 20, 41),
    ("Salesforce SAGE", 100, 50, 14, 36),
    ("Overall", 494, 302, 47, 145),
)

DETAIL_FIELDS = [
    "classification_id",
    "modelname",
    "problem_id",
    "model_patch_path",
    "gold_patch_source",
    "model_added_loc",
    "model_deleted_loc",
    "model_changed_loc",
    "gold_added_loc",
    "gold_deleted_loc",
    "gold_changed_loc",
    "model_to_gold_changed_loc_ratio",
    "size_relation",
]
TABLE_FIELDS = ["Model", "Pairs", "Model larger", "Equal LOC", "Model smaller"]


@dataclass(frozen=True)
class PatchLoc:
    added: int
    deleted: int

    @property
    def changed(self) -> int:
        return self.added + self.deleted


@dataclass(frozen=True)
class ComparisonRow:
    model: str
    pairs: int
    larger: int
    equal: int
    smaller: int

    @staticmethod
    def formatted_count(count: int, total: int) -> str:
        return f"{count} ({100 * count / total:.2f}%)"

    def as_csv_row(self) -> dict[str, object]:
        return {
            "Model": self.model,
            "Pairs": self.pairs,
            "Model larger": self.formatted_count(self.larger, self.pairs),
            "Equal LOC": self.formatted_count(self.equal, self.pairs),
            "Model smaller": self.formatted_count(self.smaller, self.pairs),
        }


def patch_loc(patch_text: str) -> PatchLoc:
    """Count added and deleted lines while ignoring unified-diff metadata."""
    added = 0
    deleted = 0
    for line in patch_text.splitlines():
        if line.startswith("+++ ") or line.startswith("--- "):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            deleted += 1
    return PatchLoc(added=added, deleted=deleted)


def read_classifications(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "classification_id",
            "modelname",
            "problem_id",
            "strategy",
            "model_outcome",
            "proof_validation",
        }
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(
                "Classification CSV is missing required columns: "
                + ", ".join(missing)
            )
        all_rows = list(reader)

    selected = [
        row
        for row in all_rows
        if row["strategy"].strip() == "Guard-and-Go"
        and row["model_outcome"].strip() == "Pass"
        and row["proof_validation"].strip() == "ok"
    ]
    ids = [row["classification_id"].strip() for row in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("Selected classification_id values must be unique")
    return selected


def read_gold_patches(path: Path) -> dict[str, str]:
    patches: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid dataset JSON on line {line_number}") from error
            instance_id = record.get("instance_id")
            patch = record.get("patch")
            if isinstance(instance_id, str) and isinstance(patch, str):
                patches[instance_id] = patch
    return patches


def model_patch_path(model: ModelConfig, problem_id: str) -> Path:
    return model.root_path / model.layout / problem_id / "patch.diff"


def package_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def build_detail_rows(
    classifications: list[dict[str, str]],
    models: dict[str, ModelConfig],
    gold_patches: dict[str, str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for classification in classifications:
        modelname = classification["modelname"].strip()
        problem_id = classification["problem_id"].strip()
        model = models.get(modelname)
        if model is None:
            errors.append(f"unknown model {modelname!r} for {problem_id}")
            continue
        patch_path = model_patch_path(model, problem_id)
        if not patch_path.is_file():
            errors.append(f"missing model patch {patch_path}")
            continue
        gold_patch = gold_patches.get(problem_id)
        if gold_patch is None:
            errors.append(f"missing gold patch for {problem_id}")
            continue

        model_loc = patch_loc(patch_path.read_text(encoding="utf-8"))
        gold_loc = patch_loc(gold_patch)
        if gold_loc.changed == 0:
            errors.append(f"zero-LOC gold patch for {problem_id}")
            continue
        ratio = model_loc.changed / gold_loc.changed
        relation = (
            "larger"
            if model_loc.changed > gold_loc.changed
            else "equal"
            if model_loc.changed == gold_loc.changed
            else "smaller"
        )
        rows.append(
            {
                "classification_id": classification["classification_id"].strip(),
                "modelname": modelname,
                "problem_id": problem_id,
                "model_patch_path": package_relative(patch_path),
                "gold_patch_source": f"data/SWE-bench_Verified.jsonl#{problem_id}",
                "model_added_loc": model_loc.added,
                "model_deleted_loc": model_loc.deleted,
                "model_changed_loc": model_loc.changed,
                "gold_added_loc": gold_loc.added,
                "gold_deleted_loc": gold_loc.deleted,
                "gold_changed_loc": gold_loc.changed,
                "model_to_gold_changed_loc_ratio": round(ratio, 6),
                "size_relation": relation,
            }
        )

    if errors:
        preview = "\n".join(f"- {error}" for error in errors[:10])
        suffix = f"\n... and {len(errors) - 10} more" if len(errors) > 10 else ""
        raise ValueError(f"Could not resolve {len(errors)} patch pair(s):\n{preview}{suffix}")
    return rows


def comparison_row(model: str, rows: list[dict[str, object]]) -> ComparisonRow:
    return ComparisonRow(
        model=model,
        pairs=len(rows),
        larger=sum(row["size_relation"] == "larger" for row in rows),
        equal=sum(row["size_relation"] == "equal" for row in rows),
        smaller=sum(row["size_relation"] == "smaller" for row in rows),
    )


def build_table(
    detail_rows: list[dict[str, object]], model_order: list[str]
) -> list[ComparisonRow]:
    table = []
    for modelname in model_order:
        rows = [row for row in detail_rows if row["modelname"] == modelname]
        table.append(comparison_row(MODEL_DISPLAY_NAMES.get(modelname, modelname), rows))
    table.append(comparison_row("Overall", detail_rows))
    return table


def verify_paper_values(table: list[ComparisonRow], detail_rows: list[dict[str, object]]) -> float:
    observed = tuple(
        (row.model, row.pairs, row.larger, row.equal, row.smaller) for row in table
    )
    if observed != EXPECTED_PAPER_ROWS:
        raise ValueError(
            "Computed patch-size table does not match the paper. "
            f"Expected {EXPECTED_PAPER_ROWS!r}; observed {observed!r}"
        )
    median_ratio = statistics.median(
        float(row["model_to_gold_changed_loc_ratio"]) for row in detail_rows
    )
    if f"{median_ratio:.2f}" != "1.67":
        raise ValueError(
            f"Expected paper median size ratio 1.67; observed {median_ratio:.6f}"
        )
    return median_ratio


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_table(table: list[ComparisonRow]) -> str:
    display_rows = [row.as_csv_row() for row in table]
    widths = {
        field: max(len(field), *(len(str(row[field])) for row in display_rows))
        for field in TABLE_FIELDS
    }
    gap = "  "
    header = gap.join(
        f"{field:<{widths[field]}}" if field == "Model" else f"{field:>{widths[field]}}"
        for field in TABLE_FIELDS
    )
    lines = [header, "-" * len(header)]
    for row in display_rows:
        lines.append(
            gap.join(
                f"{str(row[field]):<{widths[field]}}"
                if field == "Model"
                else f"{str(row[field]):>{widths[field]}}"
                for field in TABLE_FIELDS
            )
        )
    lines.append("-" * len(header))
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifications", type=Path, default=DEFAULT_CLASSIFICATIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--detail-output", type=Path, default=DEFAULT_DETAIL_OUTPUT)
    parser.add_argument("--table-output", type=Path, default=DEFAULT_TABLE_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    classifications = read_classifications(args.classifications)
    gold_patches = read_gold_patches(args.dataset)
    models = {model.model_name: model for model in config.models}
    model_order = [model.model_name for model in config.models]

    detail_rows = build_detail_rows(classifications, models, gold_patches)
    table = build_table(detail_rows, model_order)
    median_ratio = verify_paper_values(table, detail_rows)

    write_csv(args.detail_output, DETAIL_FIELDS, detail_rows)
    write_csv(args.table_output, TABLE_FIELDS, [row.as_csv_row() for row in table])

    print("Passing Guard-and-Go model patch size relative to developer patch\n")
    print(render_table(table))
    print(f"\nMedian model/developer changed-LOC ratio: {median_ratio:.2f}x")
    print("Paper-value check: PASS")
    print(f"Wrote detail: {args.detail_output}")
    print(f"Wrote table: {args.table_output}")


if __name__ == "__main__":
    main()
