#!/usr/bin/env python3
"""Compare an eligible deletion metric across global task cohorts by model.

The input is the detail CSV produced by
``utils/calculate_deletion_precision_recall.py``. Tests use only eligible rows
from tasks every configured model passed (``task_group=all_passed``) or every
configured model failed (``task_group=all_failed``). The metric can be
``deletion_recall`` (default) or ``deletion_precision``. Mixed and unknown
tasks are excluded. Cliff's delta uses all-passed as the first group.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "deletion_precision_recall_by_problem.csv"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "statistical_tests"
    / "results"
    / "deletion_recall_mannwhitney_by_model.csv"
)
DEFAULT_OUTPUTS = {
    "deletion_recall": DEFAULT_OUTPUT,
    "deletion_precision": (
        PROJECT_ROOT
        / "statistical_tests"
        / "results"
        / "deletion_precision_mannwhitney_by_model.csv"
    ),
}
METRIC_COLUMNS = tuple(DEFAULT_OUTPUTS)
MODEL_DISPLAY_NAMES = {
    "glm-4_6": "GLM-4.6",
    "gpt5": "GPT-5",
    "kimi_k2": "Kimi-K2",
    "opus-4_5": "Opus-4.5",
    "SalesForce_Sage": "Salesforce SAGE",
}
REQUIRED_COLUMNS = {
    "instance_id",
    "model",
    "status",
    "task_group",
    "metric_status",
}


def cliffs_delta_from_u(u_statistic: float, first_n: int, second_n: int) -> float:
    """Return Cliff's delta for the first group versus the second group.

    Mann-Whitney U gives tied pairs half credit, making
    ``2 * U / (n1 * n2) - 1`` equivalent to the usual pairwise definition
    ``P(first > second) - P(first < second)``.
    """

    if first_n <= 0 or second_n <= 0:
        raise ValueError("Cliff's delta requires two non-empty groups")
    delta = (2.0 * float(u_statistic) / (first_n * second_n)) - 1.0
    return float(np.clip(delta, -1.0, 1.0))


def cliffs_delta_effect_size(delta: float) -> str:
    """Classify Cliff's delta by its conventional absolute-value thresholds."""

    absolute_delta = abs(float(delta))
    if absolute_delta < 0.147:
        return "negligible"
    if absolute_delta < 0.330:
        return "small"
    if absolute_delta < 0.474:
        return "medium"
    return "large"


def interquartile_range(values: np.ndarray) -> float:
    """Return Q3 minus Q1 using NumPy's default linear quantiles."""

    if not len(values):
        return np.nan
    q1, q3 = np.quantile(values, [0.25, 0.75])
    return float(q3 - q1)


def validate_input(
    frame: pd.DataFrame, metric_column: str = "deletion_recall"
) -> pd.DataFrame:
    """Validate and normalize the per-task recall input."""

    if metric_column not in METRIC_COLUMNS:
        raise ValueError(
            f"Unsupported metric {metric_column!r}; choose one of: "
            + ", ".join(METRIC_COLUMNS)
        )
    missing = sorted((REQUIRED_COLUMNS | {metric_column}) - set(frame.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")

    data = frame.copy()
    for column in ("instance_id", "model"):
        values = data[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"Input CSV contains a blank {column}")
        data[column] = values

    duplicates = data.duplicated(["instance_id", "model"], keep=False)
    if duplicates.any():
        examples = (
            data.loc[duplicates, ["instance_id", "model"]]
            .drop_duplicates()
            .head(5)
            .apply(lambda row: f"{row['instance_id']}/{row['model']}", axis=1)
            .tolist()
        )
        raise ValueError(
            "Expected one row per task and model; duplicate pairs include: "
            + ", ".join(examples)
        )

    data["status"] = data["status"].astype("string").str.strip().str.upper()
    data["task_group"] = (
        data["task_group"].astype("string").str.strip().str.lower()
    )
    data["metric_status"] = (
        data["metric_status"].astype("string").str.strip().str.lower()
    )
    data[metric_column] = pd.to_numeric(data[metric_column], errors="coerce")

    eligible = data["metric_status"].eq("eligible")
    invalid_numeric = eligible & data[metric_column].isna()
    if invalid_numeric.any():
        examples = data.loc[invalid_numeric, "instance_id"].head(5).tolist()
        raise ValueError(
            f"Eligible rows must have numeric {metric_column} values; affected tasks include: "
            + ", ".join(examples)
        )

    out_of_range = eligible & ~data[metric_column].between(0.0, 1.0)
    if out_of_range.any():
        examples = data.loc[out_of_range, "instance_id"].head(5).tolist()
        raise ValueError(
            f"Eligible {metric_column} values must be between 0 and 1; affected tasks include: "
            + ", ".join(examples)
        )

    all_passed_mismatch = data["task_group"].eq("all_passed") & ~data[
        "status"
    ].eq("PASS").fillna(False)
    all_failed_mismatch = data["task_group"].eq("all_failed") & ~data[
        "status"
    ].eq("FAIL").fillna(False)
    inconsistent = all_passed_mismatch | all_failed_mismatch
    if inconsistent.any():
        examples = (
            data.loc[inconsistent, ["instance_id", "model", "task_group", "status"]]
            .head(5)
            .apply(
                lambda row: (
                    f"{row['instance_id']}/{row['model']} "
                    f"({row['task_group']}, {row['status']})"
                ),
                axis=1,
            )
            .tolist()
        )
        raise ValueError(
            "Task-group/status inconsistency; all_passed rows must be PASS and "
            "all_failed rows must be FAIL. Affected rows include: "
            + ", ".join(examples)
        )
    return data


def analyze(
    frame: pd.DataFrame, metric_column: str = "deletion_recall"
) -> pd.DataFrame:
    """Compare one deletion metric between global task cohorts per model."""

    data = validate_input(frame, metric_column)
    rows: list[dict[str, object]] = []

    for model, group in data.groupby("model", sort=True):
        all_passed_cohort = group[group["task_group"].eq("all_passed")]
        all_failed_cohort = group[group["task_group"].eq("all_failed")]
        all_passed = all_passed_cohort.loc[
            all_passed_cohort["metric_status"].eq("eligible"), metric_column
        ].to_numpy(dtype=float)
        all_failed = all_failed_cohort.loc[
            all_failed_cohort["metric_status"].eq("eligible"), metric_column
        ].to_numpy(dtype=float)
        outside_target_cohort_n = int(
            (~group["task_group"].isin(["all_passed", "all_failed"])).sum()
        )

        row: dict[str, object] = {
            "model": model,
            "metric": metric_column,
            "total_task_rows": int(len(group)),
            "outside_target_cohort_n": outside_target_cohort_n,
            "all_passed_cohort_n": int(len(all_passed_cohort)),
            "all_passed_eligible_n": int(len(all_passed)),
            "all_passed_excluded_n": int(len(all_passed_cohort) - len(all_passed)),
            "all_failed_cohort_n": int(len(all_failed_cohort)),
            "all_failed_eligible_n": int(len(all_failed)),
            "all_failed_excluded_n": int(len(all_failed_cohort) - len(all_failed)),
            f"all_passed_mean_{metric_column}": (
                float(np.mean(all_passed)) if len(all_passed) else np.nan
            ),
            f"all_passed_median_{metric_column}": (
                float(np.median(all_passed)) if len(all_passed) else np.nan
            ),
            f"all_passed_iqr_{metric_column}": interquartile_range(all_passed),
            f"all_failed_mean_{metric_column}": (
                float(np.mean(all_failed)) if len(all_failed) else np.nan
            ),
            f"all_failed_median_{metric_column}": (
                float(np.median(all_failed)) if len(all_failed) else np.nan
            ),
            f"all_failed_iqr_{metric_column}": interquartile_range(all_failed),
            "alternative": "two-sided",
            "method": "asymptotic",
            "continuity_correction": True,
        }

        if len(all_passed) and len(all_failed):
            combined = np.concatenate([all_passed, all_failed])
            if np.all(combined == combined[0]):
                # SciPy's asymptotic variance is zero when every observation
                # is tied. The samples are identical, so the two-sided null
                # result is p=1 and U is its tie midpoint.
                u_statistic = len(all_passed) * len(all_failed) / 2.0
                p_value = 1.0
            else:
                test = stats.mannwhitneyu(
                    all_passed,
                    all_failed,
                    alternative="two-sided",
                    method="asymptotic",
                    use_continuity=True,
                )
                u_statistic = float(test.statistic)
                p_value = float(test.pvalue)
            delta = cliffs_delta_from_u(
                u_statistic, len(all_passed), len(all_failed)
            )
            row.update(
                {
                    "mann_whitney_u": u_statistic,
                    "p_value_two_sided": p_value,
                    "cliffs_delta_all_passed_vs_all_failed": delta,
                    "cliffs_delta_effect_size": cliffs_delta_effect_size(delta),
                    "test_status": "ok",
                }
            )
        else:
            row.update(
                {
                    "mann_whitney_u": np.nan,
                    "p_value_two_sided": np.nan,
                    "cliffs_delta_all_passed_vs_all_failed": np.nan,
                    "cliffs_delta_effect_size": "not_available",
                    "test_status": "insufficient_group_data",
                }
            )
        rows.append(row)

    results = pd.DataFrame(rows)
    results["p_value_holm"] = np.nan
    results["holm_significant_0_05"] = pd.Series(pd.NA, index=results.index, dtype="boolean")
    valid = results["test_status"].eq("ok") & results["p_value_two_sided"].notna()
    if valid.any():
        rejected, adjusted, _, _ = multipletests(
            results.loc[valid, "p_value_two_sided"].to_numpy(dtype=float),
            alpha=0.05,
            method="holm",
        )
        results.loc[valid, "p_value_holm"] = adjusted
        results.loc[valid, "holm_significant_0_05"] = rejected

    columns = [
        "model",
        "metric",
        "total_task_rows",
        "outside_target_cohort_n",
        "all_passed_cohort_n",
        "all_passed_eligible_n",
        "all_passed_excluded_n",
        "all_failed_cohort_n",
        "all_failed_eligible_n",
        "all_failed_excluded_n",
        f"all_passed_mean_{metric_column}",
        f"all_passed_median_{metric_column}",
        f"all_passed_iqr_{metric_column}",
        f"all_failed_mean_{metric_column}",
        f"all_failed_median_{metric_column}",
        f"all_failed_iqr_{metric_column}",
        "alternative",
        "method",
        "continuity_correction",
        "mann_whitney_u",
        "p_value_two_sided",
        "p_value_holm",
        "holm_significant_0_05",
        "cliffs_delta_all_passed_vs_all_failed",
        "cliffs_delta_effect_size",
        "test_status",
    ]
    return results[columns]


def run(
    input_path: Path,
    output_path: Path,
    metric_column: str = "deletion_recall",
) -> pd.DataFrame:
    """Load the detail CSV, run the tests, and write the result CSV."""

    results = analyze(pd.read_csv(input_path), metric_column)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


def _format_cli_number(value: object, format_spec: str) -> str:
    """Format one numeric table cell, preserving missing values as n/a."""
    return "n/a" if pd.isna(value) else format(float(value), format_spec)


def render_cli_table(results: pd.DataFrame, metric_column: str) -> str:
    """Render the key per-model statistics as a compact CLI table."""
    passed_median = f"all_passed_median_{metric_column}"
    failed_median = f"all_failed_median_{metric_column}"
    passed_iqr = f"all_passed_iqr_{metric_column}"
    failed_iqr = f"all_failed_iqr_{metric_column}"

    model_labels = [
        MODEL_DISPLAY_NAMES.get(str(model), str(model)) for model in results["model"]
    ]
    model_width = max([len("Model"), *(len(label) for label in model_labels)])
    cohort_width = len("All-passed")
    pair_gap = "    "
    column_gap = "  "
    u_width = 8
    p_width = 10
    delta_width = len("Cliff delta")
    effect_width = len("Effect size")

    cohort_pair_width = cohort_width * 2 + len(column_gap)
    remaining_headers = (
        f"{'U':>{u_width}}{column_gap}"
        f"{'p-Holm':>{p_width}}{column_gap}"
        f"{'Cliff delta':>{delta_width}}{column_gap}"
        f"{'Effect size':<{effect_width}}"
    )
    indent = " " * (model_width + len(column_gap))
    lines = [
        f"Deletion {metric_column.removeprefix('deletion_')}: "
        "all-passed versus all-failed tasks",
        "",
        indent
        + "Median".center(cohort_pair_width)
        + pair_gap
        + "IQR".center(cohort_pair_width),
        f"{'Model':<{model_width}}{column_gap}"
        + f"{'All-passed':>{cohort_width}}{column_gap}"
        + f"{'All-failed':>{cohort_width}}{pair_gap}"
        + f"{'All-passed':>{cohort_width}}{column_gap}"
        + f"{'All-failed':>{cohort_width}}{pair_gap}"
        + remaining_headers,
    ]
    rule = "-" * len(lines[-1])
    lines.append(rule)

    for (_, row), model_label in zip(results.iterrows(), model_labels):
        lines.append(
            f"{model_label:<{model_width}}{column_gap}"
            f"{_format_cli_number(row[passed_median], '.3f'):>{cohort_width}}{column_gap}"
            f"{_format_cli_number(row[failed_median], '.3f'):>{cohort_width}}{pair_gap}"
            f"{_format_cli_number(row[passed_iqr], '.3f'):>{cohort_width}}{column_gap}"
            f"{_format_cli_number(row[failed_iqr], '.3f'):>{cohort_width}}{pair_gap}"
            f"{_format_cli_number(row['mann_whitney_u'], '.1f'):>{u_width}}{column_gap}"
            f"{_format_cli_number(row['p_value_holm'], '.3g'):>{p_width}}{column_gap}"
            f"{_format_cli_number(row['cliffs_delta_all_passed_vs_all_failed'], '.3f'):>{delta_width}}{column_gap}"
            f"{str(row['cliffs_delta_effect_size']):<{effect_width}}"
        )

    lines.append(rule)
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--metric", choices=METRIC_COLUMNS, default="deletion_recall")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV; defaults to a metric-specific path under statistical_tests/results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or DEFAULT_OUTPUTS[args.metric]
    results = run(args.input, output_path, args.metric)
    print(render_cli_table(results, args.metric))
    print(f"\nWrote {len(results)} model comparisons to {output_path}")


if __name__ == "__main__":
    main()
