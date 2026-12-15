#!/usr/bin/env python3
"""Export file/scope/exact-line localization for all-passed tasks only.

This replication-package driver deliberately excludes unrestricted,
all-failed, mixed, and unknown cohorts. A task is selected only when every
configured model's ``report.json`` contains ``resolved: true``.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from export_failure_matrix_excel import (
    Config,
    read_config,
    read_resolved,
    report_path_for,
)
from export_localization_elbow import (
    GOLD_DIAGNOSTIC_KEYS,
    GoldInstance,
    aggregate_group,
    analyze_model_overlap,
    compute_gold_instance,
    load_dataset,
    plot_all_passed_level,
    rate,
    read_model_patch,
    write_detail_csv,
)
from filter_by_deleted_lines import SourceFetcher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "failure_matrix_config.json"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "SWE-bench_Verified.jsonl"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / ".source_cache"
DEFAULT_DETAIL_OUTPUT = (
    PROJECT_ROOT / "data" / "deletion_localization_all_passed_detail.csv"
)
DEFAULT_SUMMARY_OUTPUT = (
    PROJECT_ROOT / "data" / "deletion_localization_all_passed_summary.csv"
)
DEFAULT_UNIT_PLOT_OUTPUT = (
    PROJECT_ROOT / "data" / "deletion_localization_all_passed_unit.png"
)
DEFAULT_UNIT_PDF_OUTPUT = (
    PROJECT_ROOT / "data" / "deletion_localization_all_passed_unit.pdf"
)

MODEL_DISPLAY_NAMES = {
    "glm-4_6": "GLM-4.6",
    "gpt5": "GPT-5",
    "kimi_k2": "Kimi-K2",
    "opus-4_5": "Opus-4.5",
    "SalesForce_Sage": "Salesforce SAGE",
}


def select_all_passed_records(
    records: list[dict], config: Config
) -> list[dict]:
    """Return records whose outcome is resolved=true for every model."""
    selected: list[dict] = []
    for record in records:
        instance_id = str(record["instance_id"])
        statuses = [
            read_resolved(report_path_for(model, instance_id), instance_id)
            for model in config.models
        ]
        if statuses and all(status is True for status in statuses):
            selected.append(record)
    return selected


def analyze_all_passed(
    records: list[dict], config: Config, fetcher: SourceFetcher
) -> tuple[
    list[GoldInstance],
    list[dict],
    dict[str, tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str]]],
]:
    """Perform localization only for the preselected all-passed records."""
    gold_instances = [compute_gold_instance(record, fetcher) for record in records]

    patch_cache: dict[str, dict] = {}
    overlap_cache: dict[str, dict] = {}
    for model in config.models:
        patch_cache[model.model_name] = {}
        overlap_cache[model.model_name] = {}
        for gold in gold_instances:
            if not gold.files:
                continue
            model_patch, patch_status = read_model_patch(model, gold.instance_id)
            patch_cache[model.model_name][gold.instance_id] = (
                model_patch,
                patch_status,
            )
            overlap_cache[model.model_name][gold.instance_id] = {
                file_path: analyze_model_overlap(gold_file, model_patch)
                for file_path, gold_file in gold.files.items()
            }

    F, ff, D, P, model_stats, diagnostics, detail_rows = aggregate_group(
        gold_instances,
        config,
        patch_cache,
        overlap_cache,
        "all_passed",
        None,
    )
    group_results = {
        "all_passed": (F, ff, D, P, model_stats, diagnostics)
    }
    return gold_instances, detail_rows, group_results


def write_all_passed_summary(
    config: Config,
    group_results: dict[
        str, tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str]]
    ],
    output_path: Path,
) -> None:
    """Write all-passed unit-level localization rows only."""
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
        "missing_patch_file_count",
        "empty_patch_count",
        "parse_failed_count",
        "header_repaired_count",
        "apply_failed_count",
        "model_post_ast_failed_count",
        *[f"{key}_count" for key in GOLD_DIAGNOSTIC_KEYS],
    ]
    F, ff, D, _P, model_stats, diagnostics = group_results["all_passed"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model in config.models:
            stats = model_stats[model.model_name]
            writer.writerow(
                {
                    "task_group": "all_passed",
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
                    "missing_patch_file_count": stats["missing_patch_file"],
                    "empty_patch_count": stats["empty_patch"],
                    "parse_failed_count": stats["parse_failed"],
                    "header_repaired_count": stats["header_repaired"],
                    "apply_failed_count": stats["apply_failed"],
                    "model_post_ast_failed_count": stats["model_post_ast_failed"],
                    **{
                        f"{key}_count": diagnostics.get(key, 0)
                        for key in GOLD_DIAGNOSTIC_KEYS
                    },
                }
            )


def render_cli_table(
    config: Config,
    group_results: dict[
        str, tuple[int, int, int, int, dict[str, dict[str, int]], Counter[str]]
    ],
) -> str:
    """Render unit-level file, scope, and exact-line localization rates."""
    F, ff, D, P, model_stats, _diagnostics = group_results["all_passed"]
    model_width = max(
        len("Model"),
        *(
            len(MODEL_DISPLAY_NAMES.get(model.model_name, model.model_name))
            for model in config.models
        ),
    )
    metric_width = len("Exact line")
    gap = "  "
    group_width = metric_width * 3 + len(gap) * 2
    indent = " " * (model_width + len(gap))
    lines = [
        "All-passed deletion localization",
        "",
        indent
        + "Unit-level localization rate".center(group_width),
        f"{'Model':<{model_width}}{gap}"
        + f"{'File':>{metric_width}}{gap}{'Scope':>{metric_width}}{gap}{'Exact line':>{metric_width}}",
    ]
    rule = "-" * len(lines[-1])
    lines.append(rule)
    for model in config.models:
        stats = model_stats[model.model_name]
        label = MODEL_DISPLAY_NAMES.get(model.model_name, model.model_name)
        unit_rates = (
            100.0 * stats["F2"] / F if F else 0.0,
            100.0 * stats["ff2"] / ff if ff else 0.0,
            100.0 * stats["d2"] / D if D else 0.0,
        )
        values = [f"{value:.1f}%" for value in unit_rates]
        lines.append(
            f"{label:<{model_width}}{gap}"
            + gap.join(f"{value:>{metric_width}}" for value in values)
        )
    lines.append(rule)
    lines.append(f"Eligible all-passed problems: P={P}; files={F}; scopes={ff}; lines={D}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only the included base-source cache.",
    )
    parser.add_argument("--detail-output", type=Path, default=DEFAULT_DETAIL_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument("--unit-plot-output", type=Path, default=DEFAULT_UNIT_PLOT_OUTPUT)
    parser.add_argument("--unit-pdf-output", type=Path, default=DEFAULT_UNIT_PDF_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    dataset_records = load_dataset(args.dataset)
    all_passed_records = select_all_passed_records(dataset_records, config)
    fetcher = SourceFetcher(args.cache_dir, offline=args.offline)

    _gold_instances, detail_rows, group_results = analyze_all_passed(
        all_passed_records, config, fetcher
    )
    write_detail_csv(detail_rows, args.detail_output)
    write_all_passed_summary(config, group_results, args.summary_output)
    plot_all_passed_level(
        config,
        group_results,
        "unit",
        args.unit_plot_output,
        args.unit_pdf_output,
    )

    print(f"Dataset records: {len(dataset_records)}")
    print(f"Tasks solved by every configured model: {len(all_passed_records)}")
    print(f"Source fetch failures: {fetcher.failures}")
    print()
    print(render_cli_table(config, group_results))
    print(f"\nWrote all-passed detail CSV: {args.detail_output}")
    print(f"Wrote all-passed summary CSV: {args.summary_output}")
    print(f"Wrote all-passed unit-level plot: {args.unit_plot_output}")
    print(f"Wrote all-passed unit-level PDF: {args.unit_pdf_output}")


if __name__ == "__main__":
    main()
