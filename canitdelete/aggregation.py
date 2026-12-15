"""Frozen aggregation, clustered uncertainty, and ambiguity bounds."""

from __future__ import annotations

import collections
import math
import random
from typing import Any, Callable, Iterable

from .config import Phase1Config


Record = dict[str, Any]
Predicate = Callable[[Record], bool]


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _quantile(sorted_values: list[float], probability: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def task_clustered_fraction(
    records: list[Record],
    numerator: Predicate,
    denominator: Predicate,
    config: Phase1Config,
) -> dict[str, Any]:
    numerator_count = sum(numerator(record) for record in records)
    denominator_count = sum(denominator(record) for record in records)
    observed = rate(numerator_count, denominator_count)

    grouped: dict[str, list[Record]] = collections.defaultdict(list)
    for record in records:
        grouped[str(record["task_id"])].append(record)
    task_ids = sorted(grouped)
    rng = random.Random(config.bootstrap_seed)
    replicates: list[float] = []
    for _ in range(config.bootstrap_replicates):
        sampled = [rng.choice(task_ids) for _task in task_ids]
        sample_numerator = 0
        sample_denominator = 0
        for task_id in sampled:
            for record in grouped[task_id]:
                sample_numerator += int(numerator(record))
                sample_denominator += int(denominator(record))
        if sample_denominator:
            replicates.append(sample_numerator / sample_denominator)
    replicates.sort()
    alpha = (1.0 - config.confidence_level) / 2.0
    return {
        "numerator": numerator_count,
        "denominator": denominator_count,
        "estimate": observed,
        "confidence_level": config.confidence_level,
        "ci_lower": _quantile(replicates, alpha),
        "ci_upper": _quantile(replicates, 1.0 - alpha),
        "bootstrap_replicates_requested": config.bootstrap_replicates,
        "bootstrap_replicates_used": len(replicates),
        "bootstrap_seed": config.bootstrap_seed,
        "cluster_unit": "task_id",
    }


def ambiguity_bounds(records: Iterable[Record]) -> dict[str, Any]:
    values = list(records)
    under = sum(record["structural_task_outcome"] == "under_deletion_failure" for record in values)
    complete = sum(
        record["structural_task_outcome"] == "complete_deletion_noncanonical_failure"
        for record in values
    )
    indeterminate = sum(
        record["structural_task_outcome"] == "structurally_indeterminate"
        for record in values
    )
    denominator = under + complete + indeterminate
    return {
        "under_deletion": under,
        "complete_deletion_noncanonical": complete,
        "structurally_indeterminate": indeterminate,
        "failure_or_indeterminate_denominator": denominator,
        "observed_assessable_rate": rate(under, under + complete),
        "worst_case_lower": rate(under, denominator),
        "worst_case_upper": rate(under + indeterminate, denominator),
    }


def counts_by(records: Iterable[Record], field: str) -> dict[str, int]:
    return dict(sorted(collections.Counter(str(record[field]) for record in records).items()))


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def language_macro_bootstrap(
    records: list[Record],
    material_languages: set[str],
    config: Phase1Config,
) -> dict[str, Any]:
    def language_rate(sample: list[Record], language: str) -> float | None:
        subset = [record for record in sample if record["language"] == language]
        under = sum(record["structural_task_outcome"] == "under_deletion_failure" for record in subset)
        complete = sum(
            record["structural_task_outcome"] == "complete_deletion_noncanonical_failure"
            for record in subset
        )
        return rate(under, under + complete)

    language_estimates = {
        language: language_rate(records, language) for language in sorted(material_languages)
    }
    usable = [value for value in language_estimates.values() if value is not None]
    estimate = sum(usable) / len(usable) if usable else None

    grouped: dict[str, list[Record]] = collections.defaultdict(list)
    for record in records:
        grouped[str(record["task_id"])].append(record)
    task_ids = sorted(grouped)
    rng = random.Random(config.bootstrap_seed + 1)
    replicates: list[float] = []
    for _ in range(config.bootstrap_replicates):
        sample: list[Record] = []
        for task_id in (rng.choice(task_ids) for _task in task_ids):
            sample.extend(grouped[task_id])
        estimates = [language_rate(sample, language) for language in sorted(material_languages)]
        available = [value for value in estimates if value is not None]
        if len(available) == len(material_languages) and available:
            replicates.append(sum(available) / len(available))
    replicates.sort()
    alpha = (1.0 - config.confidence_level) / 2.0
    return {
        "material_languages": sorted(material_languages),
        "language_estimates": language_estimates,
        "estimate": estimate,
        "ci_lower": _quantile(replicates, alpha),
        "ci_upper": _quantile(replicates, 1.0 - alpha),
        "bootstrap_replicates_used": len(replicates),
        "weighting": "equal_language_macro",
    }
