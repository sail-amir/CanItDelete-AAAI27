"""Evaluate one set of responses against the local benchmark."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .aggregation import counts_by, task_clustered_fraction
from .config_v3 import Phase1V3Config
from .dataset import DATA, load_tasks
from .parsers_v3 import parse_source, parser_registry
from .score import _runtime_dependency_hashes, prepare, score


def check_parsers():
    """Fail early if a missing parser would change structural scores."""
    flow = parse_source("javascript", "type T = {| +x: number |};", "example.js")
    if not flow.parse_success:
        raise ValueError("Install Node.js and run npm ci --prefix canitdelete/js_flow_parser")
    legacy = parse_source("python", "print 1L\n", "example.py")
    if not legacy.parse_success:
        raise ValueError("The Python 2 grammar requires Python 3.11 or 3.12 with lib2to3")


def read_predictions(path, tasks, allow_partial=False):
    """Use only task_id and content from each untrusted prediction."""
    responses = {}
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {number} ({exc.msg})") from exc
            if not isinstance(row, dict) or not isinstance(row.get("task_id"), str):
                raise ValueError(f"Expected a JSON object with a task_id on line {number}")
            task_id = row["task_id"]
            if task_id not in tasks:
                raise ValueError(f"Unknown task_id {task_id!r} for this panel on line {number}")
            if task_id in responses:
                raise ValueError(f"Duplicate task_id {task_id} on line {number}")
            if not isinstance(row.get("content"), str) or not row["content"].strip():
                raise ValueError(f"Expected nonempty string content for {task_id} on line {number}")
            responses[task_id] = row["content"]
    if not responses:
        raise ValueError("No predictions found")
    if not allow_partial and len(responses) != len(tasks):
        raise ValueError(f"Expected {len(tasks)} predictions, got {len(responses)}. "
                         "Use --allow-partial only for a subset.")
    return responses


def _score_one(task, content):
    return score(prepare(task), content)


def summarize(records):
    outcomes = counts_by(records, "structural_task_outcome")
    successes = outcomes.get("deletion_compliant_success", 0)
    failed = {"under_deletion_failure", "complete_deletion_noncanonical_failure"}
    return {
        "scored": len(records),
        "successes": successes,
        "success_rate": successes / len(records),
        "outcomes": outcomes,
        "mechanisms": counts_by(records, "mechanism_label"),
        "under_deletion_among_assessable_failures": task_clustered_fraction(
            records,
            lambda r: r["under_deletion"],
            lambda r: r["structural_task_outcome"] in failed,
            Phase1V3Config(),
        ),
    }


def evaluate(predictions, output_dir, panel="full", allow_partial=False, workers=1):
    tasks = load_tasks(panel)
    responses = read_predictions(predictions, tasks, allow_partial)
    output_dir = Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Choose a new or empty results directory ({output_dir} exists)")
    check_parsers()
    ids = [task_id for task_id in tasks if task_id in responses]
    if workers == 1:
        records = [_score_one(tasks[key], responses[key]) for key in ids]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(ids))) as pool:
            records = list(pool.map(_score_one, map(tasks.get, ids), map(responses.get, ids)))
    summary = {
        "panel": panel,
        "panel_size": len(tasks),
        "partial": len(records) != len(tasks),
        **summarize(records),
        "parsers": parser_registry(),
        "parser_files_sha256": _runtime_dependency_hashes(),
        "tasks_sha256": hashlib.sha256((DATA / "tasks.jsonl.gz").read_bytes()).hexdigest(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "scores.jsonl").open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    return summary
