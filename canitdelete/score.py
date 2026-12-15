"""Apply the CanItDelete v3 scoring rules to full-file responses."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .config_v3 import Phase1V3Config
from .deletion import build_deletion_map, decision_record
from .deletion_v3 import evaluate_gate
from .extraction import extract_generated_code
from .models import DeletionMap, ParseSnapshot, TaskRecord
from .parsers_v3 import parse_source


def _runtime_dependency_hashes() -> dict[str, str]:
    directory = Path(__file__).resolve().parent / "js_flow_parser"
    return {
        f"js_flow_parser/{name}": hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("parse_flow.js", "package.json", "package-lock.json")
    }


@dataclass(frozen=True)
class Reference:
    """Parsed reference data shared by responses to the same task."""

    task: TaskRecord
    deletions: DeletionMap
    before: ParseSnapshot
    after: ParseSnapshot
    config: Phase1V3Config


def prepare(row: dict) -> Reference:
    task = TaskRecord(
        task_id=row["task_id"], repo_url=row["repo_url"], commit_sha=row["commit_sha"],
        file_path=row["file_path"], language=row["language"], instruction=row["instruction"],
        code_before=row["code_before"], code_after=row["code_after"], difficulty_rank=None,
    )
    config = Phase1V3Config()
    deletions = build_deletion_map(task.code_before, task.code_after, config.deletion_context_lines)
    if not deletions.valid_deletion_only or not deletions.required_units:
        raise ValueError(f"Invalid deletion target in task {task.task_id}")
    return Reference(
        task, deletions,
        parse_source(task.language, task.code_before, task.file_path),
        parse_source(task.language, task.code_after, task.file_path),
        config,
    )


def score(reference: Reference, content: str) -> dict:
    """Parse a model's full response and classify the edit without executing it."""
    task = reference.task
    extraction = extract_generated_code(content)
    generated = parse_source(task.language, extraction.code, task.file_path)
    decision, _ = evaluate_gate(
        task, extraction, reference.deletions, reference.before, reference.after,
        generated, reference.config,
    )
    return {
        "task_id": task.task_id,
        "language": task.language,
        "under_deletion": decision.structural_task_outcome == "under_deletion_failure",
        **decision_record(decision),
    }
