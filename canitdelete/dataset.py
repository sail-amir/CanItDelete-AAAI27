"""Read the released tasks or export prompts without reference solutions."""

import gzip
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MODES = ("vanilla", "explicit_deletion", "region_pointer", "exact_lines")
PANELS = {"full": 200, "diagnostic": 173}


def _records(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load_tasks(panel="full"):
    """Return the trusted task records keyed by stable task ID."""
    tasks = {row["task_id"]: row for row in _records("tasks.jsonl.gz")}
    if panel == "diagnostic":
        ids = set(json.loads((DATA / "diagnostic_panel.json").read_text(encoding="utf-8")))
        tasks = {key: task for key, task in tasks.items() if key in ids}
    if len(tasks) != PANELS[panel]:
        raise ValueError(f"Expected {PANELS[panel]} unique tasks for {panel}")
    return tasks


def prompts(mode="vanilla", panel="full"):
    """Yield only task IDs and input messages for the requested experiment."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}")
    tasks = load_tasks(panel)
    variants = {row["task_id"]: row["modes"][mode] for row in _records("diagnostic_modes.jsonl.gz")}
    for task_id, task in tasks.items():
        variant = variants[task_id]
        # Keep the original formatting and source, including internal code fences.
        question = task["question"]
        marker = f"Instruction: {task['instruction']}\n\nOriginal code:"
        if question.count(marker) != 1:
            raise ValueError(f"Unexpected question template for {task_id}")
        question = question.replace(marker, f"Instruction: {variant['instruction']}\n\nOriginal code:", 1)
        yield {
            "task_id": task_id,
            "messages": [
                {"role": "system", "content": variant["system_prompt"]},
                {"role": "user", "content": question},
            ],
        }
