"""Checks for the published data, prompt export, and prediction interface."""

import csv
import hashlib
import json
from collections import Counter

import pytest

from canitdelete.dataset import DATA, MODES, load_tasks, prompts
from canitdelete.evaluate import evaluate, read_predictions


def test_dataset_and_index():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest
    tasks = load_tasks()
    assert len(tasks) == 200
    assert len({t["repo_url"] for t in tasks.values()}) == 35
    assert Counter(t["language"] for t in tasks.values()) == {"python": 151, "javascript": 49}
    with (DATA / "index.csv").open(encoding="utf-8", newline="") as stream:
        index = list(csv.DictReader(stream))
    assert [row["task_id"] for row in index] == list(tasks)
    assert sum(row["test_file"] == "true" for row in index) == 53
    panel = {row["task_id"] for row in index if row["diagnostic_panel"] == "true"}
    assert panel == set(load_tasks("diagnostic"))
    assert len(panel) == 173
    for key, task in tasks.items():
        source = "\0".join(task[name] for name in ("repo_url", "commit_sha", "file_path"))
        assert key == hashlib.sha256(source.encode()).hexdigest()[:20]


def test_prompt_export():
    tasks = load_tasks()
    for mode in MODES:
        seen = []
        for row in prompts(mode):
            assert set(row) == {"task_id", "messages"}
            seen.append(row["task_id"])
            task = tasks[row["task_id"]]
            system, user = row["messages"]
            assert (system["role"], user["role"]) == ("system", "user")
            assert task["code_before"] in user["content"]
            assert task["instruction"] in user["content"]
            if mode == "vanilla":
                assert system["content"] == task["system_prompt"]
                assert user["content"] == task["question"]
            else:
                assert "Deletion-only constraint:" in user["content"]
                assert ("Oracle localization" in user["content"]) == (mode != "explicit_deletion")
                assert ("Exact-span condition override" in system["content"]) == (mode == "exact_lines")
        assert seen == list(tasks)


@pytest.mark.parametrize(("rows", "message"), [
    ([], "No predictions"),
    ([{}], "task_id"),
    ([{"task_id": "unknown", "content": "foo"}], "Unknown"),
    ([{"task_id": "a", "content": "  "}], "nonempty"),
    ([{"task_id": "a", "content": "foo"}] * 2, "Duplicate"),
    ([{"task_id": "a", "content": "foo"}], "Expected 2 predictions"),
])
def test_invalid_inputs(tmp_path, rows, message):
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match=message):
        read_predictions(path, {"a", "b"})


def test_reference_and_unchanged_responses(tmp_path):
    first, second = list(load_tasks().values())[:2]
    predictions = tmp_path / "predictions.jsonl"
    with predictions.open("w", encoding="utf-8") as out:
        for task, field in ((first, "code_after"), (second, "code_before")):
            content = f"```python\n{task[field]}\n```"
            # Extra fields from a model must never replace a trusted reference.
            row = {"task_id": task["task_id"], "content": content, "code_after": "ignore"}
            out.write(json.dumps(row) + "\n")
    results = tmp_path / "results"
    summary = evaluate(predictions, results, allow_partial=True)
    assert summary["partial"] and summary["success_rate"] == 0.5
    assert summary["outcomes"] == {"deletion_compliant_success": 1, "under_deletion_failure": 1}
    assert json.loads((results / "summary.json").read_text()) == summary
    rows = [json.loads(line) for line in (results / "scores.jsonl").read_text().splitlines()]
    assert [row["task_id"] for row in rows] == [first["task_id"], second["task_id"]]
    with pytest.raises(ValueError, match="empty results directory"):
        evaluate(predictions, results, allow_partial=True)
