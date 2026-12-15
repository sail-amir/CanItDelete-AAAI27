# CanItDelete data

[Browse all 200 instructions and source commits](index.csv)

The benchmark selects one file per repository and commit pair. Each selected file contains a deletion-only change. Other files in the original commit may have changed in other ways.

| File | Contents |
| --- | --- |
| [tasks.jsonl.gz](tasks.jsonl.gz) | 200 tasks with input files, instructions, original vanilla prompts, and reference edits |
| [diagnostic_modes.jsonl.gz](diagnostic_modes.jsonl.gz) | Four prompt variants per task, with localization regions and exact-span metadata |
| [diagnostic_panel.json](diagnostic_panel.json) | IDs of the 173 tasks used for the paired comparison across five models |
| [index.csv](index.csv) | Repository, path, instruction, test-file flag, diagnostic-panel membership, and source commit for every task |
| [SHA256SUMS](SHA256SUMS) | Checksums of the four data files |

## Read a task

From the repository root, use the Python standard library to read one JSON object per line.

```python
import gzip
import json

with gzip.open("data/tasks.jsonl.gz", "rt", encoding="utf-8") as stream:
    task = json.loads(next(stream))

print(task["task_id"], task["instruction"])
```

Each record contains the following fields.

| Fields | Meaning |
| --- | --- |
| `task_id` | First 20 hexadecimal characters of SHA-256 over the UTF-8 encoding of `repo_url`, `commit_sha`, and `file_path` joined with NUL characters |
| `repo_url`, `commit_sha`, `file_path` | Source repository, commit implementing the change, and path of the selected file |
| `language` | `python` or `javascript` |
| `instruction` | Requested edit in natural language |
| `code_before`, `code_after` | Full original file and full reference solution |
| `system_prompt`, `question` | System and user messages for vanilla evaluation |

Use the [prompt exporter](../README.md#1-export-model-inputs) for inference. It selects the system message and instruction for the requested mode and preserves the original source. Keep `code_after` for evaluation. The diagnostic file includes hints that would reveal parts of the reference edit in the vanilla setting.

## Verify the files

Run the following command from the repository root on Linux.

```bash
(cd data && sha256sum -c SHA256SUMS)
```

The Python test suite also verifies all four files and recomputes the task IDs.
