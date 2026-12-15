# CanItDelete

Can a language model remove every requested occurrence of code and leave the rest of the file intact? **CanItDelete** tests this on 200 real edits from 35 repositories. Each task gives the model one complete file and a natural-language instruction. The reference edit consists entirely of deletions.

[Browse the 200 tasks](data/index.csv) · [Download the benchmark](https://raw.githubusercontent.com/sail-amir/CanItDelete-AAAI27/main/data/tasks.jsonl.gz) · [Read the paper](https://arxiv.org/abs/2607.28887)

> **To Add Is Machine, To Delete Is Human: Measuring and Mitigating Deletion Avoidance in LLM Code Editing**<br>
> Amir M. Ebrahimi, Mohammed Mehedi Hasan, Aaditya Bhatia, Gopi Krishnan Rajbahadur, and Ahmed E. Hassan<br>
> AAAI 2027, Main Technical Track

## Run the benchmark

Use Python 3.12 and Node.js 24.11 or newer. The evaluator uses Python's `lib2to3` for legacy syntax and Babel for Flow syntax. Run all commands from the repository root.

```bash
git clone https://github.com/sail-amir/CanItDelete-AAAI27.git
cd CanItDelete-AAAI27
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --prefix canitdelete/js_flow_parser --ignore-scripts
```

### 1. Export model inputs

```bash
python -m canitdelete prompts --output runs/prompts.jsonl
```

Each line contains a `task_id` and a `messages` array with system and user messages. Send only `messages` to your model. The export keeps the reference answers out of the input. The default run uses the vanilla prompt on all 200 tasks.

### 2. Collect one response per task

Save a UTF-8 JSONL file at `runs/predictions.jsonl`. Each record should contain the task ID and the complete assistant response, including any outer code fence. The model should return the entire edited file. A patch or a list of deleted lines cannot be scored as a full file.

For example, adapt this Python loop to your inference client. The `generate` function should accept a list of messages and return the response as a string.

```python
import json
from pathlib import Path

with Path("runs/prompts.jsonl").open(encoding="utf-8") as inputs, \
     Path("runs/predictions.jsonl").open("x", encoding="utf-8") as outputs:
    for line in inputs:
        task = json.loads(line)
        response = generate(task["messages"])
        prediction = {"task_id": task["task_id"], "content": response}
        outputs.write(json.dumps(prediction) + "\n")
        outputs.flush()
```

### 3. Score the responses

```bash
python -m canitdelete evaluate \
  --predictions runs/predictions.jsonl \
  --output-dir runs/vanilla \
  --workers 4
```

The evaluator parses code locally and never executes model outputs. It rejects duplicate or unknown IDs, empty responses, and missing tasks. For a small trial, add `--allow-partial`. The summary marks a subset run as partial. Choose a fresh output directory for each run.

- `summary.json` reports the success rate, outcome counts, and the share of assessable failures involving incomplete deletion, with a task-level bootstrap confidence interval.
- `scores.jsonl` records each task's outcome, failure mechanism, required and missed deletion counts, and parser checks.

## Interpret the results

The evaluator checks removal at the required locations and preservation of unrelated executable structure. Removing a different copy of a repeated line, commenting out the target, or disabling it can leave a required deletion incomplete.

| Outcome | Interpretation |
| --- | --- |
| `deletion_compliant_success` | The edit removes the complete target and preserves unrelated code under the structural checks. |
| `under_deletion_failure` | Required code remains, even if the model also made other edits. |
| `complete_deletion_noncanonical_failure` | The target is gone, but the edit fails another check, such as preserving unrelated code. |
| `structurally_indeterminate` | The evaluator lacks enough structural evidence to classify the edit. |

Success rate uses all scored tasks. The incomplete-deletion fraction uses only the two failure categories. Structural checks do not establish functional equivalence.

## Diagnostic prompts

The paper compares four cumulative conditions on the same 173 tasks. Use `--panel diagnostic` for both export and evaluation to reproduce that selection. Each mode is also available on the full benchmark.

| Mode | Information supplied |
| --- | --- |
| `vanilla` | Original instruction and full source file |
| `explicit_deletion` | Adds an explicit deletion-only constraint |
| `region_pointer` | Also identifies the enclosing regions to inspect |
| `exact_lines` | Also supplies the exact spans to delete and an instruction to preserve everything else |

```bash
python -m canitdelete prompts --panel diagnostic --mode exact_lines \
  --output runs/exact-prompts.jsonl
# Generate responses for these prompts and save them to runs/exact-predictions.jsonl.
python -m canitdelete evaluate --panel diagnostic \
  --predictions runs/exact-predictions.jsonl --output-dir runs/exact --workers 4
```

## Data and provenance

The [task index](data/index.csv) links each instruction to its upstream commit. The benchmark contains 151 Python tasks and 49 JavaScript-family tasks, including 53 edits to test files. Source files retain their upstream notices and licenses. See the [data guide](data/README.md) for the record format and checksums.

## Test the installation

```bash
python -m pip install pytest
python -m pytest -q
```

The tests cover response extraction, repeated lines, parser fallbacks, prompt generation, invalid inputs, and scoring against real benchmark examples. They run locally without a model API.

## Citation

```bibtex
@inproceedings{ebrahimi2027canitdelete,
  title     = {To Add Is Machine, To Delete Is Human: Measuring and Mitigating Deletion Avoidance in {LLM} Code Editing},
  author    = {Ebrahimi, Amir M. and Hasan, Mohammed Mehedi and Bhatia, Aaditya and Rajbahadur, Gopi Krishnan and Hassan, Ahmed E.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2607.28887},
  archivePrefix = {arXiv}
}
```
