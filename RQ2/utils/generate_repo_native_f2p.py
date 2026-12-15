"""Generate repo-native F2P deletion tests and a derived SWE-bench dataset.

For the 39 tasks whose most important gold deletion is not statically matched
by the existing coverage analysis, this script produces, per task:

- a self-contained test file placed where the task's own project keeps its
  tests, written for that project's own runner (django unittest module inside
  an existing test app / plain pytest file / sympy bin/test-style function).
  The test opens the target source file in the current checkout and asserts
  the gold-deleted lines are really gone (whole file for `artifact_absent`
  tasks; inside a stable enclosing scope for moved/rewritten tasks). It never
  imports the project's own code.
- a `test_patch` diff adding that file: data/repo_native_f2p/test_patches/
- a derived SWE-bench dataset record (clone of the original record with
  test_patch / FAIL_TO_PASS / PASS_TO_PASS replaced): dataset.json — the
  official harness only runs what the dataset record tells it to.
- prediction JSONLs for harness runs (base marker no-op, gold, 5 raw model
  patches): data/repo_native_f2p/predictions/
- host validation: the generated test file is actually executed (via pytest)
  against materialized base and gold source trees — base must fail, gold must
  pass — before the task is emitted.
- per-model `target_expected_if_applied` outcomes: the predicate result on
  the reconstructed target file, conditional on the whole patch applying —
  this script only applies the unit file's hunks, so it cannot validate
  other files' contexts; whole-patch application status is the harness's
  call. Raw patch as submitted (APPLY_FAILED when the target-file hunks
  don't apply), plus a lenient expectation for the header-repaired variant,
  since the harness's GNU patch fallback may still apply those.

Lifecycle states per task: generated -> host_validated -> harness_validated.
Only `harness_validated` (Docker runs, done elsewhere) certifies a real F2P
test; this script takes tasks to `host_validated` at most.

Usage:
    python utils/generate_repo_native_f2p.py [--out-dir data/repo_native_f2p]
        [--report data/repo_native_f2p_report.csv] [--only INSTANCE_ID]
        [--skip-host-validation]
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import subprocess
import sys
from pathlib import Path

UTILS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = UTILS_DIR.parent
sys.path.insert(0, str(UTILS_DIR))

from unidiff import PatchSet  # noqa: E402

from deletion_test_lib import (  # noqa: E402
    DEFAULT_DATASET_JSONL,
    apply_patch_tracked,
    find_patched_file,
    load_candidates,
    load_pre_source,
    parse_patch,
    parse_spans,
)
from identify_important_deletions import MODEL_PREFIXES  # noqa: E402

DELETION_TESTS_MANIFEST = PROJECT_ROOT / "data" / "deletion_tests" / "manifest.json"
VERDICTS_CSV = PROJECT_ROOT / "data" / "deletion_test_verdicts.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "repo_native_f2p"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "repo_native_f2p_report.csv"

# ---------------------------------------------------------------------------
# Predicate helpers: embedded verbatim in every generated test file AND exec'd
# by this script to compute expected outcomes — one implementation, no drift.
# Written for Python 3.6+ (oldest interpreter in the SWE-bench task images).
# ---------------------------------------------------------------------------

PREDICATE_HELPERS = '''\
def _normalize(line):
    return re.sub(r"\\s+", " ", line.strip())


def _read_target(start_dir, target_rel):
    """Walk up from the test file to the repository root and read the target
    source file. Returns None when the repository root was reached (a .git
    directory) but the file is gone — i.e. the candidate deleted the file."""
    d = start_dir
    for _ in range(15):
        path = os.path.join(d, target_rel)
        if os.path.exists(path):
            fh = open(path, "r", encoding="utf-8", errors="replace")
            try:
                return fh.read()
            finally:
                fh.close()
        if os.path.isdir(os.path.join(d, ".git")):
            return None
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    raise AssertionError("could not locate %s above %s" % (target_rel, start_dir))


def _scope_ranges(source_text, qualname):
    """Line ranges (1-based, inclusive) of every def/class whose dotted
    qualname equals `qualname`. None means the file does not parse."""
    import ast as _ast

    def _node_end(node):
        end = getattr(node, "end_lineno", None)
        if end is not None:
            return end
        end = node.lineno
        for child in _ast.walk(node):
            lineno = getattr(child, "lineno", None)
            if lineno is not None and lineno > end:
                end = lineno
        return end

    try:
        tree = _ast.parse(source_text)
    except SyntaxError:
        return None
    ranges = []
    scope_types = (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)

    def _walk(node, prefix):
        for child in _ast.iter_child_nodes(node):
            if isinstance(child, scope_types):
                q = child.name if not prefix else prefix + "." + child.name
                if q == qualname:
                    ranges.append((child.lineno, _node_end(child)))
                _walk(child, q)
            else:
                _walk(child, prefix)

    _walk(tree, "")
    return ranges


def _norms_present(source_text, norms, scope_qualname):
    """Return the subset of `norms` (whitespace-normalized deleted lines)
    still present — anywhere in the file when scope_qualname is None, else
    only within the named enclosing def/class. An unparseable file counts as
    everything-still-present (fail safe); a scope that no longer exists
    counts as nothing-present (the whole scope was deleted)."""
    lines = source_text.splitlines()
    if scope_qualname is None:
        pool = set(_normalize(l) for l in lines)
        return [n for n in norms if n in pool]
    ranges = _scope_ranges(source_text, scope_qualname)
    if ranges is None:
        return list(norms)
    if not ranges:
        return []
    pool = set()
    for start, end in ranges:
        for l in lines[start - 1:end]:
            pool.add(_normalize(l))
    return [n for n in norms if n in pool]
'''

_helper_env: dict = {}
exec("import os, re\n" + PREDICATE_HELPERS, _helper_env)  # noqa: S102
norms_present = _helper_env["_norms_present"]
scope_ranges = _helper_env["_scope_ranges"]

# ---------------------------------------------------------------------------
# Test file templates
# ---------------------------------------------------------------------------

_DOCSTRING = '''"""Deletion-oracle F2P test for {instance_id}.

The official fix for this task deletes the following line(s) from
{unit_file}:

{quoted_norms}

This test opens that source file in the current checkout and asserts the
deleted line(s) are gone{scope_note}. It fails on the pre-fix code and passes
once the deletion has been made. It reads the file as text and never imports
the project's own code, so it needs no settings, database, or fixtures.

Limitation (by design): it checks what the code says, not what the program
does when run.
"""
'''

PYTEST_TEMPLATE = _DOCSTRING + '''import os
import re

TARGET_FILE = {target!r}
NORMS = {norms!r}
SCOPE_QUALNAME = {scope!r}


{helpers}

def {func_name}():
    text = _read_target(os.path.dirname(os.path.abspath(__file__)), TARGET_FILE)
    if text is None:
        return  # the whole file was deleted, so the artifact is gone
    present = _norms_present(text, NORMS, SCOPE_QUALNAME)
    assert not present, (
        "gold-deleted line(s) still present in %s%s: %r"
        % (TARGET_FILE, {scope_suffix!r}, present)
    )
'''

DJANGO_TEMPLATE = _DOCSTRING + '''import os
import re
import unittest

TARGET_FILE = {target!r}
NORMS = {norms!r}
SCOPE_QUALNAME = {scope!r}


{helpers}

class DeletionOracleTests(unittest.TestCase):
    def {func_name}(self):
        text = _read_target(os.path.dirname(os.path.abspath(__file__)), TARGET_FILE)
        if text is None:
            return  # the whole file was deleted, so the artifact is gone
        present = _norms_present(text, NORMS, SCOPE_QUALNAME)
        self.assertEqual(
            present,
            [],
            "gold-deleted line(s) still present in %s%s: %r"
            % (TARGET_FILE, {scope_suffix!r}, present),
        )
'''


# ---------------------------------------------------------------------------
# Per-task derivation
# ---------------------------------------------------------------------------


def load_dataset_records(dataset_path: Path, wanted: set[str]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with open(dataset_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record["instance_id"] in wanted:
                    records[record["instance_id"]] = record
    return records


def original_test_files(record: dict) -> list[str]:
    import re as _re

    return _re.findall(r"diff --git a/(\S+)", record["test_patch"])


def plan_placement(record: dict) -> tuple[str, str, str, str]:
    """Return (runner, test_file_repo_path, func_name, selector)."""
    instance_id = record["instance_id"]
    num = instance_id.rsplit("-", 1)[-1]
    func_name = f"test_deletion_oracle_{num}"
    module_stem = f"test_deletion_oracle_{num}"
    files = original_test_files(record)
    test_files = [f for f in files if Path(f).name.startswith("test") or f.endswith("tests.py")]
    if not test_files:
        raise ValueError(f"{instance_id}: no test file in original test_patch")
    if record["repo"] == "django/django":
        app = None
        for f in test_files:
            parts = Path(f).parts
            if parts[0] == "tests" and len(parts) >= 2:
                app = parts[1]
                break
        if app is None:
            raise ValueError(f"{instance_id}: could not derive django test app")
        path = f"tests/{app}/{module_stem}.py"
        selector = f"{func_name} ({app}.{module_stem}.DeletionOracleTests)"
        return "django", path, func_name, selector
    test_dir = str(Path(test_files[0]).parent).replace("\\", "/")
    path = f"{test_dir}/{module_stem}.py"
    if record["repo"] == "sympy/sympy":
        # sympy's bin/test log parser reports bare test function names
        return "sympy", path, func_name, func_name
    return "pytest", path, func_name, f"{path}::{func_name}"


def enclosing_scopes(source: str, linenos: list[int]) -> list[tuple[int, str, str, int, int]]:
    """(depth, qualname, kind, lineno, end_lineno) for every def/class fully
    enclosing all unit linenos, deepest first."""
    tree = ast.parse(source)
    found: list[tuple[int, str, str, int, int]] = []
    scope_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def walk(node, prefix, depth):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, scope_types):
                q = child.name if not prefix else prefix + "." + child.name
                end = getattr(child, "end_lineno", child.lineno)
                if all(child.lineno <= ln <= end for ln in linenos):
                    found.append((depth, q, type(child).__name__, child.lineno, end))
                walk(child, q, depth + 1)
            else:
                walk(child, prefix, depth)

    walk(tree, "", 0)
    found.sort(key=lambda item: -item[0])
    return found


def choose_scope(
    base_source: str, gold_post: str, unit_linenos: list[int], norms: list[str]
) -> tuple[str | None, str, str, dict]:
    """Pick the deepest enclosing scope that exists in both versions and for
    which 'all norms in scope at base, none at gold' holds. Returns
    (qualname or None, kind, skip_reason, diagnostics)."""
    diagnostics: dict = {}
    candidates = enclosing_scopes(base_source, unit_linenos)
    unit_lineno_set = set(unit_linenos)
    for _depth, qualname, kind, def_lineno, _end in candidates:
        if def_lineno in unit_lineno_set:
            continue  # this scope IS the deleted unit (e.g. a deleted nested def)
        base_matches = scope_ranges(base_source, qualname) or []
        gold_matches = scope_ranges(gold_post, qualname) or []
        base_in = norms_present(base_source, norms, qualname)
        gold_in = norms_present(gold_post, norms, qualname)
        diagnostics[qualname] = {
            "base_scope_matches": len(base_matches),
            "gold_scope_matches": len(gold_matches),
            "base_norms_in_scope": len(base_in),
            "gold_norms_in_scope": len(gold_in),
        }
        if (
            len(base_matches) == 1
            and len(gold_matches) >= 1
            and len(base_in) == len(norms)
            and not gold_in
        ):
            return qualname, kind, "", diagnostics
    return None, "", "no_stable_scope_separates_base_from_gold", diagnostics


def reconstruct_post(pre_source: str, patch_text: str, unit_file: str) -> str | None:
    """Apply a (parseable) patch to the pre source of unit_file. Returns the
    post text, "" when the file was deleted, or None when it does not apply."""
    patch, status = parse_patch(patch_text)
    if patch is None:
        return None
    patched_file = find_patched_file(patch, unit_file)
    if patched_file is None:
        return pre_source
    if (patched_file.target_file or "").rstrip("\r") == "/dev/null":
        applied = apply_patch_tracked(pre_source.splitlines(), patched_file)
        return "" if applied.post_lines is not None else None
    applied = apply_patch_tracked(pre_source.splitlines(), patched_file)
    if applied.post_lines is None:
        return None
    return "\n".join(applied.post_lines) + "\n"


def raw_post(pre_source: str, patch_text, unit_file: str) -> tuple[str | None, str]:
    """Like reconstruct_post but strictly the raw submission — no header
    repair. Returns (post_text | None, status)."""
    import math

    if patch_text is None or (isinstance(patch_text, float) and math.isnan(patch_text)):
        return None, "NO_PREDICTION"
    raw = str(patch_text)
    if not raw.strip():
        return None, "NO_PREDICTION"
    try:
        patch = PatchSet(raw.splitlines(keepends=True))
    except Exception:
        return None, "APPLY_FAILED"
    patched_file = find_patched_file(patch, unit_file)
    if patched_file is None:
        return pre_source, "ok"
    if (patched_file.target_file or "").rstrip("\r") == "/dev/null":
        applied = apply_patch_tracked(pre_source.splitlines(), patched_file)
        return ("", "ok") if applied.post_lines is not None else (None, "APPLY_FAILED")
    applied = apply_patch_tracked(pre_source.splitlines(), patched_file)
    if applied.post_lines is None:
        return None, "APPLY_FAILED"
    return "\n".join(applied.post_lines) + "\n", "ok"


def expected_outcome(post_text: str | None, status: str, norms: list[str], scope) -> str:
    if status != "ok":
        return status
    present = norms_present(post_text, norms, scope)
    return "FAIL" if present else "PASS"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_test_file(
    runner: str,
    instance_id: str,
    unit_file: str,
    norms: list[str],
    scope_qualname: str | None,
    func_name: str,
) -> str:
    quoted = "\n".join(f"    {n}" for n in norms)
    scope_note = (
        f" from inside `{scope_qualname}`" if scope_qualname else ""
    )
    scope_suffix = f" (within {scope_qualname})" if scope_qualname else ""
    template = DJANGO_TEMPLATE if runner == "django" else PYTEST_TEMPLATE
    body_helpers = PREDICATE_HELPERS.replace("\n", "\n")
    return template.format(
        instance_id=instance_id,
        unit_file=unit_file,
        quoted_norms=quoted,
        scope_note=scope_note,
        target=unit_file,
        norms=norms,
        scope=scope_qualname,
        helpers=body_helpers,
        func_name=func_name,
        scope_suffix=scope_suffix,
    )


def make_new_file_diff(repo_path: str, content: str) -> str:
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    body = "\n".join("+" + line for line in lines)
    return (
        f"diff --git a/{repo_path} b/{repo_path}\n"
        f"new file mode 100644\n"
        f"--- /dev/null\n"
        f"+++ b/{repo_path}\n"
        f"@@ -0,0 +1,{len(lines)} @@\n" + body + "\n"
    )


BASE_MARKER_PATCH = (
    "diff --git a/DELETION_ORACLE_BASE_RUN.txt b/DELETION_ORACLE_BASE_RUN.txt\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/DELETION_ORACLE_BASE_RUN.txt\n"
    "@@ -0,0 +1 @@\n"
    "+deletion-oracle base run: no source change; the F2P test must FAIL here\n"
)


# ---------------------------------------------------------------------------
# Host validation: really execute the generated test against base/gold trees
# ---------------------------------------------------------------------------


def host_validate(
    tmp_root: Path,
    test_repo_path: str,
    test_code: str,
    unit_file: str,
    base_source: str,
    gold_post: str,
    func_name: str,
) -> tuple[bool, str]:
    """Run the actual generated test file (pytest collects both plain
    functions and unittest.TestCase) against a materialized base tree (must
    fail with an assertion) and gold tree (must pass). The verdict is read
    from JUnit XML for the exact test node — a nonzero exit alone (e.g. a
    collection or import error) does NOT count as the desired base failure."""
    import shutil
    import xml.etree.ElementTree as ET

    for label, source, want_pass in (("base", base_source, False), ("gold", gold_post, True)):
        tree = tmp_root / label
        if tree.exists():
            shutil.rmtree(tree)
        target = tree / unit_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8", newline="\n")
        test_path = tree / test_repo_path
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(test_code, encoding="utf-8", newline="\n")
        junit_path = tree / "host_validation_junit.xml"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(test_path),
                "-q",
                "--no-header",
                "-p",
                "no:cacheprovider",
                f"--junit-xml={junit_path}",
            ],
            cwd=str(tree),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if not junit_path.exists():
            return False, f"{label}: pytest produced no JUnit XML (rc={proc.returncode})"
        cases = [
            case
            for case in ET.parse(junit_path).getroot().iter("testcase")
            if case.get("name") == func_name
        ]
        if len(cases) != 1:
            return False, f"{label}: test node {func_name!r} collected {len(cases)} times, want 1"
        case = cases[0]
        failed = case.find("failure") is not None
        errored = case.find("error") is not None
        skipped = case.find("skipped") is not None
        if errored or skipped:
            return False, f"{label}: node {'errored' if errored else 'skipped'}, not a clean verdict"
        if failed == want_pass:
            return False, (
                f"{label}_run_{'passed' if not failed else 'failed'}_unexpectedly "
                f"(want {'pass' if want_pass else 'assertion failure'})"
            )
    return True, ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_JSONL)
    parser.add_argument("--only", help="regenerate a single instance_id")
    parser.add_argument(
        "--skip-host-validation",
        action="store_true",
        help="emit without executing the tests against base/gold trees",
    )
    args = parser.parse_args()

    manifest_in = json.loads(DELETION_TESTS_MANIFEST.read_text(encoding="utf-8"))
    verdict_rows = {
        row["instance_id"]: row
        for row in csv.DictReader(open(VERDICTS_CSV, encoding="utf-8"))
    }
    instance_ids = sorted(manifest_in)
    if args.only:
        if args.only not in manifest_in:
            raise SystemExit(f"{args.only} not in {DELETION_TESTS_MANIFEST}")
        instance_ids = [args.only]
    records = load_dataset_records(args.dataset, set(instance_ids))

    out_dir = args.out_dir
    patches_dir = out_dir / "test_patches"
    predictions_dir = out_dir / "predictions"
    patches_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = out_dir / ".host_validation_tmp"

    # --only upserts into existing aggregates
    manifest_path = out_dir / "manifest.json"
    dataset_path = out_dir / "dataset.json"
    manifest_out: dict[str, dict] = {}
    derived_records: dict[str, dict] = {}
    if args.only and manifest_path.exists():
        manifest_out = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.only and dataset_path.exists():
        derived_records = {
            r["instance_id"]: r
            for r in json.loads(dataset_path.read_text(encoding="utf-8"))
        }

    for instance_id in instance_ids:
        entry = manifest_in[instance_id]
        unit = entry["unit"]
        record = records[instance_id]
        gold_fate = entry["gold_fate"]
        unit_file = unit["file"]
        norms = [n for n in unit["norms"] if n]
        unit_linenos = parse_spans(unit["spans"])
        runner, test_repo_path, func_name, selector = plan_placement(record)

        base_source = load_pre_source(instance_id, unit_file)
        candidates = load_candidates(instance_id)
        gold_post = reconstruct_post(base_source, str(candidates["gold"]), unit_file)
        if gold_post is None:
            raise RuntimeError(f"{instance_id}: gold patch failed to apply")

        result: dict = {
            "instance_id": instance_id,
            "repo": record["repo"],
            "version": record.get("version", ""),
            "gold_fate": gold_fate,
            "runner": runner,
            "test_file": test_repo_path,
            "selector": selector,
            "unit_file": unit_file,
            "unit_spans": unit["spans"],
            "n_norms": len(norms),
            "lifecycle": "skipped",
            "skip_reason": "",
        }

        # predicate choice
        if gold_fate == "artifact_absent":
            scope_qualname = None
            result["predicate_kind"] = "whole_file"
            base_in = norms_present(base_source, norms, None)
            gold_in = norms_present(gold_post, norms, None)
            if len(base_in) != len(norms) or gold_in:
                result["skip_reason"] = (
                    f"whole_file_predicate_does_not_separate "
                    f"(base {len(base_in)}/{len(norms)}, gold {len(gold_in)})"
                )
        else:
            scope_qualname, scope_kind, skip_reason, diagnostics = choose_scope(
                base_source, gold_post, unit_linenos, norms
            )
            result["predicate_kind"] = "scoped"
            result["scope_qualname"] = scope_qualname or ""
            result["scope_kind"] = scope_kind
            result["scope_diagnostics"] = diagnostics
            if scope_qualname is None:
                result["skip_reason"] = skip_reason

        if result["skip_reason"]:
            manifest_out[instance_id] = result
            derived_records.pop(instance_id, None)
            print(f"SKIP {instance_id}: {result['skip_reason']}")
            continue

        test_code = render_test_file(
            runner, instance_id, unit_file, norms, scope_qualname, func_name
        )
        result["lifecycle"] = "generated"

        if not args.skip_host_validation:
            ok, why = host_validate(
                tmp_root, test_repo_path, test_code, unit_file, base_source, gold_post, func_name
            )
            if not ok:
                result["lifecycle"] = "skipped"
                result["skip_reason"] = f"host_validation_failed: {why}"
                manifest_out[instance_id] = result
                derived_records.pop(instance_id, None)
                print(f"SKIP {instance_id}: {result['skip_reason']}")
                continue
            result["lifecycle"] = "host_validated"

        # expected model outcomes: raw submission first, lenient second
        expected: dict[str, dict] = {}
        for model in MODEL_PREFIXES:
            patch_text = candidates[model]
            post, status = raw_post(base_source, patch_text, unit_file)
            raw_expected = expected_outcome(post, status, norms, scope_qualname)
            lenient_expected = raw_expected
            if status == "APPLY_FAILED":
                lenient_post = reconstruct_post(base_source, str(patch_text), unit_file)
                if lenient_post is not None:
                    lenient_expected = expected_outcome(lenient_post, "ok", norms, scope_qualname)
            expected[model] = {"raw": raw_expected, "lenient": lenient_expected}
        result["target_expected_if_applied"] = expected

        # agreement with the earlier static artifact_absent metric (29 tasks)
        if gold_fate == "artifact_absent":
            agreement = {}
            row = verdict_rows[instance_id]
            for model in MODEL_PREFIXES:
                earlier = row.get(f"{model}_artifact_absent", "")
                if earlier in ("0", "1"):
                    ours = expected[model]["lenient"]
                    if ours in ("PASS", "FAIL"):
                        agreement[model] = int((ours == "PASS") == (earlier == "1"))
            result["agreement_with_static"] = agreement

        # emit test patch + derived dataset record
        patch_text_out = make_new_file_diff(test_repo_path, test_code)
        (patches_dir / f"{instance_id}.patch").write_text(
            patch_text_out, encoding="utf-8", newline="\n"
        )
        derived = dict(record)
        derived["test_patch"] = patch_text_out
        derived["FAIL_TO_PASS"] = json.dumps([selector])
        derived["PASS_TO_PASS"] = json.dumps([])
        derived_records[instance_id] = derived
        manifest_out[instance_id] = result
        print(f"OK   {instance_id}: {result['predicate_kind']} -> {result['lifecycle']}")

    # aggregates (deterministic ordering)
    manifest_out = dict(sorted(manifest_out.items()))
    manifest_path.write_text(
        json.dumps(manifest_out, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    dataset_list = [derived_records[i] for i in sorted(derived_records)]
    dataset_path.write_text(
        json.dumps(dataset_list, indent=1) + "\n", encoding="utf-8", newline="\n"
    )

    # prediction files for harness runs
    emitted = [i for i in sorted(manifest_out) if manifest_out[i]["lifecycle"] != "skipped"]
    all_records = load_dataset_records(args.dataset, set(emitted))

    def write_predictions(name: str, patch_for) -> None:
        path = predictions_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for instance_id in emitted:
                patch = patch_for(instance_id)
                if patch is None:
                    continue
                handle.write(
                    json.dumps(
                        {
                            "instance_id": instance_id,
                            "model_name_or_path": name,
                            "model_patch": patch,
                        }
                    )
                    + "\n"
                )

    write_predictions("base_noop", lambda i: BASE_MARKER_PATCH)
    write_predictions("gold", lambda i: all_records[i]["patch"])
    for model in MODEL_PREFIXES:

        def model_patch(instance_id, model=model):
            import math

            text = load_candidates(instance_id)[model]
            if text is None or (isinstance(text, float) and math.isnan(text)):
                return None
            return str(text) if str(text).strip() else None

        write_predictions(model, model_patch)

    # flat report CSV
    fieldnames = [
        "task_group",
        "instance_id",
        "repo",
        "version",
        "gold_fate",
        "predicate_kind",
        "scope_qualname",
        "runner",
        "test_file",
        "selector",
        "lifecycle",
        "skip_reason",
    ]
    for model in MODEL_PREFIXES:
        fieldnames += [
            f"{model}_target_expected_if_applied",
            f"{model}_target_expected_if_applied_lenient",
            f"{model}_agrees_static",
        ]
    with open(args.report, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for instance_id in sorted(manifest_out):
            result = manifest_out[instance_id]
            row = {
                "task_group": verdict_rows[instance_id]["task_group"],
                "instance_id": instance_id,
                "repo": result["repo"],
                "version": result["version"],
                "gold_fate": result["gold_fate"],
                "predicate_kind": result.get("predicate_kind", ""),
                "scope_qualname": result.get("scope_qualname", ""),
                "runner": result["runner"],
                "test_file": result["test_file"],
                "selector": result["selector"],
                "lifecycle": result["lifecycle"],
                "skip_reason": result["skip_reason"],
            }
            for model in MODEL_PREFIXES:
                expected = result.get("target_expected_if_applied", {}).get(model, {})
                row[f"{model}_target_expected_if_applied"] = expected.get("raw", "")
                row[f"{model}_target_expected_if_applied_lenient"] = expected.get("lenient", "")
                agreement = result.get("agreement_with_static", {})
                row[f"{model}_agrees_static"] = agreement.get(model, "")
            writer.writerow(row)

    # summary
    import shutil

    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    lifecycles: dict[str, int] = {}
    for result in manifest_out.values():
        lifecycles[result["lifecycle"]] = lifecycles.get(result["lifecycle"], 0) + 1
    print(f"\ntasks: {len(manifest_out)}  lifecycle: {lifecycles}")
    for model in MODEL_PREFIXES:
        outcomes: dict[str, int] = {}
        for result in manifest_out.values():
            outcome = result.get("target_expected_if_applied", {}).get(model, {}).get("raw")
            if outcome:
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
        print(f"  expected {model}: {outcomes}")
    disagreements = [
        (instance_id, model)
        for instance_id, result in manifest_out.items()
        for model, ok in result.get("agreement_with_static", {}).items()
        if not ok
    ]
    print(f"  static-agreement mismatches: {disagreements or 'none'}")


if __name__ == "__main__":
    main()
