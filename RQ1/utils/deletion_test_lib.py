"""Shared static deletion-oracle library.

Single source of truth for the deletion-oracle semantics used by both
`utils/generate_deletion_assertion_tests.py` (which writes the verdict CSV)
and the generated pytest modules under `data/deletion_tests/` — so the CSV
and the pytest results agree by construction.

The primary predicate is `original_occurrence_removed`: every original
source line number of a gold deletion unit is a removed line of the applied
candidate patch. This is deliberately narrower than "the artifact is gone
from the file" — gold itself relocates or rewrites the deleted code on some
tasks, so artifact absence is only reported as a diagnostic / gold_fate
classification, never as the pass/fail predicate.
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from unidiff import PatchSet

UTILS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = UTILS_DIR.parent
sys.path.insert(0, str(UTILS_DIR))

from filter_by_deleted_lines import SourceFetcher  # noqa: E402
from identify_important_deletions import MODEL_PREFIXES, normalize_line  # noqa: E402

DEFAULT_DATASET_JSONL = PROJECT_ROOT / "data" / "SWE-bench_Verified.jsonl"
DEFAULT_COMPARISON_CSV = PROJECT_ROOT / "data" / "hard_failure_patch_comparison.csv"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / ".source_cache"

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def _norm_ws(line: str) -> str:
    """Strip line endings only (CRLF tolerance); content is compared verbatim."""
    return line.rstrip("\r\n")


# ---------------------------------------------------------------------------
# Patch parsing (with hunk-header repair for malformed model patches)
# ---------------------------------------------------------------------------


def repair_hunk_headers(text: str) -> str:
    """Recount `@@ -a,b +c,d @@` line counts from the actual hunk bodies.

    Some model patches carry hunk headers whose source/target line counts do
    not match the body ("Hunk is shorter than expected" in unidiff). The body
    itself is intact, so recomputing the counts makes the patch parseable.
    Blank lines inside a hunk body (context lines whose single leading space
    was stripped by the emitting tool) are restored to " ". Idempotent.
    """
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        match = HUNK_HEADER_RE.match(line)
        if not match:
            out.append(line)
            i += 1
            continue
        body: list[str] = []
        j = i + 1
        while j < n:
            candidate = lines[j]
            if HUNK_HEADER_RE.match(candidate) or candidate.startswith(("diff --git", "index ")):
                break
            if candidate.startswith("--- ") and j + 1 < n and lines[j + 1].startswith("+++ "):
                break
            if candidate == "":
                body.append(" ")
                j += 1
                continue
            if candidate[0] in " +-\\":
                body.append(candidate)
                j += 1
                continue
            break
        source_count = sum(1 for b in body if b[0] in " -")
        target_count = sum(1 for b in body if b[0] in " +")
        out.append(
            f"@@ -{match.group(1)},{source_count} +{match.group(3)},{target_count} @@{match.group(5)}"
        )
        out.extend(body)
        i = j
    return "\n".join(out) + "\n"


def parse_patch(text: object) -> tuple[PatchSet | None, str]:
    """Parse a patch, retrying with header repair. Returns (patch, parse_status).

    parse_status is one of: "direct", "header_repaired", "failed".
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return None, "failed"
    raw = str(text)
    if not raw.strip():
        return None, "failed"
    try:
        return PatchSet(raw.splitlines(keepends=True)), "direct"
    except Exception:
        pass
    try:
        repaired = repair_hunk_headers(raw)
        return PatchSet(repaired.splitlines(keepends=True)), "header_repaired"
    except Exception:
        return None, "failed"


def find_patched_file(patch: PatchSet, path: str):
    """Locate the PatchedFile touching `path`, matching target OR source paths.

    Matching the source side (`a/<path>`) catches renames and removals of the
    unit's file, whose target path differs from `path`. Paths are compared
    with trailing carriage returns stripped (CRLF patches). Among multiple
    matches, one that actually carries hunks (or deletes the file) wins over
    a spurious empty entry.
    """
    best = None
    for patched_file in patch:
        matched = (patched_file.path or "").rstrip("\r") == path
        source = (patched_file.source_file or "").rstrip("\r")
        matched = matched or source in (f"a/{path}", path)
        if not matched:
            continue
        if len(patched_file) > 0 or patched_file.is_removed_file:
            return patched_file
        if best is None:
            best = patched_file
    return best


# ---------------------------------------------------------------------------
# Tracked patch application
# ---------------------------------------------------------------------------


@dataclass
class AppliedResult:
    post_lines: list[str] | None
    removed_linenos: set[int] = field(default_factory=set)
    apply_status: str = "failed"  # exact | relocated | ambiguous | failed


def _match_at(pre_lines: list[str], pos: int, seq: list[str]) -> bool:
    if pos < 0 or pos + len(seq) > len(pre_lines):
        return False
    return all(_norm_ws(pre_lines[pos + k]) == seq[k] for k in range(len(seq)))


def apply_patch_tracked(pre_lines: list[str], patched_file) -> AppliedResult:
    """Apply hunks positionally with full context verification.

    Unlike `filter_by_deleted_lines.apply_patched_file` (which trusts hunk
    offsets blindly), every context and removed line is verified against the
    source. On mismatch, the complete context-plus-removed sequence is
    searched after the previous hunk; a relocation is accepted only when it
    matches at exactly one position — multiple matches are "ambiguous", zero
    are "failed". Returns the post-patch lines and the 1-based source line
    numbers removed by the patch.
    """
    placements: list[tuple[int, object]] = []
    min_pos = 0
    any_relocated = False
    for hunk in patched_file:
        seq = [_norm_ws(line.value) for line in hunk if line.is_context or line.is_removed]
        expected = max(hunk.source_start - 1, 0)
        if not seq:
            pos = max(expected, min_pos)
        elif expected >= min_pos and _match_at(pre_lines, expected, seq):
            pos = expected
        else:
            matches = [
                p
                for p in range(min_pos, len(pre_lines) - len(seq) + 1)
                if _match_at(pre_lines, p, seq)
            ]
            if len(matches) == 1:
                pos = matches[0]
                any_relocated = True
            elif not matches:
                return AppliedResult(None, set(), "failed")
            else:
                return AppliedResult(None, set(), "ambiguous")
        placements.append((pos, hunk))
        min_pos = pos + len(seq)

    post_lines: list[str] = []
    removed: set[int] = set()
    cursor = 0
    for pos, hunk in placements:
        post_lines.extend(pre_lines[cursor:pos])
        cursor = pos
        for line in hunk:
            if line.is_context:
                post_lines.append(pre_lines[cursor])
                cursor += 1
            elif line.is_removed:
                removed.add(cursor + 1)
                cursor += 1
            elif line.is_added:
                post_lines.append(_norm_ws(line.value))
    post_lines.extend(pre_lines[cursor:])
    return AppliedResult(post_lines, removed, "relocated" if any_relocated else "exact")


# ---------------------------------------------------------------------------
# Oracle evaluation
# ---------------------------------------------------------------------------


@dataclass
class Verdict:
    verdict: str  # PASS | FAIL | UNRESOLVED
    reason: str = ""
    deleted_fraction: float = 0.0
    parse_status: str = "n/a"  # direct | header_repaired | failed | n/a
    apply_status: str = "n/a"  # exact | relocated | ambiguous | failed | n/a
    file_status: str = "n/a"  # touched | not_touched | deleted | renamed | n/a
    reinserted: bool = False  # unit norms re-added within the unit's file
    reinserted_count: int = 0
    reinserted_elsewhere_count: int = 0  # re-added in OTHER files (diagnostic only)
    norms_still_present: int = 0  # unit norms present in the unit file's post-source
    artifact_absent: bool | None = None  # None when the post-source is unknowable
    ast_note: str = ""


DEF_NAME_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)")
DECORATOR_NAME_RE = re.compile(r"^\s*@\s*([\w.]+)")


def _ast_note(post_lines: list[str], unit_norms: list[str]) -> str:
    """AST-level diagnostic for def/class/decorator units on the post source."""
    first = next((n for n in unit_norms if n), "")
    note_target: tuple[str, str] | None = None
    def_match = DEF_NAME_RE.match(first)
    dec_match = DECORATOR_NAME_RE.match(first)
    if def_match:
        note_target = ("def", def_match.group(1))
    elif dec_match:
        note_target = ("decorator", dec_match.group(1).split(".")[-1])
    if note_target is None:
        return ""
    try:
        tree = ast.parse("\n".join(post_lines))
    except (SyntaxError, ValueError):
        return "post_source_unparseable"
    kind, name = note_target
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if kind == "def" and node.name == name:
                return f"same_name_def_still_present:{name}"
            if kind == "decorator":
                for decorator in node.decorator_list:
                    dec_src = ast.unparse(decorator) if hasattr(ast, "unparse") else ""
                    if re.search(r"\b" + re.escape(name) + r"\b", dec_src):
                        return f"same_decorator_still_present:{name}"
    return ""


def evaluate_unit(
    pre_source: str,
    patch_text: object,
    unit_file: str,
    unit_linenos: list[int],
    unit_norms: list[str],
) -> Verdict:
    """Evaluate the primary predicate `original_occurrence_removed`.

    PASS: every unit source lineno is a removed line of the applied patch,
    or the patch deletes the unit's file outright. Renames are followed —
    the tracked lines are evaluated in the renamed target, never auto-passed.
    """
    verdict = Verdict(verdict="FAIL")
    n_norms = len([n for n in unit_norms if n])
    if (
        patch_text is None
        or (isinstance(patch_text, float) and math.isnan(patch_text))
        or not str(patch_text).strip()
    ):
        verdict.reason = "empty_patch"
        verdict.file_status = "not_touched"
        # The post-source IS the base source: the artifact is still there.
        verdict.artifact_absent = False
        verdict.norms_still_present = n_norms
        return verdict

    patch, parse_status = parse_patch(patch_text)
    verdict.parse_status = parse_status
    if patch is None:
        verdict.verdict = "UNRESOLVED"
        verdict.reason = "unparseable_patch"
        return verdict

    patched_file = find_patched_file(patch, unit_file)
    if patched_file is None:
        verdict.reason = "file_not_touched"
        verdict.file_status = "not_touched"
        # The unit's file is unchanged, so the artifact is still there.
        verdict.artifact_absent = False
        verdict.norms_still_present = n_norms
        return verdict

    source_path = re.sub(r"^a/", "", (patched_file.source_file or "").rstrip("\r"))
    target_path = (patched_file.target_file or "").rstrip("\r")
    is_file_deletion = target_path == "/dev/null"
    is_rename = bool(
        source_path
        and target_path
        and not is_file_deletion
        and re.sub(r"^b/", "", target_path) != source_path
    )
    # A file deletion is only trusted after its hunks verify against the
    # actual source below — a /dev/null patch whose removed lines don't
    # match the base must not blindly PASS.
    verdict.file_status = (
        "deleted" if is_file_deletion else "renamed" if is_rename else "touched"
    )
    pre_lines = pre_source.splitlines()
    applied = apply_patch_tracked(pre_lines, patched_file)
    verdict.apply_status = applied.apply_status
    if applied.post_lines is None:
        verdict.verdict = "UNRESOLVED"
        verdict.reason = (
            "apply_ambiguous" if applied.apply_status == "ambiguous" else "apply_failed"
        )
        return verdict

    missing = [lineno for lineno in unit_linenos if lineno not in applied.removed_linenos]
    verdict.deleted_fraction = (
        round(1 - len(missing) / len(unit_linenos), 3) if unit_linenos else 0.0
    )

    # Reinsertion diagnostics are scoped to the unit's file: text re-added in
    # unrelated files (tests, summaries) does not mean the artifact survived.
    norms = [n for n in unit_norms if n]
    unit_file_added: set[str] = set()
    other_files_added: set[str] = set()
    for file_entry in patch:
        in_unit_file = (file_entry.path or "").rstrip("\r") == unit_file or (
            file_entry.source_file or ""
        ).rstrip("\r") in (f"a/{unit_file}", unit_file)
        bucket = unit_file_added if in_unit_file else other_files_added
        for hunk in file_entry:
            for line in hunk:
                if line.is_added:
                    norm = normalize_line(line.value)
                    if norm:
                        bucket.add(norm)
    verdict.reinserted_count = sum(1 for n in norms if n in unit_file_added)
    verdict.reinserted = verdict.reinserted_count > 0
    verdict.reinserted_elsewhere_count = sum(1 for n in norms if n in other_files_added)
    post_norms = [normalize_line(l) for l in applied.post_lines]
    verdict.norms_still_present = sum(1 for n in norms if n in post_norms)
    verdict.artifact_absent = verdict.norms_still_present == 0
    verdict.ast_note = _ast_note(applied.post_lines, unit_norms)

    if missing:
        shown = ",".join(map(str, missing[:10]))
        verdict.reason = f"lines_survive:{shown}"
    else:
        verdict.verdict = "PASS"
        verdict.reason = "file_deleted" if is_file_deletion else ""
    return verdict


def classify_gold_fate(gold_verdict: Verdict, n_norms: int) -> str:
    """Classify what gold does with the unit's code beyond removing it in place.

    Relocation counts re-additions anywhere in the gold patch (same file or
    another file) — moving a function to a sibling module is still relocation.
    """
    if gold_verdict.verdict != "PASS":
        return "inconsistent"
    readded = gold_verdict.reinserted_count + gold_verdict.reinserted_elsewhere_count
    if n_norms > 0 and readded >= n_norms:
        return "relocated"
    if readded > 0:
        return "rewritten"
    if gold_verdict.norms_still_present > 0:
        return "duplicate_or_ambiguous"
    return "artifact_absent"


# ---------------------------------------------------------------------------
# Unit / span helpers
# ---------------------------------------------------------------------------


def parse_spans(spans: str) -> list[int]:
    """Inverse of DeletionUnit.spans: "100-120,130" -> [100..120, 130]."""
    linenos: list[int] = []
    for part in spans.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            linenos.extend(range(int(start), int(end) + 1))
        else:
            linenos.append(int(part))
    return linenos


def unit_present_at_base(pre_source: str, unit_linenos: list[int], unit_norms: list[str]) -> bool:
    """The F2P precondition: each unit line sits at its recorded position.

    Positional check: the i-th normalized norm must match the source line at
    the i-th recorded lineno (noise lines inside the span carry no norm and
    are skipped). An unordered membership check would accept swapped or
    duplicated norms.
    """
    pre_lines = pre_source.splitlines()
    if any(lineno < 1 or lineno > len(pre_lines) for lineno in unit_linenos):
        return False
    norms = [n for n in unit_norms if n]
    at_linenos = [
        normalize_line(pre_lines[lineno - 1])
        for lineno in unit_linenos
        if normalize_line(pre_lines[lineno - 1])
    ]
    return at_linenos == norms


# ---------------------------------------------------------------------------
# Data loading for generated tests (cached, offline)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _dataset_lookup(dataset_path: str) -> dict[str, tuple[str, str]]:
    lookup: dict[str, tuple[str, str]] = {}
    with open(dataset_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                lookup[record["instance_id"]] = (record.get("repo"), record.get("base_commit"))
    return lookup


@lru_cache(maxsize=1)
def _comparison_lookup(csv_path: str):
    import pandas as pd

    return pd.read_csv(csv_path).set_index("instance_id")


def load_pre_source(
    instance_id: str,
    path: str,
    dataset_path: Path | str = DEFAULT_DATASET_JSONL,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> str:
    """Fetch the pre-patch source for a unit's file from the offline cache."""
    lookup = _dataset_lookup(str(dataset_path))
    if instance_id not in lookup:
        raise KeyError(f"{instance_id} not found in {dataset_path}")
    repo, base_commit = lookup[instance_id]
    fetcher = SourceFetcher(Path(cache_dir), offline=True)
    source = fetcher.fetch(repo, base_commit, path)
    if source is None:
        raise FileNotFoundError(
            f"pre-patch source not in cache: {repo}@{base_commit}:{path} (cache: {cache_dir})"
        )
    return source


def load_candidates(
    instance_id: str, comparison_csv: Path | str = DEFAULT_COMPARISON_CSV
) -> dict[str, object]:
    """Return {'gold': patch_text, '<model>': patch_text, ...} for a task."""
    df = _comparison_lookup(str(comparison_csv))
    row = df.loc[instance_id]
    candidates: dict[str, object] = {"gold": row["gold_patch"]}
    for model in MODEL_PREFIXES:
        candidates[model] = row.get(f"{model}_patch", "")
    return candidates
