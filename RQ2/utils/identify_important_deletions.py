"""Identify the most important deletion UNITS in gold patches and model adoption of them.

Stage-1 (static) implementation of AST-unit-based deletion analysis:

Instead of scoring raw diff lines, gold-deleted lines are grouped into AST
statement/block units resolved against the pre-patch source (fetched at
base_commit and cached by utils/filter_by_deleted_lines.SourceFetcher):

- Each deleted line maps to its smallest enclosing `ast` statement.
- Lines inside a function/class signature map to the signature span, not the
  whole function (a deleted `verbose=0):` fragment becomes the full signature).
- If a compound statement's header (if/for/while/with/try/def/class) is
  deleted, nested deleted units inside its range are absorbed into one unit.
- Deleted decorator lines merge with their function when the function is also
  deleted; otherwise they form a standalone decorator unit.
- Deleted import lines merge with deleted units that use the imported names;
  standalone import units are rank-penalized.
- Non-Python files, unfetchable or unparseable sources fall back to
  contiguous-run block units.

Units are scored for behavioral importance, the top-K per task are selected,
and each model's patch is checked for adoption (share of the unit's lines the
model also deleted). Output: one CSV row per task with per-model adoption and
pass/fail columns plus a reasoning string, and a machine-readable
`important_deletion_targets` JSON column consumed by the HTML visualizer.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from unidiff import PatchSet

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filter_by_deleted_lines import SourceFetcher  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PREFIXES = [
    "glm-4_6",
    "gpt5",
    "kimi_k2",
    "opus-4_5",
    "SalesForce_Sage",
]

TOP_K = 3
ADOPTION_THRESHOLD = 0.5

CONTROL_KEYWORDS = re.compile(
    r"^\s*(if|elif|else|for|while|try|except|finally|with|return|raise|continue|break|yield|assert)\b"
)
DEF_KEYWORDS = re.compile(r"^\s*(def|class|async\s+def)\b")
COMPARISON_OPS = re.compile(r"(==|!=|<=|>=|<|>|\bis\s+not\b|\bis\b|\bnot\s+in\b|\bin\b|\band\b|\bor\b|\bnot\b)")
ASSIGNMENT = re.compile(r"^[^=<>!]*[^=<>!+\-*/%|&^]=(?!=)")
CALL = re.compile(r"\w+\s*\(")
COMMENT_ONLY = re.compile(r"^\s*(#|//|/\*|\*|\"\"\"|''')")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

PYTHON_NOISE_TOKENS = {
    "self", "def", "class", "return", "raise", "import", "from", "None", "True",
    "False", "and", "not", "for", "while", "else", "elif", "try", "except",
    "finally", "with", "pass", "continue", "break", "assert", "lambda", "print",
    "str", "int", "float", "list", "dict", "set", "tuple", "len", "the", "this",
    "that", "should", "would", "could", "have", "has", "was", "are",
}

COMPOUND_STMTS = (
    ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith,
    ast.Try, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
)


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip())


def is_noise_line(raw_line: str) -> bool:
    stripped = raw_line.strip()
    if not stripped:
        return True
    if COMMENT_ONLY.match(stripped):
        return True
    return stripped in {"pass", "...", "{", "}", "(", ")", "[", "]"}


# ---------------------------------------------------------------------------
# Patch parsing (unidiff-based, keeps source line numbers)
# ---------------------------------------------------------------------------


@dataclass
class FileDeletions:
    path: str
    # source_line_no -> raw deleted line text (without leading '-')
    lines: dict[int, str] = field(default_factory=dict)


@dataclass
class GoldPatch:
    file_deletions: list[FileDeletions] = field(default_factory=list)
    normalized_added_lines: set[str] = field(default_factory=set)

    @property
    def total_deleted(self) -> int:
        return sum(
            1
            for fd in self.file_deletions
            for raw in fd.lines.values()
            if normalize_line(raw) and not is_noise_line(raw)
        )


def parse_gold_patch(patch_text: object) -> GoldPatch:
    result = GoldPatch()
    if patch_text is None or (isinstance(patch_text, float) and math.isnan(patch_text)):
        return result
    text = str(patch_text)
    if not text.strip():
        return result
    try:
        patch = PatchSet(text.splitlines(keepends=True))
    except Exception:
        return result
    for patched_file in patch:
        fd = FileDeletions(path=patched_file.path)
        for hunk in patched_file:
            for line in hunk:
                if line.is_removed and line.source_line_no is not None:
                    fd.lines[line.source_line_no] = line.value.rstrip("\n")
                elif line.is_added:
                    norm = normalize_line(line.value)
                    if norm:
                        result.normalized_added_lines.add(norm)
        if fd.lines:
            result.file_deletions.append(fd)
    return result


@dataclass
class ModelPatchIndex:
    by_file: dict[str, set[str]] = field(default_factory=dict)
    all_lines: set[str] = field(default_factory=set)


def parse_model_patch(patch_text: object) -> ModelPatchIndex:
    index = ModelPatchIndex()
    if patch_text is None or (isinstance(patch_text, float) and math.isnan(patch_text)):
        return index
    text = str(patch_text)
    if not text.strip():
        return index
    current_file: str | None = None
    for raw in text.splitlines():
        if raw.startswith("diff --git "):
            parts = raw.split()
            if len(parts) >= 4:
                current_file = parts[3][2:] if parts[3].startswith("b/") else parts[3]
            continue
        if raw.startswith("--- "):
            target = raw[4:].strip()
            if target != "/dev/null":
                current_file = target[2:] if target.startswith("a/") else target
            continue
        if raw.startswith("+++ ") or raw.startswith("@@"):
            continue
        if raw.startswith("-") and not raw.startswith("---"):
            norm = normalize_line(raw[1:])
            if norm:
                index.by_file.setdefault(current_file or "<unknown>", set()).add(norm)
                index.all_lines.add(norm)
    return index


# ---------------------------------------------------------------------------
# AST unit construction
# ---------------------------------------------------------------------------


@dataclass
class DeletionUnit:
    file: str
    unit_type: str
    linenos: list[int] = field(default_factory=list)
    raw_lines: list[str] = field(default_factory=list)
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)

    @property
    def norms(self) -> list[str]:
        return [normalize_line(l) for l in self.raw_lines if normalize_line(l)]

    @property
    def spans(self) -> str:
        if not self.linenos:
            return ""
        nums = sorted(self.linenos)
        parts: list[str] = []
        start = prev = nums[0]
        for n in nums[1:]:
            if n == prev + 1:
                prev = n
                continue
            parts.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = n
        parts.append(f"{start}-{prev}" if prev > start else str(start))
        return ",".join(parts)


@dataclass
class StmtInfo:
    node: ast.stmt
    start: int
    end: int
    header_end: int  # last line of the header for compound stmts; == end for simple


def build_stmt_index(source: str) -> tuple[list[StmtInfo], dict[int, ast.stmt]] | None:
    """Return statement spans and a decorator-line -> definition-node map."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    stmts: list[StmtInfo] = []
    decorator_lines: dict[int, ast.stmt] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        header_end = end
        body = getattr(node, "body", None)
        if isinstance(node, COMPOUND_STMTS) and isinstance(body, list) and body:
            header_end = max(node.lineno, body[0].lineno - 1)
        stmts.append(StmtInfo(node=node, start=node.lineno, end=end, header_end=header_end))
        for decorator in getattr(node, "decorator_list", []) or []:
            dec_end = getattr(decorator, "end_lineno", decorator.lineno) or decorator.lineno
            for lineno in range(decorator.lineno, dec_end + 1):
                decorator_lines[lineno] = node
    return stmts, decorator_lines


def smallest_enclosing(stmts: list[StmtInfo], lineno: int) -> StmtInfo | None:
    best: StmtInfo | None = None
    for info in stmts:
        if info.start <= lineno <= info.end:
            if best is None or (info.end - info.start) < (best.end - best.start):
                best = info
    return best


def stmt_type_label(node: ast.stmt) -> str:
    return type(node).__name__.lower()


def imported_names(node: ast.stmt) -> set[str]:
    names: set[str] = set()
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            names.add(alias.asname or alias.name.split(".")[0])
    return names


def contiguous_run_units(fd: FileDeletions) -> list[DeletionUnit]:
    """Fallback: group contiguous deleted lines into block units."""
    units: list[DeletionUnit] = []
    current: DeletionUnit | None = None
    prev_lineno: int | None = None
    for lineno in sorted(fd.lines):
        raw = fd.lines[lineno]
        if is_noise_line(raw):
            prev_lineno = lineno
            continue
        if current is not None and prev_lineno is not None and lineno <= prev_lineno + 1:
            current.linenos.append(lineno)
            current.raw_lines.append(raw)
        else:
            current = DeletionUnit(file=fd.path, unit_type="block")
            current.linenos.append(lineno)
            current.raw_lines.append(raw)
            units.append(current)
        prev_lineno = lineno
    return [u for u in units if u.norms]


def ast_units_for_file(fd: FileDeletions, source: str) -> list[DeletionUnit]:
    index = build_stmt_index(source)
    if index is None:
        return contiguous_run_units(fd)
    stmts, decorator_lines = index

    # Lines inside string-constant expression statements (docstrings) are prose,
    # not behavioral code.
    docstring_lines: set[int] = set()
    for info in stmts:
        node = info.node
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            docstring_lines.update(range(info.start, info.end + 1))

    meaningful = {
        lineno: raw
        for lineno, raw in fd.lines.items()
        if not is_noise_line(raw) and normalize_line(raw) and lineno not in docstring_lines
    }
    if not meaningful:
        return []

    # Group deleted lines by owning statement (or decorator target / signature span).
    groups: dict[int, DeletionUnit] = {}  # keyed by id() of owning node or synthetic key
    node_of_group: dict[int, ast.stmt | None] = {}

    def add_to_group(key: int, node: ast.stmt | None, unit_type: str, lineno: int, raw: str) -> None:
        if key not in groups:
            groups[key] = DeletionUnit(file=fd.path, unit_type=unit_type)
            node_of_group[key] = node
        unit = groups[key]
        if lineno not in unit.linenos:
            unit.linenos.append(lineno)
            unit.raw_lines.append(raw)

    for lineno in sorted(meaningful):
        raw = meaningful[lineno]
        if lineno in decorator_lines:
            target = decorator_lines[lineno]
            target_deleted = target.lineno in meaningful
            if target_deleted:
                add_to_group(id(target), target, stmt_type_label(target), lineno, raw)
            else:
                add_to_group(-lineno, None, "decorator", lineno, raw)
            continue
        owner = smallest_enclosing(stmts, lineno)
        if owner is None:
            add_to_group(-1000000 - lineno, None, "block", lineno, raw)
            continue
        node = owner.node
        if isinstance(node, COMPOUND_STMTS) and lineno <= owner.header_end:
            # Line belongs to the compound statement's header (signature /
            # condition). Unit is the header span, not the whole body.
            add_to_group(
                id(node),
                node,
                "signature" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else stmt_type_label(node),
                lineno,
                raw,
            )
        else:
            add_to_group(id(node), node, stmt_type_label(node), lineno, raw)

    units = list(groups.values())
    unit_node = {id(u): node_of_group[key] for key, u in groups.items()}

    # Promote: when a compound statement is FULLY deleted (every non-noise
    # source line in its span is removed), absorb nested deleted units into one
    # block unit. A partial deletion (e.g. only a signature fragment plus some
    # body lines) must NOT absorb — those stay separate units.
    source_lines = source.splitlines()

    def fully_deleted(node: ast.stmt) -> bool:
        node_end = getattr(node, "end_lineno", node.lineno) or node.lineno
        start = node.lineno
        for decorator in getattr(node, "decorator_list", []) or []:
            start = min(start, decorator.lineno)
        for lineno in range(start, node_end + 1):
            if lineno > len(source_lines):
                return False
            if is_noise_line(source_lines[lineno - 1]):
                continue
            if lineno not in fd.lines:
                return False
        return True

    def unit_range(u: DeletionUnit) -> tuple[int, int]:
        return min(u.linenos), max(u.linenos)

    absorbed: set[int] = set()
    compound_units = [
        u for u in units
        if unit_node.get(id(u)) is not None
        and isinstance(unit_node[id(u)], COMPOUND_STMTS)
        and fully_deleted(unit_node[id(u)])
    ]
    # Largest spans first so outer compounds absorb inner ones transitively.
    compound_units.sort(
        key=lambda u: (getattr(unit_node[id(u)], "end_lineno", 0) or 0) - unit_node[id(u)].lineno,
        reverse=True,
    )
    for cu in compound_units:
        if id(cu) in absorbed:
            continue
        node = unit_node[id(cu)]
        node_end = getattr(node, "end_lineno", node.lineno) or node.lineno
        for other in units:
            if other is cu or id(other) in absorbed:
                continue
            lo, hi = unit_range(other)
            if node.lineno <= lo and hi <= node_end:
                for lineno, raw in zip(other.linenos, other.raw_lines):
                    if lineno not in cu.linenos:
                        cu.linenos.append(lineno)
                        cu.raw_lines.append(raw)
                absorbed.add(id(other))
        cu.linenos, cu.raw_lines = map(
            list, zip(*sorted(zip(cu.linenos, cu.raw_lines)))
        )
        # A fully deleted compound is a block removal, not a signature change.
        cu.unit_type = stmt_type_label(node)
    units = [u for u in units if id(u) not in absorbed]

    # Merge deleted imports into deleted units that use the imported names.
    import_units = [
        u for u in units
        if unit_node.get(id(u)) is not None and isinstance(unit_node[id(u)], (ast.Import, ast.ImportFrom))
    ]
    merged_imports: set[int] = set()
    for iu in import_units:
        names = imported_names(unit_node[id(iu)])
        if not names:
            continue
        pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b")
        for other in units:
            if other is iu or id(other) in merged_imports or other in import_units:
                continue
            if any(pattern.search(raw) for raw in other.raw_lines):
                for lineno, raw in zip(iu.linenos, iu.raw_lines):
                    if lineno not in other.linenos:
                        other.linenos.append(lineno)
                        other.raw_lines.append(raw)
                other.linenos, other.raw_lines = map(
                    list, zip(*sorted(zip(other.linenos, other.raw_lines)))
                )
                other.unit_type += "+import"
                merged_imports.add(id(iu))
                break
    units = [u for u in units if id(u) not in merged_imports]

    for u in units:
        node = unit_node.get(id(u))
        if node is not None and isinstance(node, (ast.Import, ast.ImportFrom)):
            u.unit_type = "import"
        elif (
            node is not None
            and isinstance(node, COMPOUND_STMTS)
            and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not u.unit_type.endswith("+import")
        ):
            # Header-only deletion of a compound whose body survives is a
            # condition change, not a block removal.
            info = next((s for s in stmts if s.node is node), None)
            if info is not None and all(l <= info.header_end for l in u.linenos):
                u.unit_type = f"condition:{stmt_type_label(node)}"

    return [u for u in units if u.norms]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def problem_tokens(problem_statement: str) -> set[str]:
    tokens = set(IDENTIFIER.findall(problem_statement))
    return {t for t in tokens if t not in PYTHON_NOISE_TOKENS and len(t) >= 4}


def score_unit(unit: DeletionUnit, gold: GoldPatch, statement_tokens: set[str]) -> None:
    score = 0.0
    reasons: list[str] = []
    norms = unit.norms
    combined = " ".join(l.strip() for l in unit.raw_lines)

    pure_fraction = (
        sum(1 for n in norms if n not in gold.normalized_added_lines) / len(norms) if norms else 0.0
    )
    score += 3.0 * pure_fraction
    if pure_fraction >= 0.99:
        reasons.append(
            "pure removal: no line of this unit is re-added anywhere in the gold patch, so the fix depends on this code being gone"
        )
    elif pure_fraction > 0:
        reasons.append(
            f"{pure_fraction:.0%} of the unit is removed outright; the rest is replaced by modified logic"
        )
    else:
        reasons.append("the unit is replaced by modified logic elsewhere in the gold patch")

    if unit.unit_type == "import":
        score -= 4.0
        reasons.append("standalone import-statement change (usually incidental to the behavioral fix)")
    if unit.unit_type.endswith("+import"):
        score += 0.5
        reasons.append("removes an import together with the code that used it")
    if unit.unit_type == "decorator":
        score += 2.0
        reasons.append("removes a decorator, altering the decorated function's behavior")
    if unit.unit_type == "signature":
        score += 1.5
        reasons.append("changes a function/class signature (whole signature treated as one unit)")
    if unit.unit_type in {"functiondef", "asyncfunctiondef", "classdef"}:
        score += 2.5
        reasons.append("removes an entire function/class definition, eliminating an obsolete code path or API")
    if unit.unit_type in {"if", "for", "while", "with", "try", "asyncfor", "asyncwith"}:
        score += 3.0
        reasons.append(
            f"removes a whole '{unit.unit_type}' block, directly changing which branch/path the code takes"
        )
    if unit.unit_type.startswith("condition:"):
        score += 3.0
        keyword = unit.unit_type.split(":", 1)[1]
        reasons.append(
            f"changes the '{keyword}' condition guarding a kept block, directly altering when that branch runs"
        )

    has_control = any(CONTROL_KEYWORDS.match(l.strip()) for l in unit.raw_lines)
    if (
        has_control
        and unit.unit_type not in {"if", "for", "while", "with", "try"}
        and not unit.unit_type.startswith("condition:")
    ):
        keyword = next(
            l.strip().split()[0].rstrip(":") for l in unit.raw_lines if CONTROL_KEYWORDS.match(l.strip())
        )
        score += 3.0
        reasons.append(f"removes control flow ('{keyword}'), directly changing which branch/value the code takes")
    if COMPARISON_OPS.search(combined):
        score += 1.5
        reasons.append("contains conditional/comparison logic, so deleting it changes a behavioral decision")
    if any(ASSIGNMENT.match(l.strip()) for l in unit.raw_lines):
        score += 1.0
        reasons.append("removes state/variable assignment")
    if CALL.search(combined) and unit.unit_type not in {"signature", "functiondef", "classdef"}:
        score += 1.0
        reasons.append("removes function/method call(s)")

    line_tokens = set(IDENTIFIER.findall(combined))
    overlap = line_tokens & statement_tokens
    if overlap:
        score += min(2.0, 0.5 * len(overlap))
        sample = ", ".join(sorted(overlap)[:4])
        reasons.append(f"references identifiers named in the problem statement ({sample})")

    score += min(1.5, len(norms) * 0.3)
    if len(norms) > 1:
        reasons.append(f"spans {len(norms)} deleted lines forming one {unit.unit_type} unit")

    unit.score = score
    unit.reasons = reasons


# ---------------------------------------------------------------------------
# Unit selection and adoption
# ---------------------------------------------------------------------------


def build_units(
    gold: GoldPatch,
    repo: str | None,
    base_commit: str | None,
    fetcher: SourceFetcher,
    statement_tokens: set[str],
) -> list[DeletionUnit]:
    units: list[DeletionUnit] = []
    for fd in gold.file_deletions:
        source: str | None = None
        if fd.path.endswith(".py") and repo and base_commit:
            source = fetcher.fetch(repo, base_commit, fd.path)
        if source is not None:
            units.extend(ast_units_for_file(fd, source))
        else:
            units.extend(contiguous_run_units(fd))
    for unit in units:
        score_unit(unit, gold, statement_tokens)
    units.sort(key=lambda u: u.score, reverse=True)
    return units


def unit_adoption(unit: DeletionUnit, model: ModelPatchIndex) -> float:
    """Share of the unit's deleted lines the model also deleted."""
    norms = unit.norms
    if not norms:
        return 0.0
    same_file = model.by_file.get(unit.file, set())
    matched = 0
    for norm in norms:
        if norm in same_file:
            matched += 1
        elif len(norm) >= 15 and norm in model.all_lines:
            matched += 1
    return matched / len(norms)


def unit_display(unit: DeletionUnit) -> str:
    header = f"{unit.file} [lines {unit.spans}] ({unit.unit_type}):"
    body = "\n".join(f"    {l.strip()}" for l in unit.raw_lines)
    return f"{header}\n{body}"


def build_reasoning(
    top: DeletionUnit,
    adoption: dict[str, bool],
    statuses: dict[str, str],
    top_tests: list[dict[str, object]],
) -> str:
    reason_text = "; ".join(top.reasons)
    adopters = [m for m, a in adoption.items() if a]
    pass_adopters = sum(1 for m in adopters if statuses.get(m) == "PASS")
    fail_adopters = len(adopters) - pass_adopters
    non_adopters = [m for m in adoption if m not in adopters]
    pass_non = sum(1 for m in non_adopters if statuses.get(m) == "PASS")
    fail_non = len(non_adopters) - pass_non
    evidence = (
        f"Adoption evidence: {len(adopters)}/{len(adoption)} models deleted this unit "
        f"({pass_adopters} passed, {fail_adopters} failed); among the {len(non_adopters)} models that kept it, "
        f"{pass_non} passed and {fail_non} failed."
    )
    listed = listed_tests(top_tests)
    if listed:
        best = listed[0]
        idents = ", ".join(best["matched_identifiers"][:4])
        coverage = (
            f"Test coverage (static identifier overlap, not executed coverage): {best['kind']} test "
            f"{best['name']}() statically references this unit's identifiers ({idents})."
        )
    else:
        unlisted_note = (
            f" {len(top_tests)} new test(s) in test_patch reference it but are not in the F2P/P2P lists."
            if top_tests
            else ""
        )
        coverage = (
            "Test coverage: no F2P or test_patch-visible P2P test references this unit's identifiers "
            f"(static check; pre-existing P2P tests not in test_patch were not searched).{unlisted_note}"
        )
    return f"Selected as the most important deletion unit because: {reason_text}. {evidence} {coverage}"


# ---------------------------------------------------------------------------
# Test coverage (static): does any F2P / test_patch-visible P2P test reference
# the deleted unit's identifiers?
# ---------------------------------------------------------------------------


TEST_DEF_RE = re.compile(r"^(\s*)(?:async\s+)?def\s+(test\w+)\s*\(")
HUNK_SECTION_DEF_RE = re.compile(r"def\s+(test\w+)\s*\(")
CLASS_DEF_RE = re.compile(r"^(\s*)class\s+(\w+)")


@dataclass
class TestFunc:
    name: str
    file: str
    klass: str = ""       # enclosing class name when known ("" for module-level or unknown)
    body: str = ""        # context + added lines inside the function (docstring matching)
    added_body: str = ""  # added lines only (identifier matching)


def parse_test_functions(test_patch: object) -> list[TestFunc]:
    """Extract test functions touched by test_patch, attributing added lines.

    Walks context AND added lines in order so a modified existing test whose
    `def` line is unchanged (context) still owns the added lines that follow.
    Falls back to the hunk section header (`@@ ... @@ def test_x(...):`) when
    no def line appears inside the hunk.
    """
    if test_patch is None or (isinstance(test_patch, float) and math.isnan(test_patch)):
        return []
    text = str(test_patch)
    if not text.strip():
        return []
    try:
        patch = PatchSet(text.splitlines(keepends=True))
    except Exception:
        return []

    funcs: dict[tuple[str, str, str], TestFunc] = {}

    def get_func(file: str, name: str, klass: str) -> TestFunc:
        key = (file, klass, name)
        if key not in funcs:
            funcs[key] = TestFunc(name=name, file=file, klass=klass)
        return funcs[key]

    for patched_file in patch:
        file_path = patched_file.path
        for hunk in patched_file:
            current: TestFunc | None = None
            current_indent = -1
            current_class = ""
            class_indent = -1
            section = getattr(hunk, "section_header", "") or ""
            section_match = HUNK_SECTION_DEF_RE.search(section)
            if section_match:
                current = get_func(file_path, section_match.group(1), "")
                current_indent = 0
            for line in hunk:
                if line.is_removed:
                    continue
                value = line.value.rstrip("\n")
                class_match = CLASS_DEF_RE.match(value)
                if class_match:
                    current_class = class_match.group(2)
                    class_indent = len(class_match.group(1))
                    current = None
                    continue
                def_match = TEST_DEF_RE.match(value)
                if def_match:
                    indent = len(def_match.group(1))
                    # A def at or left of the class's indent is outside it.
                    if current_class and class_indent >= 0 and indent <= class_indent:
                        current_class = ""
                        class_indent = -1
                    current = get_func(file_path, def_match.group(2), current_class)
                    current_indent = indent
                    if line.is_added:
                        current.added_body += value + "\n"
                    current.body += value + "\n"
                    continue
                if current is None:
                    continue
                stripped = value.strip()
                # A dedented non-blank line ends the current function scope.
                if stripped and len(value) - len(value.lstrip()) <= current_indent:
                    current = None
                    continue
                current.body += value + "\n"
                if line.is_added:
                    current.added_body += value + "\n"

    return [f for f in funcs.values() if f.added_body.strip() or f.body.strip()]


def parse_test_name_list(raw: object) -> tuple[set[tuple[str, str]], list[str]]:
    """Return ({(bare test name, class or "")}, prose entries without a test token).

    Selector formats handled: `test_x (module.Class)`, `path::Class::test_x`,
    `path::test_x`, and dotted `module.Class.test_x`. Class is "" when the
    selector carries none.
    """
    selectors: set[tuple[str, str]] = set()
    prose: list[str] = []
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return selectors, prose
    try:
        entries = json.loads(str(raw)) if isinstance(raw, str) else list(raw)
    except (json.JSONDecodeError, TypeError):
        return selectors, prose
    for entry in entries:
        if not isinstance(entry, str):
            continue
        parts = entry.split()
        token = parts[0] if parts else ""
        candidates = re.split(r"::|\.", token)
        bare = next((c for c in reversed(candidates) if c.startswith("test") and not c.endswith(".py")), None)
        if not bare:
            prose.append(entry.strip())
            continue
        bare = re.sub(r"\[.*\]$", "", bare)
        klass = ""
        # 'test_x (module.Class)' unittest format
        paren = re.search(r"\(([\w.]+)\)", entry)
        if paren:
            klass = paren.group(1).split(".")[-1]
        else:
            # pytest 'path::Class::test_x' or dotted 'module.Class.test_x'
            index = candidates.index(bare) if bare in candidates else -1
            if index > 0:
                prev = candidates[index - 1]
                if prev and prev[0].isupper():
                    klass = prev
        selectors.add((bare, klass))
    return selectors, prose


def selector_matches(name: str, klass: str, selectors: set[tuple[str, str]]) -> bool:
    """Match a parsed test function against selectors, honoring class context.

    When the selector carries a class and the function's class is known, both
    must agree. A selector without a class matches any function of that name;
    a function with unknown class ("") matches any selector of that name.
    """
    for sel_name, sel_class in selectors:
        if sel_name != name:
            continue
        if not sel_class or not klass or sel_class == klass:
            return True
    return False


def classify_test(
    func: TestFunc,
    f2p: tuple[set[tuple[str, str]], list[str]],
    p2p: tuple[set[tuple[str, str]], list[str]],
) -> str:
    f2p_selectors, f2p_prose = f2p
    p2p_selectors, p2p_prose = p2p
    if selector_matches(func.name, func.klass, f2p_selectors) or any(
        sentence and sentence in func.body for sentence in f2p_prose
    ):
        return "F2P"
    if selector_matches(func.name, func.klass, p2p_selectors) or any(
        sentence and sentence in func.body for sentence in p2p_prose
    ):
        return "P2P"
    return "new"


def unit_identifiers(unit: DeletionUnit) -> set[str]:
    combined = " ".join(l.strip() for l in unit.raw_lines)
    tokens = set(IDENTIFIER.findall(combined))
    return {t for t in tokens if t not in PYTHON_NOISE_TOKENS and len(t) >= 4}


def unit_test_coverage(
    unit: DeletionUnit,
    test_funcs: list[TestFunc],
    f2p: tuple[set[tuple[str, str]], list[str]],
    p2p: tuple[set[tuple[str, str]], list[str]],
) -> list[dict[str, object]]:
    """Tests whose added lines reference identifiers from the deleted unit."""
    idents = unit_identifiers(unit)
    if not idents:
        return []
    covering: list[dict[str, object]] = []
    for func in test_funcs:
        matched = sorted(
            i for i in idents if re.search(r"\b" + re.escape(i) + r"\b", func.added_body)
        )
        if matched:
            covering.append(
                {
                    "name": func.name,
                    "file": func.file,
                    "class": func.klass,
                    "kind": classify_test(func, f2p, p2p),
                    "matched_identifiers": matched,
                }
            )
    kind_order = {"F2P": 0, "P2P": 1, "new": 2}
    covering.sort(key=lambda c: (kind_order.get(str(c["kind"]), 3), str(c["name"])))
    return covering


def listed_tests(tests: list[dict[str, object]]) -> list[dict[str, object]]:
    """Tests that are in the task's F2P/P2P lists (excludes kind == 'new')."""
    return [t for t in tests if t["kind"] in {"F2P", "P2P"}]


def coverage_phrase(tests: list[dict[str, object]]) -> str:
    listed = listed_tests(tests)
    unlisted = [t for t in tests if t["kind"] == "new"]
    if not listed and not unlisted:
        return "not covered"
    parts = []
    for t in listed[:3]:
        idents = ", ".join(t["matched_identifiers"][:4])
        parts.append(f"{t['name']}() [{t['kind']} via {idents}]")
    if listed:
        more = f" (+{len(listed) - 3} more)" if len(listed) > 3 else ""
        phrase = "statically referenced by " + ", ".join(parts) + more
        if unlisted:
            phrase += f"; also referenced by {len(unlisted)} unlisted new test(s)"
        return phrase
    names = ", ".join(f"{t['name']}()" for t in unlisted[:3])
    return f"not covered by listed tests (referenced only by unlisted new test(s): {names})"


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def load_dataset_records(dataset_path: Path) -> dict[str, dict[str, object]]:
    lookup: dict[str, dict[str, object]] = {}
    with dataset_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                lookup[record["instance_id"]] = {
                    "repo": record.get("repo"),
                    "base_commit": record.get("base_commit"),
                    "test_patch": record.get("test_patch", ""),
                    "FAIL_TO_PASS": record.get("FAIL_TO_PASS", "[]"),
                    "PASS_TO_PASS": record.get("PASS_TO_PASS", "[]"),
                }
    return lookup


def build_output(
    df: pd.DataFrame,
    dataset_records: dict[str, dict[str, object]],
    fetcher: SourceFetcher,
    top_k: int,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        instance_id = row["instance_id"]
        gold = parse_gold_patch(row["gold_patch"])
        statement_tokens = problem_tokens(str(row.get("problem_statement", "")))
        dataset_record = dataset_records.get(instance_id, {})
        repo = dataset_record.get("repo")
        base_commit = dataset_record.get("base_commit")
        units = build_units(gold, repo, base_commit, fetcher, statement_tokens)
        important = units[:top_k]

        test_funcs = parse_test_functions(dataset_record.get("test_patch", ""))
        f2p = parse_test_name_list(dataset_record.get("FAIL_TO_PASS", "[]"))
        p2p = parse_test_name_list(dataset_record.get("PASS_TO_PASS", "[]"))

        model_patches = {m: parse_model_patch(row.get(f"{m}_patch", "")) for m in MODEL_PREFIXES}
        statuses = {m: str(row.get(f"{m}_status", "")).strip().upper() for m in MODEL_PREFIXES}

        record: dict[str, object] = {
            "task_group": row["task_group"],
            "instance_id": instance_id,
            "gold_patch": row["gold_patch"],
            "num_gold_deleted_lines": gold.total_deleted,
            "num_deletion_units": len(units),
            "num_important_units": len(important),
        }

        if not important:
            record["important_deletion_units"] = ""
            record["most_important_deletion"] = ""
            record["important_deletion_targets"] = "[]"
            record["most_important_covered"] = ""
            record["most_important_not_covered"] = ""
            record["covering_tests"] = "[]"
            record["coverage_summary"] = ""
            record["importance_reasoning"] = (
                "Gold patch contains no meaningful code deletions (purely additive or comment/whitespace-only removals); "
                "deletion adoption is not applicable for this task."
            )
            for model in MODEL_PREFIXES:
                record[f"{model}_status"] = statuses[model]
                record[f"{model}_adopted_most_important"] = ""
                record[f"{model}_adoption_ratio"] = ""
            records.append(record)
            continue

        top = important[0]
        unit_tests = [unit_test_coverage(u, test_funcs, f2p, p2p) for u in important]
        record["important_deletion_units"] = "\n\n".join(
            f"#{rank} {unit_display(u)}" for rank, u in enumerate(important, start=1)
        )
        record["most_important_deletion"] = unit_display(top)
        record["important_deletion_targets"] = json.dumps(
            [
                {
                    "file": u.file,
                    "rank": rank,
                    "type": u.unit_type,
                    "spans": u.spans,
                    "norms": u.norms,
                    "covered": bool(listed_tests(tests)),
                    "tests": tests,
                }
                for rank, (u, tests) in enumerate(zip(important, unit_tests), start=1)
            ],
            ensure_ascii=False,
        )
        record["most_important_covered"] = int(bool(listed_tests(unit_tests[0])))
        record["most_important_not_covered"] = int(not listed_tests(unit_tests[0]))
        record["covering_tests"] = json.dumps(
            [{"rank": rank, "tests": tests} for rank, tests in enumerate(unit_tests, start=1)],
            ensure_ascii=False,
        )
        record["coverage_summary"] = "; ".join(
            f"#{rank} {coverage_phrase(tests)}" for rank, tests in enumerate(unit_tests, start=1)
        )

        top_adoption: dict[str, bool] = {}
        for model in MODEL_PREFIXES:
            patch = model_patches[model]
            coverages = [unit_adoption(u, patch) for u in important]
            adopted_flags = [c >= ADOPTION_THRESHOLD for c in coverages]
            top_adoption[model] = adopted_flags[0]
            record[f"{model}_status"] = statuses[model]
            record[f"{model}_adopted_most_important"] = int(adopted_flags[0])
            record[f"{model}_adoption_ratio"] = round(sum(adopted_flags) / len(adopted_flags), 3)

        record["importance_reasoning"] = build_reasoning(top, top_adoption, statuses, unit_tests[0])
        records.append(record)

    ordered_columns = [
        "task_group",
        "instance_id",
        "gold_patch",
        "num_gold_deleted_lines",
        "num_deletion_units",
        "num_important_units",
        "important_deletion_units",
        "most_important_deletion",
        "important_deletion_targets",
        "most_important_covered",
        "most_important_not_covered",
        "covering_tests",
        "coverage_summary",
        "importance_reasoning",
    ]
    for model in MODEL_PREFIXES:
        ordered_columns += [
            f"{model}_status",
            f"{model}_adopted_most_important",
            f"{model}_adoption_ratio",
        ]
    return pd.DataFrame.from_records(records)[ordered_columns]


def print_summary(output: pd.DataFrame) -> None:
    with_deletion = output[output["most_important_deletion"] != ""]
    print(f"Tasks analyzed: {len(output)}")
    print(f"Tasks with a meaningful gold deletion unit: {len(with_deletion)}")
    print(f"Tasks with no meaningful gold deletion: {len(output) - len(with_deletion)}")
    covered = pd.to_numeric(with_deletion["most_important_covered"], errors="coerce")
    print(
        f"Top unit covered by an F2P/test_patch-visible P2P test: {int(covered.sum())}/{len(with_deletion)} "
        f"({covered.mean():.1%})"
    )
    for group, subset in with_deletion.groupby("task_group"):
        group_covered = pd.to_numeric(subset["most_important_covered"], errors="coerce")
        print(f"\n[{group}] ({len(subset)} tasks with deletion units, {group_covered.mean():.1%} top-unit coverage)")
        for model in MODEL_PREFIXES:
            adopted = pd.to_numeric(subset[f"{model}_adopted_most_important"], errors="coerce")
            passed = subset[f"{model}_status"] == "PASS"
            rate = adopted.mean()
            adopted_pass = passed[adopted == 1].mean() if (adopted == 1).any() else float("nan")
            missed_pass = passed[adopted == 0].mean() if (adopted == 0).any() else float("nan")
            print(
                f"  {model:16s} adopted most-important unit: {rate:6.1%} | "
                f"pass rate when adopted: {adopted_pass:6.1%} | when missed: {missed_pass:6.1%}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default=PROJECT_ROOT / "data" / "hard_failure_patch_comparison.csv"
    )
    parser.add_argument(
        "--output", default=PROJECT_ROOT / "data" / "important_deletion_analysis.csv"
    )
    parser.add_argument(
        "--dataset",
        default=PROJECT_ROOT / "data" / "SWE-bench_Verified.jsonl",
        help="Full dataset JSONL used to look up repo and base_commit per instance.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / ".source_cache",
        help="Pre-patch source cache shared with filter_by_deleted_lines.py.",
    )
    parser.add_argument("--offline", action="store_true", help="Use only cached sources; no GitHub fetches.")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of important deletion units to track per task")
    args = parser.parse_args()

    dataset_records = load_dataset_records(Path(args.dataset))
    fetcher = SourceFetcher(args.cache_dir, offline=args.offline)
    df = pd.read_csv(Path(args.input))
    output = build_output(df, dataset_records, fetcher, top_k=args.top_k)
    output.to_csv(Path(args.output), index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Wrote {len(output)} rows to {args.output}")
    if fetcher.failures:
        print(f"Source fetch failures (fell back to block units): {fetcher.failures}")
    print()
    print_summary(output)


if __name__ == "__main__":
    main()
