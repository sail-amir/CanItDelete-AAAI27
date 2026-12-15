#!/usr/bin/env python3
"""Filter SWE-bench JSONL records by meaningful deleted lines in patches.

Deletion/addition counting is AST scope-aware: a deleted code line only cancels
against an added line when the same normalized line reappears inside the SAME
function/class scope of the SAME file. A line deleted from one function and
added to a different function counts as both a real deletion and a real
addition. Scopes are resolved by parsing the pre-patch source (fetched from
GitHub at the record's base_commit, cached locally) and the reconstructed
post-patch source with Python's `ast` module. Non-Python files or unparseable
sources fall back to file-level scope.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unidiff import PatchSet

try:
    import requests
except ImportError:  # pragma: no cover - requests is in requirements.txt
    requests = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "SWE-bench_Verified.jsonl"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "SWE-bench_Verified.filtered.jsonl"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / ".source_cache"

BLOCK_COMMENT_ONLY_RE = re.compile(r"^(?:/\*+|\*+/?|\*/|<!--|-->|'''|\"\"\")\s*$")
COMMENT_PREFIXES = ("#", "//", "--", ";", "*", "<!--", "-->", "'''", '"""')

MODULE_SCOPE = "<module>"


@dataclass(frozen=True)
class PatchAnalysis:
    has_valid_non_comment_patch: bool
    unique_deleted_line_count: int
    unique_added_line_count: int
    used_ast_scopes: bool = False


@dataclass
class FilterStats:
    total_records: int = 0
    valid_non_comment_patch: int = 0
    has_min_pure_deletions: int = 0
    matching_deletion_addition_ratio: int = 0
    passed_all_filters: int = 0
    records_with_ast_scopes: int = 0
    source_fetch_failures: int = 0


def is_comment_or_blank(line: str) -> bool:
    """Return whether a changed line is blank or likely comment-only."""
    stripped = line.strip()
    if not stripped:
        return True
    if BLOCK_COMMENT_ONLY_RE.match(stripped):
        return True
    return stripped.startswith(COMMENT_PREFIXES)


def normalize_code_line(line: str) -> str:
    """Normalize a line enough to detect delete-and-add formatting changes."""
    return "".join(line.split())


class SourceFetcher:
    """Fetch pre-patch file contents from GitHub raw at a commit, with a disk cache."""

    def __init__(self, cache_dir: Path, offline: bool = False) -> None:
        self.cache_dir = cache_dir
        self.offline = offline
        self.failures = 0

    def fetch(self, repo: str, commit: str, path: str) -> str | None:
        safe_path = path.replace("\\", "/").lstrip("/")
        cache_file = self.cache_dir / repo.replace("/", "__") / commit / safe_path
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8", errors="replace")
        if self.offline or requests is None:
            return None
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{safe_path}"
        try:
            response = requests.get(url, timeout=30)
        except Exception:
            self.failures += 1
            return None
        if response.status_code != 200:
            self.failures += 1
            return None
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(response.text, encoding="utf-8")
        return response.text


def apply_patched_file(pre_lines: list[str], patched_file: Any) -> list[str]:
    """Reconstruct the post-patch file content from pre-patch lines and hunks."""
    post_lines: list[str] = []
    cursor = 0  # 0-based index into pre_lines
    for hunk in patched_file:
        hunk_start = max(hunk.source_start - 1, 0)
        post_lines.extend(pre_lines[cursor:hunk_start])
        cursor = hunk_start
        for line in hunk:
            if line.is_context:
                post_lines.append(line.value)
                cursor += 1
            elif line.is_removed:
                cursor += 1
            elif line.is_added:
                post_lines.append(line.value)
    post_lines.extend(pre_lines[cursor:])
    return post_lines


def build_scope_map(source: str) -> dict[int, str] | None:
    """Map each source line to its deepest enclosing function/class qualname."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None

    scope_map: dict[int, str] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualname = f"{prefix}.{child.name}" if prefix else child.name
                end = getattr(child, "end_lineno", child.lineno) or child.lineno
                for lineno in range(child.lineno, end + 1):
                    scope_map[lineno] = qualname
                visit(child, qualname)
            else:
                visit(child, prefix)

    visit(tree, "")
    return scope_map


def scope_for_line(scope_map: dict[int, str] | None, lineno: int | None) -> str:
    if scope_map is None or lineno is None:
        return MODULE_SCOPE
    return scope_map.get(lineno, MODULE_SCOPE)


def analyze_patch(
    patch_text: str,
    repo: str | None = None,
    base_commit: str | None = None,
    fetcher: SourceFetcher | None = None,
) -> PatchAnalysis:
    """Analyze a unified diff for non-comment changes and scope-aware pure deletions.

    Deleted and added lines are keyed by (file, enclosing scope, normalized text).
    A deletion is "pure" only when no identical normalized line is added back in
    the same scope of the same file. Without source access (non-Python file,
    fetch failure, offline), the file itself acts as a single scope.
    """
    if not patch_text or not patch_text.strip():
        return PatchAnalysis(False, 0, 0)

    try:
        patch = PatchSet(patch_text.splitlines(keepends=True))
    except Exception:
        return PatchAnalysis(False, 0, 0)

    deleted_keys: set[tuple[str, str, str]] = set()
    added_keys: set[tuple[str, str, str]] = set()
    any_ast_scope = False

    for patched_file in patch:
        file_path = patched_file.path
        pre_scope_map: dict[int, str] | None = None
        post_scope_map: dict[int, str] | None = None

        if file_path.endswith(".py") and repo and base_commit and fetcher is not None:
            if patched_file.is_added_file:
                pre_source = ""
            else:
                pre_source = fetcher.fetch(repo, base_commit, file_path)
            if pre_source is not None:
                pre_lines = pre_source.splitlines(keepends=True)
                post_lines = apply_patched_file(pre_lines, patched_file)
                pre_scope_map = build_scope_map(pre_source)
                post_scope_map = build_scope_map("".join(post_lines))
                if pre_scope_map is not None or post_scope_map is not None:
                    any_ast_scope = True

        for hunk in patched_file:
            for line in hunk:
                if line.is_removed and not is_comment_or_blank(line.value):
                    scope = scope_for_line(pre_scope_map, line.source_line_no)
                    deleted_keys.add((file_path, scope, normalize_code_line(line.value)))
                elif line.is_added and not is_comment_or_blank(line.value):
                    scope = scope_for_line(post_scope_map, line.target_line_no)
                    added_keys.add((file_path, scope, normalize_code_line(line.value)))

    changed_keys = deleted_keys | added_keys
    pure_deleted = deleted_keys - added_keys
    pure_added = added_keys - deleted_keys

    return PatchAnalysis(bool(changed_keys), len(pure_deleted), len(pure_added), any_ast_scope)


def parse_ratio(ratio: str) -> tuple[int, int]:
    """Parse a deletion:addition ratio, such as 1:2."""
    parts = ratio.strip().split(":")
    if len(parts) != 2:
        raise ValueError("Ratio must be in deletion:addition format, such as 1:2")

    try:
        deletion_ratio, addition_ratio = (int(part.strip()) for part in parts)
    except ValueError as error:
        raise ValueError("Ratio values must be positive integers") from error

    if deletion_ratio < 1 or addition_ratio < 1:
        raise ValueError("Ratio values must be at least 1")
    return deletion_ratio, addition_ratio


def matches_deletion_addition_ratio(
    unique_deleted_lines: int,
    unique_added_lines: int,
    deletion_ratio: int,
    addition_ratio: int,
) -> bool:
    """Return whether unique changes meet the rounded deletion:addition ratio target."""
    if unique_deleted_lines < 1 and unique_added_lines < 1:
        return False

    if deletion_ratio == addition_ratio:
        return unique_deleted_lines == unique_added_lines

    if addition_ratio > deletion_ratio:
        required_additions = round(unique_deleted_lines * addition_ratio / deletion_ratio)
        return unique_added_lines >= required_additions

    required_deletions = round(unique_added_lines * deletion_ratio / addition_ratio)
    return unique_deleted_lines >= required_deletions


def iter_jsonl(input_path: Path) -> Any:
    """Yield JSON objects from a JSONL file."""
    with input_path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error


def filter_jsonl(
    input_path: Path,
    output_path: Path,
    deletion_ratio: int,
    addition_ratio: int,
    patch_field: str,
    fetcher: SourceFetcher,
    min_pure_deletions: int = 1,
) -> FilterStats:
    """Filter records and write passing rows in the original JSONL format."""
    stats = FilterStats()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        for record in iter_jsonl(input_path):
            stats.total_records += 1
            patch_text = record.get(patch_field, "")
            analysis = analyze_patch(
                patch_text if isinstance(patch_text, str) else "",
                repo=record.get("repo"),
                base_commit=record.get("base_commit"),
                fetcher=fetcher,
            )
            if stats.total_records % 50 == 0:
                print(f"  processed {stats.total_records} records...", flush=True)

            if analysis.used_ast_scopes:
                stats.records_with_ast_scopes += 1
            if analysis.has_valid_non_comment_patch:
                stats.valid_non_comment_patch += 1
            has_min_deletions = analysis.unique_deleted_line_count >= min_pure_deletions
            if has_min_deletions:
                stats.has_min_pure_deletions += 1
            matches_ratio = matches_deletion_addition_ratio(
                analysis.unique_deleted_line_count,
                analysis.unique_added_line_count,
                deletion_ratio,
                addition_ratio,
            )
            if matches_ratio:
                stats.matching_deletion_addition_ratio += 1
            if (
                analysis.has_valid_non_comment_patch
                and has_min_deletions
                and matches_ratio
            ):
                stats.passed_all_filters += 1
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    stats.source_fetch_failures = fetcher.failures
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter SWE-bench JSONL records by valid patches and scope-aware unique deleted code lines."
    )
    parser.add_argument(
        "--deletion-addition-ratio",
        "-r",
        help="Deletion:addition ratio to require, such as 1:2. If omitted, prompts for input.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Input JSONL path. Defaults to {DEFAULT_INPUT_PATH}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSONL path. Defaults to {DEFAULT_OUTPUT_PATH}.",
    )
    parser.add_argument(
        "--patch-field",
        default="patch",
        help="JSON field containing the unified diff patch. Defaults to patch.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Directory for cached pre-patch source files. Defaults to {DEFAULT_CACHE_DIR}.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not fetch sources from GitHub; use only cached files, falling back to file-level scopes.",
    )
    parser.add_argument(
        "--min-pure-deletions",
        type=int,
        default=1,
        help=(
            "Require at least this many pure deletions: lines removed from a function/class scope "
            "and not re-added in the same scope. Defaults to 1. Use 0 to disable."
        ),
    )
    return parser.parse_args()


def prompt_deletion_addition_ratio() -> tuple[int, int]:
    """Prompt the user for a deletion:addition ratio."""
    while True:
        user_input = input("Deletion:addition ratio for unique pure-code lines, e.g. 1:2: ").strip()
        try:
            return parse_ratio(user_input)
        except ValueError as error:
            print(error)


def main() -> None:
    args = parse_args()
    deletion_ratio, addition_ratio = (
        parse_ratio(args.deletion_addition_ratio)
        if args.deletion_addition_ratio
        else prompt_deletion_addition_ratio()
    )

    fetcher = SourceFetcher(args.cache_dir, offline=args.offline)
    stats = filter_jsonl(
        args.input,
        args.output,
        deletion_ratio,
        addition_ratio,
        args.patch_field,
        fetcher,
        min_pure_deletions=args.min_pure_deletions,
    )
    print(f"Total problems: {stats.total_records}")
    print(f"Problems with non-empty, non-comment valid patches: {stats.valid_non_comment_patch}")
    print(
        f"Problems with at least {args.min_pure_deletions} pure deletion(s) "
        f"(removed from a scope, not re-added there): {stats.has_min_pure_deletions}"
    )
    print(f"Problems analyzed with AST function/class scopes: {stats.records_with_ast_scopes}")
    print(f"Source fetch failures (fell back to file-level scope): {stats.source_fetch_failures}")
    print(
        "Problems matching deletion:addition ratio "
        f"{deletion_ratio}:{addition_ratio}: "
        f"{stats.matching_deletion_addition_ratio}"
    )
    print(f"Problems passing all filters: {stats.passed_all_filters}")
    print(f"Wrote filtered JSONL: {args.output}")


if __name__ == "__main__":
    main()
