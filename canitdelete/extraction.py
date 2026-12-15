"""Frozen model-response extraction and canonical comparison rules."""

from __future__ import annotations

import re

from .models import ExtractionResult


FENCED_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
OPEN_FENCE = re.compile(r"```[^\n]*(?:\n|$)")


def normalize_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalized_lines(text: str) -> list[str]:
    lines = [line.rstrip() for line in normalize_line_endings(text).split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def normalized_text(text: str) -> str:
    return "\n".join(normalized_lines(text))


def loose_text(text: str) -> str:
    return re.sub(r"\s+", "", normalize_line_endings(text))


def strict_equal(left: str, right: str) -> bool:
    return normalized_lines(left) == normalized_lines(right)


def loose_equal(left: str, right: str) -> bool:
    return loose_text(left) == loose_text(right)


def extract_generated_code(content: str) -> ExtractionResult:
    """Extract a full-file response without being confused by fences in source text.

    The historical comparison first recognized a whole-response outer envelope by
    standalone fence lines.  That step matters for source files containing Markdown
    examples or triple-backtick string content.  If no such envelope exists, the
    legacy largest-well-formed-block rule is used, followed by raw content.
    """

    normalized = normalize_line_endings(content)
    lines = normalized.splitlines()
    delimiter_lines = [
        index for index, line in enumerate(lines) if line.strip().startswith("```")
    ]
    if (
        len(delimiter_lines) >= 2
        and lines[delimiter_lines[-1]].strip() == "```"
    ):
        first = delimiter_lines[0]
        last = delimiter_lines[-1]
        return ExtractionResult(
            code="\n".join(lines[first + 1 : last]),
            method="outer_fenced_envelope",
            fence_count=len(delimiter_lines),
            ambiguous_fence=False,
            malformed_fence=False,
        )

    matches = list(FENCED_BLOCK.finditer(normalized))
    opening_count = len(OPEN_FENCE.findall(normalized))
    if matches:
        largest = max(matches, key=lambda match: len(match.group(1)))
        return ExtractionResult(
            code=largest.group(1),
            method="largest_fenced_block",
            fence_count=len(matches),
            ambiguous_fence=len(matches) > 1,
            malformed_fence=opening_count > len(matches) * 2,
        )
    return ExtractionResult(
        code=normalized,
        method="raw_content",
        fence_count=0,
        ambiguous_fence=False,
        malformed_fence=opening_count > 0,
    )


def normalized_nonblank_source_lines(text: str) -> list[tuple[int, str]]:
    result: list[tuple[int, str]] = []
    for line_number, line in enumerate(normalize_line_endings(text).split("\n"), start=1):
        value = line.strip()
        if value:
            result.append((line_number, value))
    return result
