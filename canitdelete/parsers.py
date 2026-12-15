"""Frozen Python/JavaScript parser, CST, token, and comment utilities."""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import io
import re
import token as token_constants
import tokenize
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from tree_sitter import Language, Node, Parser

import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript

from .extraction import normalize_line_endings
from .models import CommentSpan, ParseSnapshot


BEHAVIOR_DIRECTIVE = re.compile(
    r"(?:"
    r"#\s*(?:type\s*:\s*ignore|noqa\b|pragma\b|coverage\b|coding\s*[:=]|"
    r"pyright\b|mypy\b|ruff\b|fmt\s*:)|"
    r"(?:eslint|istanbul|webpack|@ts-ignore|@ts-expect-error|sourceMappingURL|"
    r"prettier-ignore|@flow)\b"
    r")",
    re.IGNORECASE,
)

COMMENT_TARGET_INSTRUCTION = re.compile(
    r"\b(?:comment(?:ed|s)?|documentation|docstring|pragma|directive|"
    r"type\s*ignore|noqa|eslint|coverage)\b",
    re.IGNORECASE,
)


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


@lru_cache(maxsize=None)
def parser_registry() -> dict[str, dict[str, str]]:
    return {
        "python": {
            "parser": "python-ast+tree-sitter-python",
            "tree_sitter": _package_version("tree-sitter"),
            "grammar": _package_version("tree-sitter-python"),
            "native": f"python-{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
        },
        "javascript": {
            "parser": "tree-sitter-javascript+typescript/tsx-fallback",
            "tree_sitter": _package_version("tree-sitter"),
            "grammar": _package_version("tree-sitter-javascript"),
            "fallback_grammar": _package_version("tree-sitter-typescript"),
            "native": "none",
        },
    }


@lru_cache(maxsize=None)
def _parser_for(language: str) -> tuple[Parser, Language]:
    if language == "python":
        grammar = Language(tree_sitter_python.language())
    elif language == "javascript":
        grammar = Language(tree_sitter_javascript.language())
    elif language == "typescript":
        grammar = Language(tree_sitter_typescript.language_typescript())
    elif language == "tsx":
        grammar = Language(tree_sitter_typescript.language_tsx())
    else:
        raise KeyError(language)
    return Parser(grammar), grammar


def _walk(node: Node) -> Iterable[Node]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _tree_digest(root: Node, source: bytes) -> str:
    digest = hashlib.sha256()

    def visit(node: Node) -> None:
        if node.type == "comment":
            return
        digest.update(b"(")
        digest.update(node.type.encode("utf-8"))
        if not node.children:
            digest.update(b":")
            digest.update(source[node.start_byte : node.end_byte])
        for child in node.children:
            visit(child)
        digest.update(b")")

    visit(root)
    return digest.hexdigest()


def _tree_leaf_tokens(root: Node, source: bytes) -> tuple[str, ...]:
    values: list[str] = []
    for node in _walk(root):
        if node.type == "comment" or node.children:
            continue
        raw = source[node.start_byte : node.end_byte]
        if not raw or raw.isspace():
            continue
        values.append(f"{node.type}:{raw.decode('utf-8', errors='replace')}")
    return tuple(values)


def _python_tokens(source: str) -> tuple[str, ...]:
    ignored = {
        token_constants.ENDMARKER,
        token_constants.INDENT,
        token_constants.DEDENT,
        token_constants.NEWLINE,
        token_constants.NL,
        token_constants.ENCODING,
        token_constants.COMMENT,
    }
    result: list[str] = []
    try:
        stream = tokenize.generate_tokens(io.StringIO(source).readline)
        for item in stream:
            if item.type in ignored:
                continue
            result.append(f"{tokenize.tok_name[item.type]}:{item.string}")
    except (
        tokenize.TokenError,
        IndentationError,
        SyntaxError,
        ValueError,
        TypeError,
        SystemError,
    ):
        return tuple(result)
    return tuple(result)


def _comment_payload(text: str, language: str) -> str:
    value = text.strip()
    if language == "python":
        return re.sub(r"^\s*#\s?", "", value)
    if value.startswith("//"):
        return re.sub(r"^\s*//\s?", "", value)
    if value.startswith("/*"):
        value = re.sub(r"^\s*/\*+", "", value)
        value = re.sub(r"\*+/\s*$", "", value)
        lines = [re.sub(r"^\s*\*\s?", "", line) for line in value.splitlines()]
        return "\n".join(lines).strip()
    return value


def _extract_comments(root: Node, source: bytes, language: str) -> tuple[CommentSpan, ...]:
    comments: list[CommentSpan] = []
    for node in _walk(root):
        if node.type != "comment":
            continue
        text = source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
        comments.append(
            CommentSpan(
                text=text,
                payload=_comment_payload(text, language),
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                behavior_affecting=bool(BEHAVIOR_DIRECTIVE.search(text)),
            )
        )
    comments.sort(key=lambda item: (item.start_line, item.end_line))
    return tuple(comments)


def group_adjacent_comments(comments: tuple[CommentSpan, ...]) -> tuple[CommentSpan, ...]:
    if not comments:
        return ()
    groups: list[CommentSpan] = []
    current = comments[0]
    for item in comments[1:]:
        if item.start_line <= current.end_line + 1:
            current = CommentSpan(
                text=current.text + "\n" + item.text,
                payload=current.payload + "\n" + item.payload,
                start_line=current.start_line,
                end_line=item.end_line,
                behavior_affecting=current.behavior_affecting or item.behavior_affecting,
            )
        else:
            groups.append(current)
            current = item
    groups.append(current)
    return tuple(groups)


def detect_javascript_dialect(file_path: str, source: str, root: Node | None) -> str:
    suffix = Path(file_path).suffix.lower()
    if suffix in {".tsx", ".ts"}:
        return "typescript-tsx" if suffix == ".tsx" else "typescript"
    if root is not None and any(node.type == "jsx_element" for node in _walk(root)):
        return "jsx"
    lines = normalize_line_endings(source).splitlines()
    max_length = max((len(line) for line in lines), default=0)
    average = sum(map(len, lines)) / max(1, len(lines))
    lowered = file_path.lower()
    if "bundle" in lowered or "min." in lowered or max_length >= 1000 or average >= 300:
        return "minified_or_bundled"
    if suffix == ".mjs":
        return "javascript_module"
    return "javascript"


def parse_source(language: str, source: str, file_path: str) -> ParseSnapshot:
    language = language.lower()
    normalized = normalize_line_endings(source)
    encoded = normalized.encode("utf-8")
    if language not in parser_registry():
        return ParseSnapshot(
            language=language,
            parser_name="unavailable",
            parser_version="unavailable",
            parser_available=False,
            parse_success=False,
            has_error=True,
            structure_digest=None,
            native_ast_digest=None,
            comparison_tokens=(),
            comments=(),
            dialect=language or "unknown",
            detail="unsupported_language",
        )

    parser, grammar = _parser_for(language)
    tree = parser.parse(encoded)
    root = tree.root_node
    selected_grammar = language
    if language == "javascript" and root.has_error:
        for fallback in ("tsx", "typescript"):
            fallback_parser, fallback_grammar = _parser_for(fallback)
            fallback_tree = fallback_parser.parse(encoded)
            if not fallback_tree.root_node.has_error:
                parser = fallback_parser
                grammar = fallback_grammar
                tree = fallback_tree
                root = fallback_tree.root_node
                selected_grammar = fallback
                break
    tree_has_error = bool(root.has_error)
    tree_digest = _tree_digest(root, encoded) if not tree_has_error else None
    native_digest: str | None = None
    native_error: str | None = None

    if language == "python":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                parsed = ast.parse(normalized, type_comments=True)
            native_dump = ast.dump(parsed, annotate_fields=True, include_attributes=False)
            native_digest = hashlib.sha256(native_dump.encode("utf-8")).hexdigest()
        except (SyntaxError, ValueError, TypeError) as error:
            native_error = f"{type(error).__name__}: {error}"
        tokens = _python_tokens(normalized)
        dialect = "python"
    else:
        tokens = _tree_leaf_tokens(root, encoded)
        dialect = detect_javascript_dialect(file_path, normalized, root)
        if selected_grammar != "javascript":
            dialect = f"{selected_grammar}_fallback_for_flow_like_javascript"

    parse_success = not tree_has_error and (language != "python" or native_digest is not None)
    versions = parser_registry()[language]
    grammar_version = (
        versions["grammar"]
        if selected_grammar == "javascript" or language == "python"
        else versions["fallback_grammar"]
    )
    version = (
        f"tree-sitter={versions['tree_sitter']};grammar={grammar_version};"
        f"abi={grammar.abi_version};semantic={grammar.semantic_version};native={versions['native']}"
    )
    detail_parts: list[str] = []
    if tree_has_error:
        detail_parts.append("tree_sitter_has_error")
    if native_error:
        detail_parts.append(native_error)

    return ParseSnapshot(
        language=language,
        parser_name=(
            versions["parser"]
            if selected_grammar == language
            else f"tree-sitter-{selected_grammar}-fallback"
        ),
        parser_version=version,
        parser_available=True,
        parse_success=parse_success,
        has_error=not parse_success,
        structure_digest=tree_digest,
        native_ast_digest=native_digest,
        comparison_tokens=tokens,
        comments=_extract_comments(root, encoded, language),
        dialect=dialect,
        detail="; ".join(detail_parts) or None,
    )


def executable_structure_equal(
    language: str,
    candidate: ParseSnapshot,
    canonical: ParseSnapshot,
) -> bool:
    if not candidate.parse_success or not canonical.parse_success:
        return False
    if language == "python":
        return bool(
            candidate.native_ast_digest
            and candidate.native_ast_digest == canonical.native_ast_digest
        )
    if candidate.parser_name != canonical.parser_name:
        return False
    return bool(
        candidate.structure_digest
        and candidate.structure_digest == canonical.structure_digest
    )


def instruction_explicitly_targets_comments(instruction: str) -> bool:
    return bool(COMMENT_TARGET_INSTRUCTION.search(instruction))


def normalized_comment_multiset(comments: tuple[CommentSpan, ...]) -> list[str]:
    return sorted(" ".join(item.payload.split()) for item in comments if item.payload.strip())


def behavior_directives(comments: tuple[CommentSpan, ...]) -> list[str]:
    return sorted(" ".join(item.payload.split()) for item in comments if item.behavior_affecting)


def comparison_tokens_for_fragment(language: str, source: str) -> tuple[str, ...]:
    """Tokenize a source fragment without requiring it to be a complete file."""

    language = language.lower()
    normalized = normalize_line_endings(source)
    if language == "python":
        return _python_tokens(normalized)
    if language == "javascript":
        parser, _grammar = _parser_for(language)
        encoded = normalized.encode("utf-8")
        return _tree_leaf_tokens(parser.parse(encoded).root_node, encoded)
    return tuple(part for part in re.split(r"\s+", normalized) if part)


def literal_false_spans(language: str, source: str) -> list[dict[str, object]]:
    """Return only parser-verified literal-false blocks from the frozen whitelist."""

    normalized = normalize_line_endings(source)
    lines = normalized.splitlines()
    spans: list[dict[str, object]] = []
    if language == "python":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(normalized, type_comments=True)
        except (SyntaxError, ValueError, TypeError):
            return []
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            test = node.test
            is_false = isinstance(test, ast.Constant) and (
                test.value is False
                or (isinstance(test.value, (int, float)) and test.value == 0)
            )
            if not is_false or not node.body:
                continue
            start = min(item.lineno for item in node.body)
            end = max(getattr(item, "end_lineno", item.lineno) for item in node.body)
            spans.append(
                {
                    "kind": "literal_false_if",
                    "start_line": start,
                    "end_line": end,
                    "text": "\n".join(lines[start - 1 : end]),
                }
            )
        return spans

    if language == "javascript":
        parser, _grammar = _parser_for(language)
        encoded = normalized.encode("utf-8")
        root = parser.parse(encoded).root_node
        for node in _walk(root):
            if node.type != "if_statement":
                continue
            condition = node.child_by_field_name("condition")
            consequence = node.child_by_field_name("consequence")
            if condition is None or consequence is None:
                continue
            condition_text = encoded[condition.start_byte : condition.end_byte].decode(
                "utf-8", errors="replace"
            )
            compact = re.sub(r"[\s()]", "", condition_text).lower()
            if compact not in {"false", "0"}:
                continue
            start = consequence.start_point[0] + 1
            end = consequence.end_point[0] + 1
            spans.append(
                {
                    "kind": "literal_false_if",
                    "start_line": start,
                    "end_line": end,
                    "text": encoded[
                        consequence.start_byte : consequence.end_byte
                    ].decode("utf-8", errors="replace"),
                }
            )
    return spans
