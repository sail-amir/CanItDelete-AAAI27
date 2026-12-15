"""Phase 1 v3 dialect fallbacks without modifying the frozen v2 parser."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import warnings
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import parsers as v2
from .extraction import normalize_line_endings
from .models import CommentSpan, ParseSnapshot


PYTHON2_SIGNAL = re.compile(
    r"(?:"
    r"\b0[0-7]+[lL]?\b|"
    r"\b(?:0[xX][0-9a-fA-F]+|\d+)[lL]\b|"
    r"^\s*print(?:\s+|>>)|"
    r"^\s*except\s+[^:\n]+,\s*[^:\n]+:|"
    r"<>|"
    r"`[^`\n]+`"
    r")",
    re.MULTILINE,
)


def _append_detail(original: str | None, extra: str) -> str:
    return "; ".join(part for part in (original, extra) if part)


def _is_docstring_statement(node: ast.stmt) -> bool:
    """Return whether a statement is a recognized Python docstring."""

    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


DOCUMENTATION_NAME = re.compile(
    r"(?:^|_)doc(?:s|string)?(?:_|$)",
    re.IGNORECASE,
)


def _documentation_target_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [
            name
            for element in node.elts
            for name in _documentation_target_names(element)
        ]
    return []


class _DocumentationStringNormalizer(ast.NodeTransformer):
    """Normalize whitespace only inside explicitly named documentation values."""

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            return ast.copy_location(
                ast.Constant(value=" ".join(node.value.split()), kind=node.kind),
                node,
            )
        return node


class _PythonExecutableAstNormalizer(ast.NodeTransformer):
    """Remove non-executable metadata from Python AST equivalence checks.

    ``ast.dump(..., include_attributes=False)`` still serializes
    ``TypeIgnore.lineno`` because CPython exposes it as a field rather than a
    location attribute. Blank-line-only edits can therefore change the digest.
    Docstrings are also string constants in the AST even though Phase 1 treats
    documentation changes separately from executable behavior.
    """

    @staticmethod
    def _without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        if body and _is_docstring_statement(body[0]):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.AST | None:
        if _is_docstring_statement(node):
            return None
        return self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        self.generic_visit(node)
        names = [
            name
            for target in node.targets
            for name in _documentation_target_names(target)
        ]
        if any(DOCUMENTATION_NAME.search(name) for name in names):
            node.value = _DocumentationStringNormalizer().visit(node.value)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        self.generic_visit(node)
        names = _documentation_target_names(node.target)
        if node.value is not None and any(
            DOCUMENTATION_NAME.search(name) for name in names
        ):
            node.value = _DocumentationStringNormalizer().visit(node.value)
        return node

    def visit_TypeIgnore(self, node: ast.TypeIgnore) -> ast.AST:
        return ast.TypeIgnore(lineno=0, tag=node.tag)


def _python_executable_digest(source: str) -> str:
    """Hash executable Python structure without docstrings or line metadata."""

    normalized = normalize_line_endings(source)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        parsed = ast.parse(normalized, type_comments=True)
    executable = _PythonExecutableAstNormalizer().visit(parsed)
    native_dump = ast.dump(
        executable,
        annotate_fields=True,
        include_attributes=False,
    )
    return hashlib.sha256(native_dump.encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def _babel_metadata() -> dict[str, str]:
    root = Path(__file__).resolve().parent / "js_flow_parser"
    package = root / "node_modules" / "@babel" / "parser" / "package.json"
    version = "unavailable"
    if package.is_file():
        version = str(json.loads(package.read_text(encoding="utf-8"))["version"])
    try:
        completed = subprocess.run(
            ["node", "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        node_version = completed.stdout.strip() or "unavailable"
    except (OSError, subprocess.SubprocessError):
        node_version = "unavailable"
    return {"parser": version, "node": node_version}


@lru_cache(maxsize=None)
def parser_registry() -> dict[str, dict[str, str]]:
    registry = {language: dict(values) for language, values in v2.parser_registry().items()}
    babel = _babel_metadata()
    registry["javascript"].update(
        {
            "flow_fallback": f"@babel/parser-{babel['parser']}",
            "flow_runtime": babel["node"],
        }
    )
    registry["python"].update(
        {
            "legacy_fallback": "stdlib-lib2to3-python2-grammar",
            "legacy_runtime": f"python-{sys.version_info.major}.{sys.version_info.minor}",
            "executable_digest": "python-ast-normalized-v1",
        }
    )
    return registry


def _flow_snapshot(source: str, file_path: str) -> ParseSnapshot | None:
    helper = Path(__file__).resolve().parent / "js_flow_parser" / "parse_flow.js"
    if not helper.is_file():
        return None
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    try:
        completed = subprocess.run(
            ["node", str(helper)],
            input=normalize_line_endings(source),
            check=False,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        payload: dict[str, Any] = json.loads(completed.stdout)
    except (json.JSONDecodeError, TypeError):
        return None
    comments = tuple(
        CommentSpan(
            text=str(item["text"]),
            payload=str(item["payload"]),
            start_line=int(item["start_line"]),
            end_line=int(item["end_line"]),
            behavior_affecting=bool(v2.BEHAVIOR_DIRECTIVE.search(str(item["text"]))),
        )
        for item in payload.get("comments", [])
    )
    metadata = _babel_metadata()
    return ParseSnapshot(
        language="javascript",
        parser_name="babel-parser-flow",
        parser_version=(
            f"@babel/parser={payload.get('parser_version', metadata['parser'])};"
            f"node={metadata['node']}"
        ),
        parser_available=True,
        parse_success=True,
        has_error=False,
        structure_digest=str(payload["structure_digest"]),
        native_ast_digest=None,
        comparison_tokens=tuple(str(token) for token in payload.get("tokens", [])),
        comments=comments,
        dialect="flow-javascript",
        detail=f"phase1_v3_flow_fallback:{Path(file_path).suffix.lower() or '.js'}",
    )


@lru_cache(maxsize=1)
def _python2_tool():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from lib2to3.refactor import RefactoringTool

    return RefactoringTool([])


def _python2_digest(tree: Any) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from lib2to3.pgen2 import token

    ignored_values = {token.ENDMARKER, token.INDENT, token.DEDENT, token.NEWLINE}
    digest = hashlib.sha256()

    def visit(node: Any) -> None:
        children = getattr(node, "children", None)
        if children is not None:
            digest.update(f"(node:{node.type}".encode("utf-8"))
            for child in children:
                visit(child)
            digest.update(b")")
            return
        value = "" if node.type in ignored_values else str(node.value)
        digest.update(f"(leaf:{node.type}:{value})".encode("utf-8"))

    visit(tree)
    return digest.hexdigest()


def _python2_snapshot(source: str, base: ParseSnapshot) -> ParseSnapshot | None:
    if not PYTHON2_SIGNAL.search(source):
        return None
    normalized = normalize_line_endings(source)
    parse_input = normalized if normalized.endswith("\n") else normalized + "\n"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            tree = _python2_tool().refactor_string(parse_input, "phase1_v3_input.py")
    except Exception:
        return None
    if tree is None:
        return None
    digest = _python2_digest(tree)
    return ParseSnapshot(
        language="python",
        parser_name="lib2to3-python2",
        parser_version=(
            f"stdlib-lib2to3;runtime=python-{sys.version_info.major}."
            f"{sys.version_info.minor}.{sys.version_info.micro}"
        ),
        parser_available=True,
        parse_success=True,
        has_error=False,
        structure_digest=digest,
        native_ast_digest=digest,
        comparison_tokens=base.comparison_tokens,
        comments=base.comments,
        dialect="python2",
        detail="phase1_v3_legacy_python2_fallback",
    )


def parse_source(language: str, source: str, file_path: str) -> ParseSnapshot:
    """Use v2 first, then narrowly scoped Flow and Python 2 fallbacks."""

    base = v2.parse_source(language, source, file_path)
    normalized_language = language.lower()
    if base.parse_success:
        if normalized_language == "python":
            return replace(
                base,
                parser_version=(
                    f"{base.parser_version};digest=python-ast-normalized-v1"
                ),
                native_ast_digest=_python_executable_digest(source),
                detail=_append_detail(
                    base.detail,
                    "phase1_v3_python_executable_ast_normalized",
                ),
            )
        return base
    if normalized_language == "javascript":
        fallback = _flow_snapshot(source, file_path)
        if fallback is not None:
            return fallback
        return replace(
            base,
            detail=_append_detail(base.detail, "phase1_v3_flow_fallback_failed"),
        )
    if normalized_language == "python":
        fallback = _python2_snapshot(source, base)
        if fallback is not None:
            return fallback
        return replace(
            base,
            detail=_append_detail(base.detail, "phase1_v3_python2_fallback_not_applicable"),
        )
    return base


executable_structure_equal = v2.executable_structure_equal
