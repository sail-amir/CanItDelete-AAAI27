#!/usr/bin/env python3
"""Remove external-review provenance from the packaged frozen taxonomy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAXONOMY = (
    PROJECT_ROOT / "data" / "guard_and_go_subtypes" / "final_taxonomy.json"
)
REMOVED_FIELD = "external_review"


def read_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"taxonomy root must be an object: {path}")
    return value


def category_snapshot(taxonomy: dict[str, Any]) -> str:
    categories = taxonomy.get("categories")
    if not isinstance(categories, list) or len(categories) != 10:
        raise ValueError("expected exactly ten taxonomy categories")
    return json.dumps(categories, ensure_ascii=False, sort_keys=True)


def sanitize(path: Path) -> int:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"taxonomy does not exist: {path}")

    taxonomy = read_json_object(path)
    if taxonomy.get("frozen") is not True:
        raise ValueError("taxonomy is not marked frozen")
    before_categories = category_snapshot(taxonomy)

    provenance = taxonomy.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("taxonomy.provenance must be an object")
    if REMOVED_FIELD not in provenance:
        raise ValueError(f"taxonomy.provenance has no {REMOVED_FIELD!r} field")
    del provenance[REMOVED_FIELD]

    temporary = path.with_name(f".{path.name}.sanitizing.tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(taxonomy, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

        sanitized = read_json_object(temporary)
        if sanitized.get("frozen") is not True:
            raise ValueError("sanitized taxonomy lost its frozen marker")
        sanitized_provenance = sanitized.get("provenance")
        if not isinstance(sanitized_provenance, dict):
            raise ValueError("sanitized taxonomy lost its provenance object")
        if REMOVED_FIELD in sanitized_provenance:
            raise ValueError(f"sanitized taxonomy still contains {REMOVED_FIELD}")
        if category_snapshot(sanitized) != before_categories:
            raise ValueError("taxonomy categories changed during sanitization")
        os.replace(temporary, path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    return len(taxonomy["categories"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=DEFAULT_TAXONOMY,
        help=f"Taxonomy JSON to sanitize. Defaults to {DEFAULT_TAXONOMY}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    category_count = sanitize(args.taxonomy)
    print(f"Sanitized taxonomy: {args.taxonomy.resolve()}")
    print(f"Removed field: provenance.{REMOVED_FIELD}")
    print(f"Frozen categories preserved: {category_count}")


if __name__ == "__main__":
    main()
