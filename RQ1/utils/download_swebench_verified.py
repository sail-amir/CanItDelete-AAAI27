#!/usr/bin/env python3
"""Download SWE-bench Verified from Hugging Face as JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, IterableDataset, IterableDatasetDict, load_dataset


DATASET_ID = "princeton-nlp/SWE-bench_Verified"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data"


def json_default(value: Any) -> Any:
    """Convert non-standard values into JSON-serializable objects."""
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def benchmark_name(dataset_id: str) -> str:
    """Return the benchmark name from a Hugging Face dataset ID."""
    return dataset_id.rstrip("/").split("/")[-1]


def write_rows(dataset: Dataset | IterableDataset, output_file: Any) -> None:
    """Write dataset rows to an open JSONL file."""
    for row in dataset:
        output_file.write(json.dumps(row, ensure_ascii=False, default=json_default) + "\n")


def write_jsonl(
    loaded_dataset: Dataset | DatasetDict | IterableDataset | IterableDatasetDict,
    output_path: Path,
) -> Path:
    """Write a Hugging Face dataset to a JSONL file."""
    with output_path.open("w", encoding="utf-8") as output_file:
        if isinstance(loaded_dataset, (DatasetDict, IterableDatasetDict)):
            for split_dataset in loaded_dataset.values():
                write_rows(split_dataset, output_file)
        else:
            write_rows(loaded_dataset, output_file)
    return output_path


def download_dataset(output_dir: Path, dataset_id: str, output_filename: str | None) -> Path:
    """Download the dataset and write it to JSONL."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded_dataset = load_dataset(dataset_id)
    filename = output_filename or f"{benchmark_name(dataset_id)}.jsonl"
    return write_jsonl(loaded_dataset, output_dir / filename)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download SWE-bench Verified to JSONL files under the project data directory."
    )
    parser.add_argument(
        "--dataset-id",
        default=DATASET_ID,
        help=f"Hugging Face dataset ID to download. Defaults to {DATASET_ID}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for JSONL files. Defaults to {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--output-filename",
        help="JSONL filename to write. Defaults to the benchmark name, such as SWE-bench_Verified.jsonl.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = download_dataset(args.output_dir, args.dataset_id, args.output_filename)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
