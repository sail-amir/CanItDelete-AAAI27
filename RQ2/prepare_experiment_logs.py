#!/usr/bin/env python3
"""Download only the experiment-log files required by the RQ2 pipeline."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "failure_matrix_config.json"
DEFAULT_FILTERED = PACKAGE_ROOT / "data" / "SWE-bench_Verified.filtered.jsonl"
S3_BUCKET = "swe-bench-submissions"
DEFAULT_WORKERS = 5
EXPECTED_MODELS = 5
EXPECTED_TASKS = 80
REQUIRED_FILES = ("report.json", "patch.diff")
PRINT_LOCK = threading.Lock()

# These two files were unavailable in the source evaluation data used by the
# paper. Keeping them absent reproduces one missing/invalid report in Section 2.1.
INTENTIONALLY_OMITTED = {
    ("opus-4_5", "sphinx-doc__sphinx-9229", "report.json"),
    ("opus-4_5", "sphinx-doc__sphinx-9229", "patch.diff"),
}


@dataclass(frozen=True)
class ModelJob:
    model_name: str
    configured_root: str
    local_logs_dir: Path
    s3_logs_prefix: str


def read_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def read_instance_ids(path: Path) -> list[str]:
    instance_ids: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}: {error}") from error
            instance_id = record.get("instance_id") if isinstance(record, dict) else None
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(f"line {line_number}: instance_id is required")
            if instance_id in seen:
                raise ValueError(f"line {line_number}: duplicate instance_id {instance_id}")
            seen.add(instance_id)
            instance_ids.append(instance_id)
    if len(instance_ids) != EXPECTED_TASKS:
        raise ValueError(
            f"expected {EXPECTED_TASKS} filtered tasks, found {len(instance_ids)}"
        )
    return instance_ids


def normalize_model_root(root_path: str, layout: str, model_name: str) -> ModelJob:
    normalized = root_path.replace("\\", "/").rstrip("/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{model_name}: model root must be package-relative")
    if len(path.parts) < 4 or path.parts[:2] != ("experiments", "evaluation"):
        raise ValueError(
            f"{model_name}: expected experiments/evaluation/... root, got {root_path}"
        )
    if layout != "logs":
        raise ValueError(f"{model_name}: expected logs layout, got {layout!r}")

    # The public bucket omits the leading local experiments/evaluation parts.
    submission = PurePosixPath(*path.parts[2:]).as_posix()
    configured_root = PurePosixPath(*path.parts).as_posix()
    local_logs = PACKAGE_ROOT / Path(*path.parts) / layout
    return ModelJob(
        model_name=model_name,
        configured_root=configured_root,
        local_logs_dir=local_logs,
        s3_logs_prefix=f"{submission}/{layout}/",
    )


def read_jobs(config_path: Path) -> list[ModelJob]:
    config = read_json_object(config_path)
    models = config.get("models")
    if not isinstance(models, list):
        raise ValueError("config.models must be a list")

    jobs: list[ModelJob] = []
    names: set[str] = set()
    roots: set[str] = set()
    for index, model in enumerate(models, start=1):
        if not isinstance(model, dict):
            raise ValueError(f"models[{index}] must be an object")
        model_name = model.get("model_name")
        root_path = model.get("root_path")
        layout = model.get("layout", "logs")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError(f"models[{index}].model_name is required")
        if not isinstance(root_path, str) or not root_path:
            raise ValueError(f"models[{index}].root_path is required")
        if model_name in names:
            raise ValueError(f"duplicate model name: {model_name}")
        job = normalize_model_root(root_path, layout, model_name)
        if job.configured_root in roots:
            raise ValueError(f"duplicate model root: {root_path}")
        names.add(model_name)
        roots.add(job.configured_root)
        jobs.append(job)
    if len(jobs) != EXPECTED_MODELS:
        raise ValueError(f"expected {EXPECTED_MODELS} models, found {len(jobs)}")
    return jobs


def desired_pairs(job: ModelJob, instance_ids: list[str]) -> set[tuple[str, str]]:
    return {
        (instance_id, filename)
        for instance_id in instance_ids
        for filename in REQUIRED_FILES
        if (job.model_name, instance_id, filename) not in INTENTIONALLY_OMITTED
    }


def existing_pairs(job: ModelJob, wanted: set[tuple[str, str]]) -> set[tuple[str, str]]:
    return {
        pair
        for pair in wanted
        if (job.local_logs_dir / pair[0] / pair[1]).is_file()
    }


def assert_omitted_absent(job: ModelJob) -> None:
    unexpected = []
    for model_name, instance_id, filename in INTENTIONALLY_OMITTED:
        if model_name != job.model_name:
            continue
        path = job.local_logs_dir / instance_id / filename
        if path.exists():
            unexpected.append(path)
    if unexpected:
        paths = "\n".join(f"  - {path}" for path in unexpected)
        raise ValueError(
            "files intentionally absent from the paper input are present:\n" + paths
        )


def make_unsigned_s3_client() -> Any:
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def list_required_keys(
    client: Any, job: ModelJob, wanted: set[tuple[str, str]]
) -> dict[tuple[str, str], str]:
    keys: dict[tuple[str, str], str] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=job.s3_logs_prefix):
        for item in page.get("Contents", []):
            key = item.get("Key")
            if not isinstance(key, str) or not key.startswith(job.s3_logs_prefix):
                continue
            relative = PurePosixPath(key[len(job.s3_logs_prefix) :])
            if len(relative.parts) != 2:
                continue
            pair = (relative.parts[0], relative.parts[1])
            if pair in wanted:
                keys[pair] = key
    return keys


def download_model(
    job: ModelJob, instance_ids: list[str], overwrite: bool
) -> tuple[str, int, int]:
    assert_omitted_absent(job)
    wanted = desired_pairs(job, instance_ids)
    present = existing_pairs(job, wanted)
    if not overwrite and present == wanted:
        with PRINT_LOCK:
            print(f"[{job.model_name}] Already complete: {len(wanted)} files")
        return job.model_name, 0, len(wanted)

    client = make_unsigned_s3_client()
    with PRINT_LOCK:
        print(f"[{job.model_name}] Listing {job.s3_logs_prefix}", flush=True)
    keys = list_required_keys(client, job, wanted)
    missing_from_bucket = sorted(wanted - set(keys))
    if missing_from_bucket:
        sample = ", ".join(f"{task}/{name}" for task, name in missing_from_bucket[:10])
        raise FileNotFoundError(
            f"{job.model_name}: {len(missing_from_bucket)} required files are absent "
            f"from the public bucket: {sample}"
        )

    downloaded = 0
    for pair in sorted(wanted):
        destination = job.local_logs_dir / pair[0] / pair[1]
        if destination.is_file() and not overwrite:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(S3_BUCKET, keys[pair], str(destination))
        downloaded += 1
        with PRINT_LOCK:
            print(f"[{job.model_name}] Downloaded {pair[0]}/{pair[1]}", flush=True)

    complete = existing_pairs(job, wanted)
    if complete != wanted:
        raise RuntimeError(
            f"{job.model_name}: local verification found {len(complete)}/{len(wanted)} files"
        )
    return job.model_name, downloaded, len(complete)


def verify_existing(jobs: list[ModelJob], instance_ids: list[str]) -> None:
    total = 0
    for job in jobs:
        assert_omitted_absent(job)
        wanted = desired_pairs(job, instance_ids)
        present = existing_pairs(job, wanted)
        if present != wanted:
            raise FileNotFoundError(
                f"{job.model_name}: found {len(present)}/{len(wanted)} required files"
            )
        print(f"[{job.model_name}] Verified {len(present)} files")
        total += len(present)
    print(f"Verified experiment files: {total}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--filtered", type=Path, default=DEFAULT_FILTERED)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and show the five selective downloads without network access.",
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify an existing 798-file subset without network access.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.dry_run and args.verify_existing:
        raise ValueError("--dry-run and --verify-existing are mutually exclusive")

    jobs = read_jobs(args.config.resolve())
    instance_ids = read_instance_ids(args.filtered.resolve())
    print(f"Configured models: {len(jobs)}")
    print(f"Filtered tasks: {len(instance_ids)}")
    print(f"Parallel workers: {args.workers}")
    print("Required files per available task-model pair: report.json, patch.diff")
    print(f"Intentionally omitted files: {len(INTENTIONALLY_OMITTED)}")

    if args.dry_run:
        for job in jobs:
            print(
                f"[{job.model_name}] {job.s3_logs_prefix} -> "
                f"{job.local_logs_dir} ({len(desired_pairs(job, instance_ids))} files)"
            )
        return
    if args.verify_existing:
        verify_existing(jobs, instance_ids)
        return

    failures: list[str] = []
    total_downloaded = 0
    total_present = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_model, job, instance_ids, args.overwrite): job
            for job in jobs
        }
        for future in as_completed(futures):
            job = futures[future]
            try:
                model_name, downloaded, present = future.result()
            except Exception as error:
                failures.append(f"{job.model_name}: {error}")
                continue
            total_downloaded += downloaded
            total_present += present
            print(
                f"[{model_name}] Complete: {present} files "
                f"({downloaded} downloaded this run)"
            )

    if failures:
        details = "\n".join(f"  - {failure}" for failure in failures)
        raise SystemExit(f"One or more selective downloads failed:\n{details}")
    print(f"Experiment files ready: {total_present}")
    print(f"Files downloaded this run: {total_downloaded}")


if __name__ == "__main__":
    main()
