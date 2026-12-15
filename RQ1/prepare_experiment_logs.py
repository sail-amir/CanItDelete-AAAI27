#!/usr/bin/env python3
"""Clone SWE-bench experiments and download all model logs listed in the config."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "failure_matrix_config.json"
DEFAULT_EXPERIMENTS_DIR = PACKAGE_ROOT / "experiments"
DEFAULT_REPOSITORY = "https://github.com/swe-bench/experiments"
DEFAULT_WORKERS = 5
PRINT_LOCK = threading.Lock()


@dataclass(frozen=True)
class DownloadJob:
    model_name: str
    configured_path: str
    submission_path: str


def read_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"config root must be an object: {path}")
    return value


def normalize_submission_path(root_path: str, model_name: str) -> str:
    normalized = root_path.replace("\\", "/").rstrip("/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{model_name}: root_path must be package-relative: {root_path}")
    if len(path.parts) < 3 or path.parts[0] != "experiments":
        raise ValueError(
            f"{model_name}: root_path must start with experiments/: {root_path}"
        )
    submission = PurePosixPath(*path.parts[1:]).as_posix()
    if not submission.startswith("evaluation/"):
        raise ValueError(
            f"{model_name}: expected an experiments/evaluation path: {root_path}"
        )
    return submission


def read_jobs(config_path: Path) -> list[DownloadJob]:
    config = read_json_object(config_path)
    models = config.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("config.models must be a non-empty list")

    jobs: list[DownloadJob] = []
    seen_names: set[str] = set()
    seen_paths: set[str] = set()
    for index, model in enumerate(models, start=1):
        if not isinstance(model, dict):
            raise ValueError(f"models[{index}] must be an object")
        model_name = model.get("model_name")
        root_path = model.get("root_path")
        layout = model.get("layout", "logs")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError(f"models[{index}].model_name must be a non-empty string")
        if not isinstance(root_path, str) or not root_path:
            raise ValueError(f"models[{index}].root_path must be a non-empty string")
        if layout != "logs":
            raise ValueError(
                f"{model_name}: this pre-runner supports the logs layout, got {layout!r}"
            )
        if model_name in seen_names:
            raise ValueError(f"duplicate model_name in config: {model_name}")

        submission_path = normalize_submission_path(root_path, model_name)
        if submission_path in seen_paths:
            raise ValueError(f"duplicate model root_path in config: {root_path}")
        seen_names.add(model_name)
        seen_paths.add(submission_path)
        jobs.append(DownloadJob(model_name, root_path, submission_path))
    return jobs


def command_text(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def ensure_clone(experiments_dir: Path, repository: str, dry_run: bool) -> None:
    clone_command = ["git", "clone", "--depth", "1", repository, str(experiments_dir)]
    if experiments_dir.exists():
        if not (experiments_dir / ".git").is_dir():
            raise ValueError(
                f"destination exists but is not a Git clone: {experiments_dir}"
            )
        print(f"Using existing experiments clone: {experiments_dir}")
        return

    if dry_run:
        print(f"Would clone: {command_text(clone_command)}")
        return

    experiments_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning: {command_text(clone_command)}")
    subprocess.run(clone_command, check=True)


def download_command(experiments_dir: Path, job: DownloadJob) -> list[str]:
    downloader = experiments_dir / "analysis" / "download_logs.py"
    return [
        sys.executable,
        str(downloader),
        job.submission_path,
        "--only_logs",
        "--skip_existing",
    ]


def run_download(experiments_dir: Path, job: DownloadJob) -> tuple[str, int]:
    command = download_command(experiments_dir, job)
    with PRINT_LOCK:
        print(f"[{job.model_name}] Starting: {command_text(command)}", flush=True)

    process = subprocess.Popen(
        command,
        cwd=experiments_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        with PRINT_LOCK:
            print(f"[{job.model_name}] {line}", end="", flush=True)
    return job.model_name, process.wait()


def validate_clone(experiments_dir: Path, jobs: list[DownloadJob]) -> None:
    downloader = experiments_dir / "analysis" / "download_logs.py"
    if not downloader.is_file():
        raise FileNotFoundError(f"upstream downloader not found: {downloader}")
    for job in jobs:
        submission_dir = experiments_dir / Path(job.submission_path)
        if not submission_dir.is_dir():
            raise FileNotFoundError(
                f"configured submission is absent from the clone: {submission_dir}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Model configuration. Defaults to {DEFAULT_CONFIG}.",
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=DEFAULT_EXPERIMENTS_DIR,
        help=f"Clone destination. Defaults to {DEFAULT_EXPERIMENTS_DIR}.",
    )
    parser.add_argument(
        "--repository",
        default=DEFAULT_REPOSITORY,
        help=f"Git repository URL. Defaults to {DEFAULT_REPOSITORY}.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Concurrent downloads. Defaults to {DEFAULT_WORKERS}.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the config and print commands without cloning or downloading.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    config_path = args.config.resolve()
    experiments_dir = args.experiments_dir.resolve()
    jobs = read_jobs(config_path)
    print(f"Configured model downloads: {len(jobs)}")
    print(f"Parallel workers: {args.workers}")
    ensure_clone(experiments_dir, args.repository, args.dry_run)

    if args.dry_run:
        for job in jobs:
            print(f"[{job.model_name}] {command_text(download_command(experiments_dir, job))}")
        return

    validate_clone(experiments_dir, jobs)
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_download, experiments_dir, job): job for job in jobs
        }
        for future in as_completed(futures):
            job = futures[future]
            try:
                model_name, return_code = future.result()
            except Exception as error:
                failures.append(f"{job.model_name}: {error}")
                continue
            if return_code == 0:
                print(f"[{model_name}] Completed successfully", flush=True)
            else:
                failures.append(f"{model_name}: downloader exited {return_code}")

    if failures:
        details = "\n".join(f"  - {failure}" for failure in failures)
        raise SystemExit(f"One or more downloads failed:\n{details}")
    print("All configured model logs downloaded successfully.")


if __name__ == "__main__":
    main()
