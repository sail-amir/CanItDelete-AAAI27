"""Export prompts or score model responses from the repository root."""

import argparse
import json
from pathlib import Path

from .dataset import MODES, PANELS, prompts


def main():
    parser = argparse.ArgumentParser(prog="python -m canitdelete")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("prompts", help="Export model inputs as JSONL")
    export.add_argument("--mode", choices=MODES, default="vanilla")
    export.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("evaluate", help="Score one response per task")
    run.add_argument("--predictions", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--allow-partial", action="store_true", help="Allow a subset for testing")
    run.add_argument("--workers", type=int, default=1, help="Number of scoring processes")
    for command in (export, run):
        command.add_argument("--panel", choices=PANELS, default="full")
    args = parser.parse_args()
    try:
        if args.command == "prompts":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                for row in prompts(args.mode, args.panel):
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Wrote {PANELS[args.panel]} {args.mode} prompts to {args.output}")
            return
        if args.workers < 1:
            parser.error("--workers must be positive")
        from .evaluate import evaluate

        summary = evaluate(args.predictions, args.output_dir, args.panel,
                           args.allow_partial, args.workers)
        label = "Partial run" if summary["partial"] else args.panel.capitalize() + " panel"
        print(f"{label} | {summary['successes']}/{summary['scored']} successful "
              f"({summary['success_rate']:.1%})")
        print(f"Results written to {args.output_dir}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
