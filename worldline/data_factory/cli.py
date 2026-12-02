"""The data-production CLI, separate from evaluation and trainer commands."""

import json
from pathlib import Path


def add_commands(commands):
    factory = commands.add_parser("factory", help="Generate versioned tasks and collect source-bound training data")
    steps = factory.add_subparsers(dest="factory_command", required=True)
    steps.add_parser("generators", help="List task generators without importing simulator or trainer libraries")
    for name in ("plan", "build", "run"):
        step = steps.add_parser(name)
        step.add_argument("recipe", type=Path)
        if name == "run":
            step.add_argument("--resume", action="store_true")
            step.add_argument("--dry-run", action="store_true")
    status = steps.add_parser("status")
    status.add_argument("output_dir", type=Path)


def dispatch(args, parser):
    try:
        if args.factory_command == "generators":
            from worldline.data_factory.generators import task_generators

            result = [
                {
                    "name": plugin.name,
                    "domain": plugin.domain,
                    "version": plugin.version,
                    "source_kinds": plugin.source_kinds,
                }
                for plugin in task_generators().values()
            ]
        elif args.factory_command == "plan":
            from worldline.data_factory.recipe import load_recipe

            result = {**load_recipe(args.recipe).plan, "status": "planned"}
        else:
            from worldline.data_factory.pipeline import build_tasks, factory_status, run_factory

            if args.factory_command == "build":
                result = build_tasks(args.recipe)
            elif args.factory_command == "status":
                result = factory_status(args.output_dir)
            else:
                result = run_factory(args.recipe, resume=args.resume, dry_run=args.dry_run)
    except (ValueError, TypeError, OSError, KeyError, ImportError, RuntimeError) as error:
        parser.error("\n".join([str(error), *getattr(error, "__notes__", [])]))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if isinstance(result, dict) and result.get("status") in {"failed", "incomplete", "not-provisioned"} else 0
