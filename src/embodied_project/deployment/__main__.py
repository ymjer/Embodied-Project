"""Verify the published solution or repeat its native and camera-perturbed evaluations."""
import argparse
import json
from pathlib import Path

from embodied_project.workspace import PROJECT_ROOT
from embodied_project.artifacts import manifest
from embodied_project.deployment.reports import CONDITIONS, publish, verify
from embodied_project.experiments.runs import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    tasks = tuple(manifest(PROJECT_ROOT)["tasks"])
    publication = sub.add_parser("publish", help="Run and publish both recorded 50-seed conditions")
    publication.add_argument("--task", choices=tasks, required=True)
    publication.add_argument("--workers", type=int, default=1)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--task", choices=tasks, required=True)
    evaluate.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    evaluate.add_argument("--seed", type=int, action="append", help="Override the published 50 seeds")
    evaluate.add_argument("--workers", type=int, default=1)
    evaluate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluate.add_argument("--output", type=Path, help="New report directory")
    args = parser.parse_args()
    if args.command == "verify":
        verify(PROJECT_ROOT)
        return
    if args.command == "publish":
        publish(PROJECT_ROOT, args.task, args.workers)
        return
    from embodied_project.evaluation.runner import run_suite
    from embodied_project.policy import policies

    name = read_json(PROJECT_ROOT / "outputs/evaluation/index.json")[args.task][args.condition]["directory"]
    path = PROJECT_ROOT / "outputs/evaluation" / name / "run.json"
    config = json.loads(path.read_bytes())["config"]
    job = config["jobs"][0]
    if "device" in policies(PROJECT_ROOT)[job["controller"]].schema:
        job["parameters"]["device"] = args.device
    if args.seed:
        job["seeds"] = args.seed
    result = run_suite(config, output_dir=args.output, workers=args.workers, title=f"{args.task} · {args.condition}")
    if json.loads((result / "summary.json").read_bytes())["errors"]:
        raise SystemExit(f"Evaluation failed. See {result}")
    print(result)


if __name__ == "__main__":
    main()
