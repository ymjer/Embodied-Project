"""Collect paired simulator returns, fit the feedback policy, and evaluate on unopened seeds."""

import argparse
import itertools
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from filelock import FileLock

from embodied_project.artifacts import fingerprint, verify_files
from embodied_project.policy.tower_feedback import (
    CORRECTIONS,
    DECISIONS,
    FORMAT,
    HISTORY,
)
from embodied_project.evaluation.tower_policy import DOMAINS
from embodied_project.training.reinforcement.tower_feedback.sampling import collect_case, initialize
from embodied_project.workspace import PROJECT_ROOT, write_json

SPLITS = ("train", "validation", "evaluation")
DEFAULT_CONFIG = PROJECT_ROOT / "configs/training/tower-feedback.json"


def make_plan(config, smoke):
    cfg = dict(config)
    if smoke:
        cfg.update(train=[8_400_000, 6], validation=[8_410_000, 2], evaluation=[8_420_000, 2], epochs=2)
    ranges = []
    for split in SPLITS:
        start, size = cfg[split]
        if (
            type(start) is not int
            or type(size) is not int
            or start < 0
            or size < (2 if split == "train" else 1)
        ):
            raise ValueError(f"Invalid seed range for {split}")
        ranges.append((start, start + size))
    ordered = sorted(ranges)
    if any(a[1] > b[0] for a, b in itertools.pairwise(ordered)):
        raise ValueError("Training, validation and evaluation seed ranges overlap")
    if min(cfg["epochs"], cfg["batch_size"], cfg["learning_rate"]) <= 0:
        raise ValueError("Training size and learning rate must be positive")
    verify_files(PROJECT_ROOT, {cfg[k]: cfg[k + "_sha256"] for k in ("base", "observer")})
    return dict(
        **cfg,
        format=FORMAT,
        learner="backward_paired_returns_validation_epoch_v1",
        smoke=smoke,
        decisions=list(DECISIONS),
        history=list(HISTORY),
        domains=list(DOMAINS),
        options=[list(pair) for pair in CORRECTIONS],
    )


def seeds(plan, split):
    start, size = plan[split]
    return range(start, start + size)


def sample_token(source, plan):
    fields = ("format", "base_sha256", "train", "validation", "domains", "decisions", "history", "options")
    if any(source[key] != plan[key] for key in fields):
        raise ValueError("Incompatible simulator samples, seed splits or correction actions")
    return fingerprint(source)


def collect_layouts(root, plan, token, workers):
    jobs = []
    for split in ("train", "validation"):
        folder = root / split
        folder.mkdir(exist_ok=True)
        jobs.extend((folder, token, seed, i) for seed in seeds(plan, split) for i in range(len(DOMAINS)))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=initialize,
                             initargs=(PROJECT_ROOT / plan["base"],)) as pool:
        for i, _ in enumerate(pool.map(collect_case, jobs, chunksize=1), 1):
            if i % 32 == 0 or i == len(jobs):
                print(f"collect_case: {i}/{len(jobs)} layouts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("all", "collect", "fit", "evaluate"), default="all")
    parser.add_argument("--device", choices=("cuda", "xpu", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples", type=Path, help="Reuse a completed collection directory for fit or all")
    parser.add_argument(
        "--smoke", action="store_true", help="Use small independent splits and two training epochs"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one simulation worker")
    if args.samples and args.stage not in ("fit", "all"):
        parser.error("--samples is used by fit or all")
    if args.stage in ("all", "fit") and args.device != "cpu" and not getattr(torch, args.device).is_available():
        parser.error(f"Requested accelerator {args.device} is unavailable in this PyTorch installation")
    plan = make_plan(json.loads(args.config.read_bytes()), args.smoke)
    token = fingerprint(plan)
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(str(root / "run.lock"), timeout=0):
        path = root / "plan.json"
        if path.exists() and json.loads(path.read_bytes()) != plan:
            parser.error("This output directory belongs to a different plan")
        write_json(path, plan)
        if args.stage in ("collect", "all") and not args.samples:
            collect_layouts(root, plan, token, args.workers)
        if args.stage in ("fit", "all"):
            from .fit import train

            source = args.samples or root
            source_id = sample_token(json.loads((source / "plan.json").read_bytes()), plan)
            train(root, plan, token, args.device, source, source_id)
        if args.stage in ("evaluate", "all"):
            from embodied_project.evaluation.tower_suite import run_comparison

            run_comparison(root, args.workers)



if __name__ == "__main__":
    main()
