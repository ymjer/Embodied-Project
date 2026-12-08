"""Run both frozen Tower policies through the standard recorded evaluation suite."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from filelock import FileLock

from embodied_project.artifacts import digest, fingerprint, verify_files
from embodied_project.evaluation.config import configure_suite
from embodied_project.evaluation.results import records
from embodied_project.evaluation.tower_policy import DOMAINS
from embodied_project.evaluation.runner import run_suite
from embodied_project.experiments.manifest import create_manifest, manifest
from embodied_project.experiments.runs import read_json
from embodied_project.workspace import PROJECT_ROOT, write_json


ROLES = {"base": "已发布基线", "feedback": "反馈候选"}
METRICS = ("grip", "lift", "flight", "success")
CASES = (
    {"name": "normal", "label": "全区标准", "camera_profile": "native_course_rgb_nominal_v1"},
    {"name": "strong", "label": "全区强相机扰动", "camera_profile": "native_course_rgb_full_v1"},
    {"name": "strong_near", "label": "近底座强相机扰动", "camera_profile": "native_course_rgb_full_v1",
     "spawn_region": [[0, 0], [0.5, 0.5]]},
)


def evaluate(source, role, workers, *, root=PROJECT_ROOT):
    source = Path(source).resolve()
    root = Path(root).resolve()
    if role not in ROLES or type(workers) is not int or workers < 1:
        raise ValueError("Choose a registered Tower policy and a positive worker count")
    plan = read_json(source / "plan.json")
    receipt = read_json(source / "training.json")
    if not plan or not receipt or receipt["plan"] != fingerprint(plan):
        raise ValueError("Tower training receipt does not match its plan")
    verify_files(root, {plan["base"]: plan["base_sha256"], plan["observer"]: plan["observer_sha256"]})
    if digest(source / "feedback.pt") != receipt["checkpoint"]:
        raise ValueError("Tower feedback checkpoint differs from its training receipt")
    token = fingerprint([receipt["plan"], receipt["checkpoint"]])
    parameters = {"artifact": plan["base"], "sha256": plan["base_sha256"]}
    if role == "feedback":
        checkpoint = source / "feedback.pt"
        reference = checkpoint.relative_to(root) if checkpoint.is_relative_to(root) else checkpoint
        parameters.update(feedback=reference.as_posix(), feedback_sha256=receipt["checkpoint"],
                          observer_sha256=plan["observer_sha256"])
    start, count = plan["evaluation"]
    job = {
        "task": "tower", "controller": "tower_rl", "parameters": parameters,
        "wrist_camera_profile": "course", "recording": "trajectory",
        "seeds": list(range(start, start + count)), "cases": list(CASES),
    }
    cfg = configure_suite({"jobs": [job]}, root=root)
    name = f"tower-{source.name}"
    out = root / "outputs/evaluation" / f"{name}-{role}"
    counterpart = f"e~{name}-" + ("base" if role == "feedback" else "feedback")
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / "evaluation.lock"), timeout=0):
        existing = manifest(out)
        if existing:
            if existing["config"] != cfg or existing.get("provenance", {}).get("evaluation") != token:
                raise ValueError(f"Report belongs to a different evaluation: {out}")
            state = read_json(out / "run-state.json", {})
            if state.get("state") == "completed" and state.get("completed") == count * len(CASES):
                saved = list(records(out / "episodes.jsonl"))
                if len(saved) == state["completed"] and all(r.get("trajectory") and (out / r["trajectory"]).is_file() for r in saved):
                    return out
        else:
            create_manifest(out, "evaluation", cfg, planned=count * len(CASES), workers=workers,
                            title="举塔与颠接 · " + ROLES[role],
                            provenance={"evaluation": token, "counterpart": counterpart})
        run_suite(cfg, output_dir=out, workers=workers, root=root, resume=True)
        if read_json(out / "run-state.json")["state"] != "completed":
            raise RuntimeError(f"Tower evaluation incomplete: {out}")
    return out


def evaluation_summary(rows, expected_seeds):
    keys = {(r["seed"], r["domain"]) for r in rows}
    expected = {(seed, i) for seed in expected_seeds for i in range(len(DOMAINS))}
    if keys != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate paired evaluation layouts")
    counts = {}
    for i, domain in enumerate(DOMAINS):
        group = [r for r in rows if r["domain"] == i]
        delta = np.array([int(r["feedback"]["success"]) - int(r["base"]["success"]) for r in group])
        # The paired difference only takes {-1, 0, 1}; resample its empirical distribution.
        resampled = np.random.default_rng(5813).multinomial(
            len(delta), np.bincount(delta + 1, minlength=3) / len(delta), size=10000
        )
        ci = np.percentile((resampled[:, 2] - resampled[:, 0]) / len(delta), [2.5, 97.5])
        counts[domain] = dict(
            layouts=len(group),
            **{
                name: {key: sum(r[name][key] for r in group) for key in METRICS}
                for name in ("base", "feedback")
            },
            gained=int(sum(delta > 0)),
            lost=int(sum(delta < 0)),
            paired_interval=ci.tolist(),
            interventions=sum(r["feedback"]["choice"] is not None for r in group),
            no_change_disagreements=sum(
                bool(d) and r["feedback"]["choice"] is None for r, d in zip(group, delta)
            ),
        )
    return counts


def paired_results(source, reports):
    if reports.keys() != ROLES.keys():
        raise ValueError("Paired scoring requires both the base and feedback reports")
    source = Path(source)
    plan = read_json(source / "plan.json")
    receipt = read_json(source / "training.json")
    token = fingerprint([fingerprint(plan), receipt["checkpoint"]])
    pairs = {}
    resets = {}
    for role, report in reports.items():
        if manifest(report)["provenance"]["evaluation"] != token:
            raise ValueError("Cannot pair reports with different frozen inputs")
        for row in records(report / "episodes.jsonl"):
            seed, domain = row["seed"], DOMAINS.index(row["case"])
            if row["status"] not in ("success", "failure") or not row.get("trajectory") or not (report / row["trajectory"]).is_file():
                raise ValueError(f"Missing result or replay for {row['episode_id']}")
            if bool(row["metrics"]["success"]) != (row["status"] == "success"):
                raise ValueError(f"Outcome disagrees with success criterion: {row['episode_id']}")
            reset = row["physical_reset_sha256"]
            if resets.setdefault((seed, domain), reset) != reset:
                raise ValueError(f"Paired policies did not start at the same physical reset: {row['episode_id']}")
            pair = pairs.setdefault((seed, domain), {"seed": seed, "domain": domain, "plan": token})
            if role in pair:
                raise ValueError("Duplicate policy outcome for paired layout")
            pair[role] = dict(**{k: bool(row["metrics"][k]) for k in METRICS}, steps=row["steps"],
                              reason=row["termination_reason"], choice=row.get("diagnostics", {}).get("choice"))
    start, size = plan["evaluation"]
    counts = evaluation_summary(list(pairs.values()), range(start, start + size))
    qualifies = (not plan["smoke"] and size >= 512 and counts["strong_near"]["paired_interval"][0] > 0 and
                 all(counts[d]["paired_interval"][0] > -0.02 for d in ("normal","strong")))
    return dict(plan=token, counts=counts, meets_release_criteria=qualifies)


def run_comparison(source, workers):
    source = Path(source)
    if workers < 4:
        reports = {role: evaluate(source, role, workers) for role in ROLES}
    else:
        # Keep native simulators in separate process pools and share the total worker budget.
        budgets = {"base": workers // 2, "feedback": workers - workers // 2}
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {role: pool.submit(evaluate, source, role, budget) for role, budget in budgets.items()}
            reports = {role: job.result() for role, job in jobs.items()}
    summary = paired_results(source, reports)
    # Preserve historical platform measurements when replaying an older metrics-only evaluation.
    dest = "recorded-evaluation.json" if (source / "evaluation").is_dir() else "evaluation.json"
    write_json(source / dest, summary)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--role", choices=tuple(ROLES))
    args = parser.parse_args()
    if args.role:
        evaluate(args.source, args.role, args.workers)
    else:
        run_comparison(args.source, args.workers)


if __name__ == "__main__":
    main()
