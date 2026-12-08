"""Compare nominal IK, imitation residuals and the published Tower policy on the course layouts."""
import argparse
from collections import Counter
from itertools import combinations

import numpy as np
from filelock import FileLock

from embodied_project.artifacts import verify_files
from embodied_project.deployment.reports import CONDITIONS, report_evidence
from embodied_project.evaluation.config import configure_suite
from embodied_project.evaluation.results import records
from embodied_project.experiments.manifest import create_manifest
from embodied_project.experiments.runs import read_json
from embodied_project.workspace import PROJECT_ROOT, write_json


VARIANTS = ("geometry", "imitation", "release")
STAGES = ("grip", "lift", "flight")


def record_control(root, path, template, variant, source, workers):
    from embodied_project.evaluation.runner import run_suite

    job = {k: v for k, v in template.items() if k != "frozen_release"}
    job["controller"] = "tower_" + variant
    job["parameters"] = {k: template["parameters"][k] for k in ("artifact", "sha256")}
    cfg = configure_suite({"jobs": [job]}, root=root)
    path.mkdir(exist_ok=True)
    with FileLock(str(path.with_suffix(".lock")), timeout=0):
        prior = read_json(path / "run.json")
        if prior is None:
            method = {"geometry": "纯几何控制", "imitation": "几何与模仿修正"}[variant]
            title = f"举塔与颠接 · {method} · {job['cases'][0]['label']}"
            create_manifest(path, "evaluation", cfg, title=title, workers=workers,
                            planned=len(job["seeds"]), provenance=source)
        elif prior["config"] != cfg or prior.get("provenance") != source:
            raise ValueError(f"Different protocol already exists at {path}")
        rows = list(records(path / "episodes.jsonl"))
        if (read_json(path / "run-state.json", {}).get("state") != "completed"
                or len(rows) != len(job["seeds"])
                or not all(r.get("trajectory") and (path / r["trajectory"]).is_file() for r in rows)):
            run_suite(cfg, output_dir=path, workers=workers, root=root, resume=True)


def matched_rows(path, template, variant):
    rows = list(records(path / "episodes.jsonl"))
    by_seed = {r["seed"]: r for r in rows}
    controller = template["controller"] if variant == "release" else "tower_" + variant
    if (read_json(path / "run-state.json", {}).get("state") != "completed"
            or len(rows) != len(template["seeds"]) or set(by_seed) != set(template["seeds"])):
        raise ValueError(f"Incomplete or duplicate layouts in {path.name}")
    for r in rows:
        if (r["task"] != "tower" or r["case"] != template["cases"][0]["name"] or r["controller"] != controller
                or r.get("actor_sha256") != template["parameters"]["sha256"] or r["observation_source"] != "camera"
                or r["status"] not in ("success", "failure") or r["metrics"]["success"] != (r["status"] == "success")
                or not r.get("physical_reset_sha256") or not r.get("camera_mounts")
                or not r.get("trajectory") or not (path / r["trajectory"]).is_file()):
            raise ValueError(f"Invalid episode in {path.name}: {r['episode_id']}")
    return by_seed


def contrast(first, second):
    delta = np.array([int(second[s]["status"] == "success") - int(first[s]["status"] == "success")
                      for s in sorted(first)])
    boot = np.random.default_rng(5813).choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
    return {"gained": int(sum(delta > 0)), "lost": int(sum(delta < 0)),
            "difference_pp": round(100 * float(delta.mean()), 2),
            "paired_ci95_pp": np.round(100 * np.percentile(boot, [2.5, 97.5]), 2).tolist()}


def summarize(groups, paths):
    release = groups["release"]
    layout_fields = ("layout_id", "cell", "region", "physical_reset_sha256", "camera_mounts", "perturbation")
    methods = {}
    for name, rows in groups.items():
        for seed, row in rows.items():
            if any(row[k] != release[seed][k] for k in layout_fields):
                raise ValueError(f"Mismatched physical or camera conditions in {name}, seed {seed}")
        wins = [r for r in rows.values() if r["status"] == "success"]
        methods[name] = {"report": "e~" + paths[name].name, "layouts": len(rows),
                         **{k: sum(bool(r["metrics"][k]) for r in rows.values()) for k in STAGES},
                         "success": len(wins), "median_steps": float(np.median([r["steps"] for r in rows.values()])),
                         "median_success_steps": float(np.median([r["steps"] for r in wins])) if wins else None,
                         "failures": dict(Counter(r["termination_reason"] for r in rows.values() if r["status"] == "failure"))}
    return {"methods": methods, "contrasts": {f"{b}_minus_{a}": contrast(groups[a], groups[b])
                                               for a, b in combinations(VARIANTS, 2)}}


def evaluate(root, workers):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    parent = root / "outputs/evaluation"
    index = read_json(parent / "index.json")["tower"]
    result = {}
    resets = {}
    for condition in CONDITIONS:
        entry = index[condition]
        released = parent / entry["directory"]
        verify_files(released, entry["files"])
        _, _, resets[condition] = report_evidence(root, released, "tower", condition)
        job, = read_json(released / "run.json")["config"]["jobs"]
        version = job["frozen_release"]["sha256"][:16]
        paths = {v: parent / f"tower-ablation-{version}-{v}-{condition}" for v in VARIANTS[:-1]}
        paths["release"] = released
        for variant, peer in zip(VARIANTS[:-1], VARIANTS[1:], strict=True):
            source = {"release_report": "e~" + released.name, "counterpart": "e~" + paths[peer].name}
            record_control(root, paths[variant], job, variant, source, workers)
        groups = {v: matched_rows(paths[v], job, v) for v in VARIANTS}
        result[condition] = summarize(groups, paths)
        print(condition, {v: r["success"] for v, r in result[condition]["methods"].items()}, flush=True)
    if resets["normal"] != resets["strong"]:
        raise ValueError("Camera conditions use different physical resets")
    destination = root / "outputs/tower/release/ablation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    return destination


def time_policies(root):
    """Measure policy calls on identical released observations outside rendering and simulation."""
    from contextlib import closing
    import platform
    from time import perf_counter_ns

    import cv2
    from embodied_project.data.trajectory import Trajectory
    from embodied_project.policy import PolicyContext, policies
    from embodied_project.sim.pose_replay import PoseReplay

    cv2.setNumThreads(1)
    parent = root / "outputs/evaluation"
    index = read_json(parent / "index.json")["tower"]
    registry = policies(root)
    result = {"platform": platform.platform(), "processor": platform.processor(), "opencv": cv2.__version__,
              "numpy": np.__version__, "conditions": {}}
    for condition in CONDITIONS:
        folder = parent / index[condition]["directory"]
        job, = read_json(folder / "run.json")["config"]["jobs"]
        rows = matched_rows(folder, job, "release")
        actors = {}
        for variant in VARIANTS:
            spec = registry[job["controller"] if variant == "release" else "tower_" + variant]
            options = spec.configure("tower", job["parameters"], root)
            actors[variant] = spec.build(PolicyContext("tower", root=root), options)
        samples = {variant: [] for variant in VARIANTS}
        for i, seed in enumerate(job["seeds"]):
            trace = Trajectory.load(folder / rows[seed]["trajectory"])
            with closing(PoseReplay(trace)) as scene:
                scene.seek(0)
                front, = scene.camera_images(("front",))
            observations = []
            for j, state in enumerate(trace.states[:65]):
                joints = np.zeros((2, 6), dtype=state.dtype)
                joints[1] = state
                observations.append({"joint_position": joints, "images": {"front": front} if j == 0 else {}})
            # Alternate which method sees the shared input first. Warm up the models once before sampling.
            offset = i % len(VARIANTS)
            for variant in VARIANTS[offset:] + VARIANTS[:offset]:
                actor = actors[variant]
                if i == 0:
                    actor(observations[0])
                actor.reset()
                started = perf_counter_ns()
                actor(observations[0])
                planned = perf_counter_ns()
                for obs in observations[1:]:
                    actor(obs)
                finished = perf_counter_ns()
                followup = len(observations) - 1
                samples[variant].append({"seed": seed, "plan_ms": (planned - started) / 1e6, "commands": followup,
                                         "command_us": (finished - planned) / (1e3 * followup)})
        result["conditions"][condition] = {
            variant: {"plan_ms_p50_p95": np.percentile([s["plan_ms"] for s in group], [50, 95]).tolist(),
                      "command_us_p50_p95": np.percentile([s["command_us"] for s in group], [50, 95]).tolist(),
                      "samples": group} for variant, group in samples.items()
        }
    target = root / "outputs/tower/release/ablation-timing.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, result)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timing", action="store_true", help="Benchmark inference on recorded inputs")
    args = parser.parse_args()
    print(time_policies(PROJECT_ROOT) if args.timing else evaluate(PROJECT_ROOT, args.workers))
