"""Publish and verify the same paired, recorded evaluation for any released task."""
from pathlib import Path

import yaml
from filelock import FileLock

from embodied_project.artifacts import digest, manifest, verify_files
from embodied_project.deployment.release import verify_job
from embodied_project.evaluation.results import records
from embodied_project.experiments.manifest import create_manifest
from embodied_project.experiments.runs import read_json
from embodied_project.workspace import write_json


CONDITIONS = {
    "normal": ("baseline", "native_course_rgb_nominal_v1"),
    "strong": ("strong_observation", "native_course_rgb_full_v1"),
}


def checked_job(root, task, condition, job):
    item = manifest(root)["tasks"][task]
    case_name, profile = CONDITIONS[condition]
    cases = job.get("cases", [])
    if (job["task"] != task or job["seeds"] != item["seeds"] or len(set(job["seeds"])) != 50
            or job.get("recording") != "trajectory" or job.get("grid") != [1, 1] or "max_steps" in job
            or len(cases) != 1 or cases[0].get("name") != case_name or cases[0].get("camera_profile") != profile
            or "spawn_region" in cases[0]):
        raise ValueError(f"Wrong release evaluation protocol for {task}/{condition}")
    verify_job(job, root, verify_assets=False)
    return item


def report_evidence(root, path, task, condition):
    request = read_json(path / "run.json")
    job, = request["config"]["jobs"]
    item = checked_job(root, task, condition, job)
    state = read_json(path / "run-state.json", {})
    source = request.get("provenance", {})
    rows = list(records(path / "episodes.jsonl"))
    if (state.get("state") != "completed" or request.get("planned") != 50 or len(rows) != 50
            or source.get("source_id") != "e~" + path.name or source.get("task") != task
            or source.get("condition") != condition or source.get("actor_sha256") != item["sha256"]
            or source.get("frozen_release") != job["frozen_release"]
            or source.get("deployment_sha256") != job["frozen_release"]["sha256"]
            or {r["seed"] for r in rows} != set(item["seeds"])):
        raise ValueError(f"Incomplete release report: {path.name}")
    files = ["episodes.jsonl", "run-state.json", "run.json", "summary.json"]
    resets = {}
    for row in rows:
        trace = f"trajectories/{row['episode_id']}.npz"
        if (row["task"] != task or row["case"] != CONDITIONS[condition][0]
                or row.get("actor_sha256") != item["sha256"] or row["status"] not in ("success", "failure")
                or not row.get("physical_reset_sha256") or row.get("trajectory") != trace
                or not (path / trace).is_file()):
            raise ValueError(f"Invalid episode evidence in {path.name}: {row['episode_id']}")
        files.append(trace)
        resets[row["seed"]] = row["physical_reset_sha256"]
    return sum(row["status"] == "success" for row in rows), files, resets


def verify(root):
    data = manifest(root)
    verify_files(root, data["files"])
    verify_files(root, read_json(root / "models/initial/checksums.json"))
    evaluation = root / "outputs/evaluation"
    index = read_json(evaluation / "index.json")
    if set(index) != set(data["tasks"]):
        raise ValueError("Evaluation index and released tasks differ")
    for task, conditions in index.items():
        if conditions.keys() != CONDITIONS.keys():
            raise ValueError(f"Missing evaluation condition for {task}")
        resets = {}
        for condition, entry in conditions.items():
            path = evaluation / entry["directory"]
            wins, files, resets[condition] = report_evidence(root, path, task, condition)
            if wins != entry["successes"] or not set(files).issubset(entry["files"]):
                raise ValueError(f"Inconsistent published evidence: {path.name}")
            verify_files(path, entry["files"])
            print(f"{task}/{condition}: {wins}/50")
        if resets["normal"] != resets["strong"]:
            raise ValueError(f"Unpaired physical initial states: {task}")


def publish(root, task, workers):
    from embodied_project.evaluation.config import configure_suite
    from embodied_project.evaluation.runner import run_suite

    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    root = Path(root)
    evaluation = root / "outputs/evaluation"
    evaluation.mkdir(parents=True, exist_ok=True)
    entries, resets = {}, {}
    for condition in CONDITIONS:
        suite = yaml.safe_load((root / f"configs/evaluation/course-{condition}.yaml").read_bytes())
        job, = [job for job in suite["jobs"] if job["task"] == task]
        cfg = configure_suite({"jobs": [job]}, root=root)
        job, = cfg["jobs"]
        item = checked_job(root, task, condition, job)
        release = job["frozen_release"]
        path = evaluation / f"course-release-{release['sha256'][:16]}-{task}-{condition}"
        path.mkdir(exist_ok=True)
        source = {"source_id": "e~" + path.name, "task": task, "condition": condition,
                  "actor_sha256": item["sha256"], "deployment_sha256": release["sha256"], "frozen_release": release}
        with FileLock(str(evaluation / (path.name + ".lock")), timeout=0):
            request = read_json(path / "run.json")
            if request is None:
                title = f"{task.capitalize()} · {job['cases'][0]['label']}"
                create_manifest(path, "evaluation", cfg, title=title, workers=workers, planned=len(job["seeds"]),
                                provenance=source)
            elif request["config"] != cfg or any(request.get("provenance", {}).get(k) != v for k, v in source.items()):
                raise ValueError(f"Release report belongs to a different evaluation: {path}")
            if read_json(path / "run-state.json", {}).get("state") != "completed":
                run_suite(cfg, output_dir=path, workers=workers, root=root, resume=True)
            wins, files, resets[condition] = report_evidence(root, path, task, condition)
            entries[condition] = {"directory": path.name, "successes": wins,
                                  "files": {name: digest(path / name) for name in files}}
        print(f"{task}/{condition}: {wins}/50", flush=True)
    if resets["normal"] != resets["strong"]:
        raise ValueError(f"Unpaired physical initial states: {task}")
    with FileLock(str(evaluation / "index.lock")):
        index = read_json(evaluation / "index.json", {})
        previous = index.get(task, {})
        for condition, entry in entries.items():
            saved = previous.get(condition, {})
            if saved.get("directory") == entry["directory"] and saved != entry:
                raise ValueError(f"Published evidence changed: {entry['directory']}")
        if previous != entries:
            index[task] = entries
            write_json(evaluation / "index.json", index)
