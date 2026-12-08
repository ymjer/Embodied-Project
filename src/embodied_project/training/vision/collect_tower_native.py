"""Label images from the deployed Tower policy while it acts under native camera perturbations."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from embodied_project.controllers.tower_waypoints import PHASE_ENDS, phase_index
from embodied_project.extensions import tower_rollout
from embodied_project.perception.tower_grasp import (
    VIEWS,
    grasped,
    pose_target,
    rgb_input,
)
from embodied_project.policy.tower_plugin import SELECTED_ARTIFACT
from embodied_project.sim.camera_effects import image_observation
from embodied_project.workspace import atomic_npz


def collect(job):
    seed, targeted, train, stride = job
    env, policy = tower_rollout.env, tower_rollout.policy
    obs, info, effects = tower_rollout.reset_scene(env, tower_rollout.mounts, seed, targeted, "strong")
    policy.reset()
    x, y = info["task_metrics"]["green_position_m"][:2]
    near = x < 0.226 and y < 0.0
    rows = defaultdict(list)
    for step in range(PHASE_ENDS[4]):
        phase = phase_index(step)
        record = phase >= 2 and step % stride == 0
        views = VIEWS if record else policy.required_cameras
        if views:
            obs["images"] = env.capture_images(views)
            obs = image_observation(obs, effects["images"])
        if record:
            m = info["task_metrics"]
            q = obs["joint_position"][1].copy()
            for view in VIEWS:
                rows[view].append(rgb_input(obs["images"][view]))
            rows["q"].append(q.astype(np.float32))
            rows["pose"].append(
                pose_target(
                    policy.geometry, q, np.asarray(m["green_position_m"]), np.asarray(m["red_position_m"])
                )
            )
            rows["held"].append(grasped(m))
            rows["seed"].append(seed)
            rows["train"].append(train)
            rows["near"].append(near)
            rows["phase"].append(phase - 2)
        obs, _, done, truncated, info = env.step(policy(obs))
        if done or truncated or info["task_metrics"]["stage"] == "failed":
            break
    return {k: np.stack(v) for k, v in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=Path(SELECTED_ARTIFACT))
    parser.add_argument("--train-start", type=int, default=5_620_000)
    parser.add_argument("--validation-start", type=int, default=5_640_000)
    parser.add_argument("--train", type=int, default=48)
    parser.add_argument("--validation", type=int, default=24)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    train = range(args.train_start, args.train_start + args.train)
    val = range(args.validation_start, args.validation_start + args.validation)
    if (
        min(args.train, args.validation, args.stride, args.workers) < 1
        or args.output.exists()
        or set(train) & set(val)
    ):
        parser.error("Use disjoint, nonempty splits and a fresh output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    jobs = [
        (seed, near, training, args.stride)
        for seeds, training in ((train, True), (val, False))
        for seed in seeds
        for near in (False, True)
    ]
    with ProcessPoolExecutor(
        args.workers, initializer=tower_rollout.initialize, initargs=(args.base,)
    ) as pool:
        shards = [s for s in pool.map(collect, jobs) if s]
    data = {k: np.concatenate([s[k] for s in shards]) for k in shards[0]}
    data["domain"] = np.full(len(data["seed"]), "native_strong")
    atomic_npz(args.output, data, compressed=False)
    print(len(shards), "scenes,", len(data["seed"]), "frames", flush=True)


if __name__ == "__main__":
    main()
