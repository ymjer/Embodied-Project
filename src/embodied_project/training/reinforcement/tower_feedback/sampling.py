"""Collect native counterfactual returns for training. Formal evaluation uses the recorded suite."""
from pathlib import Path

import numpy as np

from embodied_project.evaluation.tower_policy import CONDITIONS, DOMAINS
from embodied_project.policy.tower_feedback import CORRECTIONS, DECISIONS, FeedbackPolicy
from embodied_project.workspace import atomic_npz


def initialize(base):
    global tower_rollout, image_observation
    from embodied_project.extensions import tower_rollout
    from embodied_project.sim.camera_effects import image_observation

    tower_rollout.initialize(base)


def branch_state(env, obs, metrics, base):
    # Tolerances are in physical units. Rotations use matrices to avoid quaternion sign flips.
    parts = [
        obs["joint_position"][1] / 0.002,
        env.robots["right"].articulation.get_qvel() / 0.02,
        base.xy / 0.00025,
        base.commands[base.step_index] / 0.002,
    ]
    for cube, body in ((env.green_cube, env.green_body), (env.red_cube, env.red_body)):
        pose = cube.pose.to_transformation_matrix()
        parts.extend(
            (
                pose[:3, 3] / 0.00025,
                pose[:3, :3].ravel() / 0.005,
                body.linear_velocity / 0.005,
                body.angular_velocity / 0.05,
            )
        )
    if env.hold_reference is not None:
        for pose in env.hold_reference:
            parts.extend((pose[:3, 3] / 0.00025, pose[:3, :3].ravel() / 0.005))
    flags = tuple(
        metrics[key] for key in ("stage", "base_held", "tower_intact", "touching_red", "lift_hold_steps")
    )
    return flags, np.concatenate(parts)


def matched(left, right):
    if left is None or right is None or left[0] != right[0] or left[1].shape != right[1].shape:
        return False
    return bool(np.all(np.abs(left[1] - right[1]) <= 1))


def episode(seed, domain, policy, *, record_prefix=False, replay=None):
    env = tower_rollout.env
    condition, near = CONDITIONS[domain]
    obs, info, effects = tower_rollout.reset_scene(env, tower_rollout.mounts, seed, near, condition)
    policy.reset()
    snapshots, commands = {}, []
    grip = lift = flight = False
    for step in range(env.max_episode_steps):
        if step in DECISIONS and (record_prefix or replay is not None):
            snapshots[step] = branch_state(env, obs, info["task_metrics"], policy.base)
        views = policy.required_cameras
        if views:
            obs["images"] = env.capture_images(views)
            obs = image_observation(obs, effects["images"])
        action = policy(obs)
        if replay is not None and step < len(replay):
            action = replay[step]
        if record_prefix and step < DECISIONS[-1]:
            commands.append(action.copy())
        obs, _, done, truncated, info = env.step(action)
        m = info["task_metrics"]
        grip |= bool(m["base_held"] and m["tower_intact"] and not m["touching_red"])
        lift |= m["stage"] in ("ready", "flight", "catch")
        flight |= bool(env.launch_upward and env.peak_gap >= env.task_config.minimum_toss_gap_m)
        ended = done or truncated or m["stage"] == "failed"
        if ended:
            break
    row = {
        "grip": grip,
        "lift": lift,
        "flight": flight,
        "success": bool(m["success"]),
        "steps": step + 1,
        "reason": m["failure_reason"] or ("success" if m["success"] else "time_limit"),
        "choice": policy.choice,
    }
    return row, snapshots, commands


def collect_case(job):
    root, token, seed, domain = job
    path = Path(root) / f"{seed}-{DOMAINS[domain]}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if (str(data["plan"]), int(data["seed"]), int(data["domain"])) != (token, seed, domain):
                raise ValueError(f"Foreign feedback sample: {path}")
        return
    base = tower_rollout.policy
    reference = FeedbackPolicy(base, record=True)
    nominal, snapshots, commands = episode(seed, domain, reference, record_prefix=True)
    options = len(CORRECTIONS)
    outcomes = np.full((len(DECISIONS), options + 1), -1, np.int8)
    rollouts, steps = 1, nominal["steps"]
    for phase, step in enumerate(DECISIONS):
        if not reference.reached[phase]:
            continue
        outcomes[phase, 0] = int(nominal["success"])
        for action in range(1, options + 1):
            policy = FeedbackPolicy(base, forced=(phase, action))
            row, check, _ = episode(seed, domain, policy, replay=commands[:step])
            if policy.choice == (phase, action) and matched(snapshots[step], check.get(step)):
                outcomes[phase, action] = int(row["success"])
            rollouts += 1
            steps += row["steps"]
    atomic_npz(
        path,
        {
            "plan": token,
            "seed": seed,
            "domain": domain,
            "pixels": reference.pixels,
            "state": reference.state,
            "reached": reference.reached,
            "base": nominal["success"],
            "returns": outcomes,
            "rollouts": rollouts,
            "steps": steps,
        },
    )
