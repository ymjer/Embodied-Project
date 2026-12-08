"""Collect native-camera Tower demonstrations and score a predeclared layout set."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from embodied_project.controllers.tower_teacher import TowerTeacher
from embodied_project.data.trajectory import Trajectory
from embodied_project.sim.envs.tower import TowerEnv
from embodied_project.sim.recording import SimulationRecorder
from embodied_project.sim.settings import SimulationConfig
from embodied_project.workspace import write_json


def label(step, phase, metrics):
    return dict(step=step, incoming_phase=phase, **{
        key: value.item() if hasattr(value, "item") else value
        for key, value in metrics.items() if key not in ("red_position_m", "green_position_m")
    })


def collect_episode(env, teacher, root, seed, controller="open_loop", *, region=None, cushion_m=0.):
    obs, info = env.reset(seed=seed, options={"spawn_region": region} if region is not None else None)
    start = info["task_metrics"]["green_position_m"]
    episode_id = f"tower-{seed}"
    name = "tower_feedback" if controller == "feedback" else "tower_teacher"
    episode = dict(episode_id=episode_id, task="tower", controller=name, seed=seed,
                   spawn_region=region, cushion_m=cushion_m)
    recorder = SimulationRecorder(root, "full")
    recorder(episode, env, 0, obs, info)
    labels = [label(0, None, info["task_metrics"])]
    trajectory = teacher.trajectory(start, seed)
    initial = obs["joint_position"]
    actions = (teacher.feedback_actions(env, initial, trajectory, cushion_m=cushion_m)
               if controller == "feedback" else trajectory.actions(initial))
    for step, (phase, action) in enumerate(actions, 1):
        obs, reward, terminated, truncated, info = env.step(action)
        metrics = info["task_metrics"]
        recorder(episode, env, step, obs, dict(info, commanded_action=action, reward=reward,
                                               terminated=terminated, truncated=truncated))
        frame = label(step, phase, metrics)
        frame["qualifying_flight"] = bool(env.launch_upward and env.peak_gap >= env.task_config.minimum_toss_gap_m)
        labels.append(frame)
        if terminated or truncated or metrics["stage"] == "failed":
            break

    replay = recorder.finalize(episode_id)
    label_path = Path(replay["path"]) / "phases.json"
    write_json(root / label_path, labels)


def episode_summary(root, seed):
    episode_id = f"tower-{seed}"
    trace_path = Path("trajectories") / f"{episode_id}.npz"
    replay_path = Path("replays") / f"ep-{episode_id}"
    label_path = replay_path / "phases.json"
    trace = Trajectory.load(root / trace_path)
    labels = json.loads((root / label_path).read_bytes())
    if len(trace.times) != len(labels):
        raise ValueError(f"Incomplete labels for {episode_id}")
    end = labels[-1]
    reason = end["failure_reason"] or ("success" if end["success"] else
                                      "time_limit" if trace.truncated[-1] else "trajectory_exhausted")
    stages = {frame["stage"] for frame in labels}
    # Recontact and a second separation can occur within a single control step.
    landed = "catch" in stages or end["failure_reason"] == "lost_catch"
    return dict(seed=seed, episode_id=episode_id, green_xy_m=trace.paths["green"][0, :2].tolist(), steps=end["step"],
                grip=any(frame["base_held"] for frame in labels),
                lift=bool(stages & {"ready", "flight", "catch"}),
                flight=landed or "flight" in stages or any(frame.get("qualifying_flight", False) for frame in labels),
                landed=landed, success=end["success"], end_phase=end["incoming_phase"], reason=reason,
                peak_gap_mm=1000 * max(frame["peak_toss_gap_m"] for frame in labels),
                trajectory=trace_path.as_posix(), labels=label_path.as_posix(),
                replay=dict(path=replay_path.as_posix(), frames=len(labels)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--controller", choices=("open_loop", "feedback"), default="feedback")
    parser.add_argument("--resume", action="store_true", help="Reuse completed episodes from the same plan.")
    args = parser.parse_args()
    if args.count < 1 or args.first_seed < 0:
        parser.error("Expected a positive count and a nonnegative first seed")
    seeds = list(range(args.first_seed, args.first_seed + args.count))
    root = args.output
    root.mkdir(parents=True, exist_ok=args.resume)
    cfg = SimulationConfig(enable_rendering=True, image_width=320, image_height=240, wrist_camera_profile="course")
    plan = dict(task="tower", seeds=seeds, control_hz=cfg.control_hz, sim_hz=cfg.sim_hz,
                cameras=["front", "right_wrist"], resolution=[cfg.image_width, cfg.image_height],
                wrist_camera_profile=cfg.wrist_camera_profile,
                teacher_input=("current cube poses, red velocity and contacts" if args.controller == "feedback"
                               else "initial green world XY"),
                cell_rule="initial layout only", controller=args.controller)
    if (root / "plan.json").exists() and json.loads((root / "plan.json").read_bytes()) != plan:
        parser.error("Output already contains a different collection plan")
    write_json(root / "plan.json", plan)
    rows = []
    with TowerEnv(sim_config=cfg) as env:
        teacher = TowerTeacher(env.robots["right"])
        for seed in seeds:
            if not (root / "replays" / f"ep-tower-{seed}" / "phases.json").exists():
                # Publish the replay last so a stopped recorder can restart this seed.
                with TemporaryDirectory(dir=root) as staging:
                    pending = Path(staging)
                    collect_episode(env, teacher, pending, seed, args.controller)
                    for folder in ("trajectories", "replays"):
                        destination = root / folder
                        destination.mkdir(exist_ok=True)
                        for artifact in (pending / folder).iterdir():
                            artifact.replace(destination / artifact.name)
            row = episode_summary(root, seed)
            rows.append(row)
            print(seed, row["steps"], row["end_phase"], row["reason"], flush=True)
    pending = root / "episodes.jsonl.part"
    pending.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    pending.replace(root / "episodes.jsonl")
    counts = {key: sum(row[key] for row in rows) for key in ("grip", "lift", "flight", "landed", "success")}
    write_json(root / "summary.json", dict(episodes=len(rows), counts=counts,
                                           successful_seeds=[row["seed"] for row in rows if row["success"]]))


if __name__ == "__main__":
    main()
