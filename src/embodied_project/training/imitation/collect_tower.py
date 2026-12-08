"""Collect split-by-layout Tower demonstrations, balanced by initial XY quadrant."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from embodied_project.controllers.tower_teacher import TowerTeacher
from embodied_project.extensions.tower_collection import collect_episode, episode_summary
from embodied_project.sim.envs.tower import TowerEnv
from embodied_project.sim.settings import SimulationConfig
from embodied_project.workspace import write_json

SEED_START = {"train": 20000, "validation": 40000}


def collect_quadrant(root, split, quadrant, quota, cushion_m):
    x, y = quadrant % 2 / 2, quadrant // 2 / 2
    region = [[x, y], [x + 0.5, y + 0.5]]
    seed = SEED_START[split] + quadrant
    rows = []
    successes = 0
    cfg = SimulationConfig(enable_rendering=True, image_width=320, image_height=240, wrist_camera_profile="course")
    with TowerEnv(sim_config=cfg) as env:
        teacher = TowerTeacher(env.robots["right"])
        while successes < quota:
            if seed >= SEED_START[split] + 20000:
                raise RuntimeError(f"Exhausted the seed range for {split}, quadrant {quadrant}")
            episode_id = f"tower-{seed}"
            record = root / "attempts" / f"{episode_id}.json"
            if record.exists():
                row = json.loads(record.read_bytes())
            else:
                # The labels are published with the replay, after the joint trajectory.
                # Recover a finished episode even if publication of its ledger entry was interrupted.
                candidates = (root / split, root / "failed" / split)
                for folder in candidates:
                    if (folder / "replays" / f"ep-{episode_id}" / "phases.json").is_file():
                        row = episode_summary(folder, seed)
                        break
                else:
                    with TemporaryDirectory(dir=root) as staging:
                        pending = Path(staging)
                        collect_episode(env, teacher, pending, seed, "feedback", region=region, cushion_m=cushion_m)
                        row = episode_summary(pending, seed)
                        folder = candidates[0] if row["success"] else candidates[1]
                        for path in (row["trajectory"], row["replay"]["path"]):
                            dest = folder / path
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            (pending / path).replace(dest)
                row.update(split=split, quadrant=quadrant, directory=folder.relative_to(root).as_posix())
                write_json(record, row)
            successes += int(row["success"])
            rows.append(row)
            seed += 4
    print(f"{split} quadrant {quadrant}: {successes} successes / {len(rows)} attempts", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=120)
    parser.add_argument("--validation", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cushion-mm", type=float, default=5.)
    args = parser.parse_args()
    if min(args.train, args.validation, args.workers) < 1 or not 0 <= args.cushion_mm <= 5:
        parser.error("Expected positive split sizes and worker count, and a cushion between 0 and 5 mm")
    sizes = dict(train=args.train, validation=args.validation)
    plan = dict(task="tower", sizes=sizes, seed_start=SEED_START, quadrants="normalized center cell, x changes fastest",
                controller="tower_feedback", cushion_mm=args.cushion_mm, recording_hz=20, physics_hz=240,
                resolution=[320, 240], cameras=["front", "right_wrist"], wrist_camera_profile="course")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_bytes()) != plan:
        parser.error("Existing collection uses a different plan")
    write_json(plan_path, plan)
    (root / "attempts").mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(collect_quadrant, root, split, q, size // 4 + (q < size % 4), args.cushion_mm / 1000)
                for split, size in sizes.items() for q in range(4)]
        rows = [row for job in jobs for row in job.result()]
    for split in sizes:
        selected = [row for row in rows if row["split"] == split and row["success"]]
        assert len(selected) == sizes[split]
        write_json(root / split / "manifest.json", selected)
    write_json(root / "summary.json", {split: dict(successes=size, attempts=sum(r["split"] == split for r in rows),
               transitions=sum(r["steps"] for r in rows if r["split"] == split and r["success"]))
               for split, size in sizes.items()})


if __name__ == "__main__":
    main()
