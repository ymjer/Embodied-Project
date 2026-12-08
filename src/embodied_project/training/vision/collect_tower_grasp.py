"""Extract time-aligned Tower grasp observations from successful and failed demonstrations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from embodied_project.controllers.tower_waypoints import TOWER
from embodied_project.data.trajectory import Trajectory
from embodied_project.perception.tower_grasp import (
    VIEWS,
    grasped,
    pose_target,
    rgb_input,
)
from embodied_project.policy.tower import tower_geometry
from embodied_project.workspace import atomic_npz

PHASES = tuple(phase[1] for phase in TOWER[2:5])


def extract(dataset, stride):
    geometry = tower_geometry()
    columns = defaultdict(list)
    seeds = set()
    for path in sorted((dataset / "attempts").glob("*.json")):
        row = json.loads(path.read_bytes())
        seed = row["seed"]
        if seed in seeds or row["split"] not in ("train", "validation"):
            raise ValueError(f"Invalid split or duplicated layout {seed}")
        seeds.add(seed)
        folder = dataset / row["directory"]
        trace = Trajectory.load(folder / row["trajectory"])
        labels = json.loads((folder / row["labels"]).read_bytes())
        if len(labels) != len(trace.times) or len(trace.actions) != len(labels) - 1:
            raise ValueError(f"Unaligned demonstration {seed}")
        for t in range(0, len(trace.actions), stride):
            phase = labels[t + 1]["incoming_phase"]
            if phase not in PHASES:
                continue
            if labels[t]["step"] != t:
                raise ValueError(f"Incorrect label clock for {seed} at {t}")
            with np.load(folder / row["replay"]["path"] / f"step-{t:07}.npz") as frame:
                if not np.isclose(frame["time_s"], trace.times[t], rtol=0, atol=1e-5):
                    raise ValueError(f"Incorrect RGB timestamp for {seed} at {t}")
                for view in VIEWS:
                    bgr = cv2.imdecode(frame[view], cv2.IMREAD_COLOR)
                    columns[view].append(rgb_input(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            columns["q"].append(trace.states[t].astype(np.float32))
            columns["pose"].append(
                pose_target(geometry, trace.states[t], trace.paths["green"][t], trace.paths["red"][t])
            )
            columns["held"].append(grasped(labels[t]))
            columns["seed"].append(seed)
            columns["train"].append(row["split"] == "train")
            columns["near"].append(row["quadrant"] == 0)
            columns["phase"].append(PHASES.index(phase))
    if not columns:
        raise ValueError("No Tower grasp windows in the input dataset")
    return {name: np.stack(values) for name, values in columns.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    if args.stride < 1 or args.output.exists():
        parser.error("Use a positive stride and a fresh output file")
    cv2.setNumThreads(1)
    arrays = extract(args.dataset, args.stride)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_npz(args.output, arrays, compressed=False)
    for split in (True, False):
        mask = arrays["train"] == split
        print(
            "train" if split else "validation",
            int(mask.sum()),
            "frames,",
            len(np.unique(arrays["seed"][mask])),
            "layouts",
            flush=True,
        )


if __name__ == "__main__":
    main()
