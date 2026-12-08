"""Audit successful Tower demonstrations for behavioral cloning and measure phase coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from embodied_project.data.sources import open_dataset
from embodied_project.replay import Replay
from embodied_project.workspace import write_json


def verify_episode(root, row):
    folder = root / row["directory"]
    trace = open_dataset(folder / row["trajectory"], task="tower").read_episode(row["episode_id"])
    labels = json.loads((folder / row["labels"]).read_bytes())
    replay = Replay(folder, row["episode_id"])
    count = len(trace.times)
    assert count == len(labels) == row["steps"] + 1
    assert replay.steps == tuple(range(count)) and replay.cameras == ("front", "right_wrist")
    assert trace.metadata["seed"] == row["seed"] and trace.metadata["fps"] == replay.fps == 20
    assert trace.states.shape == (count, 6)
    assert trace.actions.shape == trace.executed.shape == (count - 1, 6)
    assert all(np.isfinite(a).all() for a in (trace.states, trace.actions, trace.executed))
    assert np.allclose(np.diff(trace.times), .05, rtol=0, atol=1e-7)
    assert trace.rewards[-1] == 1 and trace.terminated[-1] and not trace.truncated.any()
    assert not trace.rewards[:-1].any() and not trace.terminated[:-1].any()
    assert labels[0]["incoming_phase"] is None
    assert labels[-1]["success"] and labels[-1]["stage"] == "catch" and labels[-1]["success_streak"] >= 20
    assert labels[-1]["peak_toss_gap_m"] >= .008 and labels[-1]["lift_hold_steps"] >= 20
    phases = Counter()
    for k in replay.steps:
        frame = replay.read(k)
        assert np.isclose(frame.time_s, trace.times[k], rtol=0, atol=1e-7)
        assert labels[k]["step"] == k
        assert all(image.mode == "RGB" and image.size == (320, 240) and
                   any(hi > lo for lo, hi in image.getextrema()) for image in frame.images.values())
        if k:
            phases[labels[k]["incoming_phase"]] += 1
    assert phases["上颠"] > 0 and phases["回落接块"] > 0
    return dict(seed=row["seed"], frames=count, phases=dict(phases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--follow", action="store_true", help="Verify committed episodes while collection is running.")
    args = parser.parse_args()
    root = args.root
    verified = {}
    if args.follow:
        visited = set()
        while not (root / "summary.json").exists():
            for path in sorted((root / "attempts").glob("*.json")):
                if path not in visited:
                    row = json.loads(path.read_bytes())
                    if row["success"]:
                        verified[row["episode_id"]] = verify_episode(root, row)
                    visited.add(path)
            if not (root / "summary.json").exists():
                time.sleep(5)
    plan = json.loads((root / "plan.json").read_bytes())
    attempts = [json.loads(p.read_bytes()) for p in (root / "attempts").glob("*.json")]
    assert len(attempts) == len({row["seed"] for row in attempts})
    positions = {tuple(round(x, 6) for x in row["green_xy_m"]) for row in attempts}
    assert len(positions) == len(attempts)
    report = {}
    for split, target in plan["sizes"].items():
        manifest = json.loads((root / split / "manifest.json").read_bytes())
        recorded = open_dataset(root / split, task="tower")
        rows = [r for r in attempts if r["split"] == split]
        assert len(manifest) == target and all(row["success"] and row["directory"] == split for row in manifest)
        ids = {r["episode_id"] for r in rows if r["success"]}
        assert ids == set(recorded.episodes) == {row["episode_id"] for row in manifest}
        quadrants = Counter(row["quadrant"] for row in manifest)
        assert all(quadrants[q] == target // 4 + (q < target % 4) for q in range(4))
        for row in rows:
            folder = root / row["directory"]
            assert (folder / row["trajectory"]).is_file() and (folder / row["labels"]).is_file()
            assert (folder / row["replay"]["path"] / "scene.npz").is_file()
        phases = Counter()
        frames = 0
        for row in manifest:
            item = verified.get(row["episode_id"]) or verify_episode(root, row)
            frames += item["frames"]
            phases.update(item["phases"])
        report[split] = dict(attempts=len(rows), successes=len(manifest), quadrants=dict(quadrants),
                             quadrant_attempts=dict(Counter(r["quadrant"] for r in rows)),
                             frames=frames, transitions=sum(phases.values()), phases=dict(phases),
                             failures=dict(Counter(r["reason"] for r in rows if not r["success"])))
        print(split, report[split], flush=True)
    write_json(root / "verification.json", report)


if __name__ == "__main__":
    main()
