"""SO-101 Robot Console submission entrypoint for Lift, Stack and Sort."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal

import numpy as np


def _resolve_repo_root() -> Path:
    override = os.environ.get("EMBODIED_PROJECT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "models" / "release.json").is_file() and (candidate / "src" / "embodied_project").is_dir():
            return candidate
    raise RuntimeError(
        "Could not locate Embodied-Project root. Set EMBODIED_PROJECT_ROOT=/path/to/Embodied-Project."
    )


REPO_ROOT = _resolve_repo_root()
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import importlib  # noqa: E402
import embodied_project.deployment.console as _console_mod  # noqa: E402

_console_mod = importlib.reload(_console_mod)
ConsolePolicyConfig = _console_mod.ConsolePolicyConfig
ConsolePolicyRunner = _console_mod.ConsolePolicyRunner

TASK_PROMPTS = {
    "lift": "lift the cube",
    "stack": "stack the red cube on the green cube",
    "sort": "sort the cubes by color",
}

TASK_HOMES = {
    "lift": {"right_arm": np.array([8.16, -89.46, 88.48, 71.62, 7.98, 22.41], dtype=np.float32)},
    "stack": {"right_arm": np.array([3.14, -93.87, 92.35, 71.37, 3.92, 22.72], dtype=np.float32)},
    "sort": {
        "left_arm": np.array([-4.34, -93.55, 91.68, 70.69, -2.18, 14.37], dtype=np.float32),
        "right_arm": np.array([8.83, -87.42, 89.96, 70.31, 3.60, 22.48], dtype=np.float32),
    },
}


@dataclass
class DummyPolicyConfig(ConsolePolicyConfig):
    policy_type: Literal["single_arm", "dual_arm"] = "single_arm"
    action_horizon: int = 1


class DummyPolicy(ConsolePolicyRunner):
    def __init__(self, config: DummyPolicyConfig | None = None):
        super().__init__(config=config or DummyPolicyConfig(), root=REPO_ROOT)


def _synthetic_observation(task: str) -> dict[str, Any]:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    if task == "sort":
        images = {"front": frame, "left_wrist": frame, "right_wrist": frame}
    else:
        images = {"front": frame, "wrist": frame}
    state = {side: pose.copy() for side, pose in TASK_HOMES[task].items()}
    state["arm"] = state["right_arm"]
    return {"images": images, "state": state, "prompt": TASK_PROMPTS[task]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("lift", "stack", "sort", "all"), default="all")
    parser.add_argument("--steps", type=int, default=5, help="Dry-run inference steps per task")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--no-normalized", action="store_true", help="Test console degree mode")
    args = parser.parse_args()

    tasks = ("lift", "stack", "sort") if args.task == "all" else (args.task,)
    for task in tasks:
        mode: Literal["single_arm", "dual_arm"] = "dual_arm" if task == "sort" else "single_arm"
        policy = DummyPolicy(DummyPolicyConfig(policy_type=mode, device=args.device))
        policy.reset()
        if not args.no_normalized:
            policy.enable_normalized()
        obs = _synthetic_observation(task)
        latencies_ms = []
        last_action = None
        for _ in range(max(1, args.steps)):
            t0 = time.perf_counter()
            last_action = policy.get_action(obs)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        print(
            f"[{task}] device={policy.device} units={'degrees' if args.no_normalized else 'normalized'} "
            f"shape={last_action.shape} step_ms(min/median/max)="
            f"{min(latencies_ms):.1f}/{float(np.median(latencies_ms)):.1f}/{max(latencies_ms):.1f} "
            f"first_row={np.round(last_action[0], 2).tolist()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
