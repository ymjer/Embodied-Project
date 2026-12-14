"""Contract and end-to-end integration tests for the SO-101 real-robot console bridge."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from embodied_project.data.adapters import JointCalibration
from embodied_project.deployment.console import (
    ConsolePolicyConfig,
    ConsolePolicyRunner,
    adapt_calibration,
    clamp_console_targets,
    lerobot_arm_calibration,
    load_arm_or_task_calibration,
    resolve_console_task,
)
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT

CONSOLE_ROOT = PROJECT_ROOT / "course" / "robot_console"
CONSOLE_SCRIPTS = CONSOLE_ROOT / "scripts"
SUBMISSION_FILE = CONSOLE_ROOT / "dummy_eval.py"


def _load_console_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(CONSOLE_SCRIPTS))
    spec_rc = importlib.util.spec_from_file_location("_test_robot_console", CONSOLE_SCRIPTS / "robot_console.py")
    rc = importlib.util.module_from_spec(spec_rc)
    spec_rc.loader.exec_module(rc)

    spec_sim = importlib.util.spec_from_file_location(
        "_test_console_simulation", CONSOLE_SCRIPTS / "console_simulation.py"
    )
    csim = importlib.util.module_from_spec(spec_sim)
    spec_sim.loader.exec_module(csim)
    return rc, csim


def test_lerobot_calibration_matches_nominal_sim_configs():
    ref_dir = PROJECT_ROOT / "course/track1_details/track1_reference_scripts/calibration/robot_joints"
    right_json = json.loads((ref_dir / "eai-robot-right-follower-arm.json").read_text(encoding="utf-8"))
    scale_r, offset_r = lerobot_arm_calibration(right_json)
    nominal_lift = JointCalibration.from_file(PROJECT_ROOT / "configs/calibration/lift-sim-nominal.json", TASKS["lift"])
    np.testing.assert_allclose(scale_r, nominal_lift.scale, rtol=0, atol=1e-12)
    np.testing.assert_allclose(offset_r, nominal_lift.offset, rtol=0, atol=1e-12)

    loaded_single = load_arm_or_task_calibration(
        "lift", root=PROJECT_ROOT, calibration=ref_dir / "eai-robot-right-follower-arm.json"
    )
    np.testing.assert_allclose(loaded_single.scale, nominal_lift.scale, rtol=0, atol=1e-12)
    np.testing.assert_allclose(loaded_single.offset, nominal_lift.offset, rtol=0, atol=1e-12)

    nominal_sort = JointCalibration.from_file(PROJECT_ROOT / "configs/calibration/sort-sim-nominal.json", TASKS["sort"])
    loaded_dual = load_arm_or_task_calibration(
        "sort",
        root=PROJECT_ROOT,
        left_calibration=ref_dir / "eai-robot-bi-follower_left.json",
        right_calibration=ref_dir / "eai-robot-bi-follower_right.json",
    )
    np.testing.assert_allclose(loaded_dual.scale, nominal_sort.scale, rtol=0, atol=1e-12)
    np.testing.assert_allclose(loaded_dual.offset, nominal_sort.offset, rtol=0, atol=1e-12)


def test_adapt_calibration_preserves_physical_radians_across_normalized_and_degree_modes():
    layout = TASKS["sort"]
    base = JointCalibration.from_file(PROJECT_ROOT / "configs/calibration/sort-sim-nominal.json", layout)
    # Simulated live follower spans (from console_simulation.py) converted to degrees per normalized unit.
    live_scales = {
        "left_arm": np.r_[np.array([2559, 2369, 2214, 2273, 4095], dtype=float) * (360.0 / 4095.0 / 200.0), 1.0],
        "right_arm": np.r_[np.array([2558, 2318, 2227, 2380, 4095], dtype=float) * (360.0 / 4095.0 / 200.0), 1.0],
    }
    cal_norm_live = adapt_calibration(base, layout, normalized=True, scales=live_scales)
    cal_deg = adapt_calibration(base, layout, normalized=False)

    q_rad = np.array([-0.18, -1.45, 1.32, 1.15, -0.05, 0.42, 0.14, -1.52, 1.38, 1.21, 0.11, 0.25], dtype=np.float32)
    cmd_deg = cal_deg.from_radians(q_rad)
    cmd_norm_live = cal_norm_live.from_radians(q_rad)

    # On the live follower, degree reading == normalized reading * scale for joints 0..4, and identical % for gripper.
    recovered_deg = cmd_norm_live.copy()
    recovered_deg[:5] *= live_scales["left_arm"][:5]
    recovered_deg[6:11] *= live_scales["right_arm"][:5]
    np.testing.assert_allclose(recovered_deg, cmd_deg, rtol=0, atol=1e-4)
    np.testing.assert_allclose(cal_deg.to_radians(cmd_deg), q_rad, rtol=0, atol=1e-5)
    np.testing.assert_allclose(cal_norm_live.to_radians(cmd_norm_live), q_rad, rtol=0, atol=1e-5)


def test_task_routing_and_clamping():
    assert resolve_console_task("single_arm", "lift the cube") == "lift"
    assert resolve_console_task("single_arm", "lift up the red cube") == "lift"
    assert resolve_console_task("single_arm", "Stack the red cube on the green cube") == "stack"
    assert resolve_console_task("dual_arm", "sort the cubes by color") == "sort"
    assert resolve_console_task("dual_arm", "") == "sort"
    with pytest.raises(ValueError, match="dual_arm"):
        resolve_console_task("single_arm", "sort the cubes by color")

    raw = np.array([[-150.0, 150.0, 0.0, 0.0, 200.0, -5.0]], dtype=np.float32)
    clamped_deg = clamp_console_targets(raw, TASKS["lift"], normalized=False)
    np.testing.assert_array_equal(clamped_deg, np.array([[-110.0, 100.0, 0.0, 0.0, 163.0, 0.0]], dtype=np.float32))


def test_policy_adapter_and_pacing_across_tasks(monkeypatch):
    rc, csim = _load_console_modules(monkeypatch)
    adapter = rc.PolicyFileAdapter(SUBMISSION_FILE)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    for task_name in ("lift", "stack", "sort"):
        task = rc.TASKS[task_name]
        for normalized in (True, False):
            adapter.reset(task_name, normalized=normalized)
            if normalized and task_name in ("stack", "sort"):
                scales = {
                    side: rc.normalized_scale(csim.SIMULATED_SPANS[side])
                    for side in task.homes
                }
                adapter.set_normalized_scales(scales)
            obs = {
                "images": {cam: frame for cam in task.camera_roles},
                "state": {side: np.asarray(pose, dtype=np.float32) for side, pose in task.homes.items()},
                "task": {"name": task_name, "prompt": task.prompt},
            }
            width = 12 if task_name == "sort" else 6
            for _ in range(4):
                act = adapter.get_action(obs, strict=True)
                assert act.shape == (width,) and np.isfinite(act).all()


def test_headless_console_simulation_check_and_short_run(monkeypatch):
    rc, csim = _load_console_modules(monkeypatch)
    monkeypatch.setattr(rc, "TASK_RUN_SECONDS", 0.35)
    recordings = PROJECT_ROOT / "datasets" / "eai"
    if not (recordings / "lift/videos/observation.images.front/chunk-000/file-000.mp4").is_file():
        recordings = CONSOLE_ROOT / "data" / "eai"
        tasks = ("lift",)
    else:
        tasks = ("lift", "stack", "sort")

    for task_name in tasks:
        sim = csim.ConsoleSimulation(recordings)
        ctrl = rc.Controller({}, {}, submission=SUBMISSION_FILE, simulation=sim, normalized=True)
        assert rc.run_headless(ctrl, "reset", task_name) == 0

        sim = csim.ConsoleSimulation(recordings)
        ctrl = rc.Controller({}, {}, submission=SUBMISSION_FILE, simulation=sim, normalized=True)
        assert rc.run_headless(ctrl, "run", task_name) == 0
        for av in ctrl.action_values.values():
            assert np.isfinite(av.raw).all() and np.allclose(av.raw, av.limited, atol=1e-4)
