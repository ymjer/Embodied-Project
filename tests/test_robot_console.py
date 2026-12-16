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
    _LiftGraspStackController,
    adapt_calibration,
    apply_gripper_squeeze,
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


def test_lerobot_calibration_matches_nominal_sim_configs(monkeypatch):
    monkeypatch.setenv("EMBODIED_AUTO_LEROBOT_CAL", "0")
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


def _is_real_mp4(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 1024 and not path.read_bytes()[:40].startswith(
        b"version https://git-lfs.github.com/spec/v1"
    )


def test_headless_console_simulation_check_and_short_run(monkeypatch):
    rc, csim = _load_console_modules(monkeypatch)
    monkeypatch.setattr(rc, "TASK_RUN_SECONDS", 0.35)
    recordings = PROJECT_ROOT / "datasets" / "eai"
    if _is_real_mp4(recordings / "lift/videos/observation.images.front/chunk-000/file-000.mp4"):
        tasks = ("lift", "stack", "sort")
    elif _is_real_mp4(CONSOLE_ROOT / "data/eai/lift/videos/observation.images.front/chunk-000/file-000.mp4"):
        recordings = CONSOLE_ROOT / "data" / "eai"
        tasks = ("lift",)
    else:
        pytest.skip("LFS simulation videos are not fetched in this checkout")

    for task_name in tasks:
        sim = csim.ConsoleSimulation(recordings)
        ctrl = rc.Controller({}, {}, submission=SUBMISSION_FILE, simulation=sim, normalized=True)
        assert rc.run_headless(ctrl, "reset", task_name) == 0

        sim = csim.ConsoleSimulation(recordings)
        ctrl = rc.Controller({}, {}, submission=SUBMISSION_FILE, simulation=sim, normalized=True)
        assert rc.run_headless(ctrl, "run", task_name) == 0
        for av in ctrl.action_values.values():
            assert np.isfinite(av.raw).all() and np.allclose(av.raw, av.limited, atol=1e-4)


def test_auto_lerobot_calibration_discovery(tmp_path, monkeypatch):
    ref_dir = PROJECT_ROOT / "course/track1_details/track1_reference_scripts/calibration/robot_joints"
    rf = json.loads((ref_dir / "eai-robot-right-follower-arm.json").read_text(encoding="utf-8"))
    lf = json.loads((ref_dir / "eai-robot-bi-follower_left.json").read_text(encoding="utf-8"))
    rf["gripper"]["range_min"] = 1799
    rf["gripper"]["range_max"] = 3529
    rf["shoulder_pan"]["range_min"] = 700
    lf["shoulder_pan"]["range_min"] = 762
    lf["shoulder_pan"]["range_max"] = 3317
    (tmp_path / "so101_rf.json").write_text(json.dumps(rf), encoding="utf-8")
    (tmp_path / "so101_lf.json").write_text(json.dumps(lf), encoding="utf-8")

    monkeypatch.setenv("EMBODIED_AUTO_LEROBOT_CAL", "1")
    nominal_sort = JointCalibration.from_file(PROJECT_ROOT / "configs/calibration/sort-sim-nominal.json", TASKS["sort"])
    auto_sort = load_arm_or_task_calibration("sort", root=PROJECT_ROOT, lerobot_cal_dir=tmp_path)

    # Left arm adopts all 6 joints from so101_lf.json
    lf_scale, lf_offset = lerobot_arm_calibration(lf)
    np.testing.assert_allclose(auto_sort.scale[:6], lf_scale, rtol=0, atol=1e-12)
    np.testing.assert_allclose(auto_sort.offset[:6], lf_offset, rtol=0, atol=1e-12)

    # Right arm preserves nominal joints 0..4 and adopts live gripper (joint 5)
    rf_scale, rf_offset = lerobot_arm_calibration(rf)
    np.testing.assert_allclose(auto_sort.scale[6:11], nominal_sort.scale[6:11], rtol=0, atol=1e-12)
    np.testing.assert_allclose(auto_sort.offset[6:11], nominal_sort.offset[6:11], rtol=0, atol=1e-12)
    np.testing.assert_allclose(auto_sort.scale[11], rf_scale[5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(auto_sort.offset[11], rf_offset[5], rtol=0, atol=1e-12)

    # Env flag cleanly disables auto-discovery
    monkeypatch.setenv("EMBODIED_AUTO_LEROBOT_CAL", "0")
    disabled = load_arm_or_task_calibration("sort", root=PROJECT_ROOT, lerobot_cal_dir=tmp_path)
    np.testing.assert_allclose(disabled.scale, nominal_sort.scale, rtol=0, atol=1e-12)
    np.testing.assert_allclose(disabled.offset, nominal_sort.offset, rtol=0, atol=1e-12)


def test_apply_gripper_squeeze_smooth_ramp():
    cmd_open = np.array([[0, 0, 0, 0, 0, 0.95], [0, 0, 0, 0, 0, 0.78]], dtype=np.float32)
    out_open = apply_gripper_squeeze(cmd_open, [0, 1], right_squeeze_rad=0.22, left_squeeze_rad=0.30)
    np.testing.assert_allclose(out_open, cmd_open, atol=1e-6)

    cmd_close = np.array([[0, 0, 0, 0, 0, 0.09], [0, 0, 0, 0, 0, 0.09]], dtype=np.float32)
    out_close = apply_gripper_squeeze(cmd_close, [0, 1], right_squeeze_rad=0.22, left_squeeze_rad=0.30)
    np.testing.assert_allclose(out_close[0, 5], 0.09 - 0.30, atol=1e-6)
    np.testing.assert_allclose(out_close[1, 5], 0.09 - 0.22, atol=1e-6)

    cmd_mid = np.array([[0, 0, 0, 0, 0, 0.325], [0, 0, 0, 0, 0, 0.325]], dtype=np.float32)
    out_mid = apply_gripper_squeeze(cmd_mid, [0, 1], right_squeeze_rad=0.22, left_squeeze_rad=0.30)
    np.testing.assert_allclose(out_mid[0, 5], 0.325 - 0.15, atol=1e-6)
    np.testing.assert_allclose(out_mid[1, 5], 0.325 - 0.11, atol=1e-6)


def test_real_robot_stack_and_sort_controller_modes(monkeypatch):
    monkeypatch.setenv("EMBODIED_AUTO_LEROBOT_CAL", "0")
    monkeypatch.setenv("EMBODIED_STACK_USE_LIFT_GRASP", "1")
    monkeypatch.setenv("EMBODIED_SORT_DIRECT", "1")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Stack reuses Lift grasp and guarantees release transition
    stack_runner = ConsolePolicyRunner(ConsolePolicyConfig(policy_type="single_arm", device="cpu"), root=PROJECT_ROOT)
    stack_runner.reset()
    stack_runner.enable_normalized()
    obs_stack = {
        "images": {"front": frame, "wrist": frame},
        "state": {"right_arm": np.array([3.14, -93.87, 92.35, 71.37, 3.92, 22.72], dtype=np.float32)},
        "prompt": "stack the red cube on the green cube",
    }
    first = stack_runner.get_action(obs_stack)
    assert first.shape == (1, 6) and np.isfinite(first).all()
    assert type(stack_runner._controller).__name__ == "_LiftGraspStackController"
    # Drive placement moves directly to verify wrist-steady open & retreat
    ctrl = stack_runner._controller
    ctrl._green_xy = np.array([0.226, -0.179], dtype=np.float64)
    ctrl._plan_place(ctrl._last_cmd[1].copy(), {"images": {"front": frame}})
    ctrl._stage = "place"
    seen = []
    open_wrist_poses = []
    for _ in range(110):
        st = ctrl._stage
        mv = ctrl._place_moves[ctrl._place_idx][0] if st == "place" and ctrl._place_idx < len(ctrl._place_moves) else st
        cmd = ctrl({"joint_position": np.zeros((2, 6), dtype=np.float32), "images": {"front": frame, "right_wrist": frame}})
        if not seen or seen[-1] != mv:
            seen.append(mv)
        if mv == "open":
            open_wrist_poses.append(cmd[1, :5].copy())
    assert seen[:5] == ["carry", "lower", "open", "retreat", "hold"]
    assert all(np.allclose(p, open_wrist_poses[0], atol=1e-6) for p in open_wrist_poses)
    assert cmd[1, 5] >= 0.94

    # Sort direct mode disables sim-only pickup_guard, fast_handoff, and guarded_stages
    sort_runner = ConsolePolicyRunner(ConsolePolicyConfig(policy_type="dual_arm", device="cpu"), root=PROJECT_ROOT)
    assert sort_runner._controller.pickup_guard is None
    assert sort_runner._controller.planner.fast_handoff is False
    assert sort_runner._controller.planner.guarded_stages is False

    # Disabling EMBODIED_SORT_DIRECT restores original controller cleanly without cache collision
    monkeypatch.setenv("EMBODIED_SORT_DIRECT", "0")
    sort_orig = ConsolePolicyRunner(ConsolePolicyConfig(policy_type="dual_arm", device="cpu"), root=PROJECT_ROOT)
    assert sort_orig._controller.pickup_guard is not None
    assert sort_orig._controller.planner.fast_handoff is True
    assert sort_orig._controller.planner.guarded_stages is True


def test_release_files_match_manifest_and_git_index_without_lfs():
    import hashlib
    import subprocess

    rel = json.loads((PROJECT_ROOT / "models/release.json").read_text(encoding="utf-8"))
    for name, expected in rel["files"].items():
        data = (PROJECT_ROOT / name).read_bytes()
        assert not data.startswith(b"version https://git-lfs.github.com/spec/v1"), f"LFS pointer: {name}"
        assert hashlib.sha256(data).hexdigest() == expected, f"Working tree SHA256 mismatch: {name}"
    if (PROJECT_ROOT / ".git").exists():
        for name, expected in rel["files"].items():
            blob = subprocess.check_output(["git", "show", f":{name}"], cwd=PROJECT_ROOT)
            assert hashlib.sha256(blob).hexdigest() == expected, f"Git index SHA256 mismatch (line endings?): {name}"
