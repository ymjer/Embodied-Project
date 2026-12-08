"""Integration checks for the optional keyboard demonstrations."""
import gymnasium as gym
import pytest

import embodied_project.sim
import sapien

keyboard_demo = pytest.importorskip("embodied_project.extensions.keyboard.demo")


def test_lift_preassembled_tower_toss_and_catch_with_joint_targets():
    with gym.make("SO101Tower-v0") as env:
        obs, info = env.reset(seed=keyboard_demo.DEMOS["tower"].seed)
        assert env.observation_space.contains(obs)
        stages = [info["task_metrics"]["stage"]]
        for _, target in keyboard_demo.demonstration(obs["joint_position"], "tower"):
            _, reward, done, timeout, info = env.step(target)
            m = info["task_metrics"]
            if m["stage"] != stages[-1]:
                stages.append(m["stage"])
            if m["stage"] in ("hold", "ready", "flight", "catch"):
                assert m["clearance_m"] >= env.unwrapped.task_config.lift_clearance_m
                assert not m["touching_red"] and m["in_target"]
                assert m["base_held"]
            if m["stage"] != "catch":
                assert not done and not reward
            if done or timeout:
                break
        assert stages == ["pick", "hold", "ready", "flight", "catch"]
        assert m["lift_hold_steps"] == m["success_streak"] == 20
        assert m["peak_toss_gap_m"] >= env.unwrapped.task_config.minimum_toss_gap_m
        assert m["air_time_s"] > 0 and m["tower_intact"] and m["stable"]
        assert done and not timeout and reward == 1
        assert m["in_target"] and m["robot_contact"]


def test_losing_top_cube_interrupts_hold_and_reset_clears_progress():
    with gym.make("SO101Tower-v0") as env:
        obs, _ = env.reset(seed=keyboard_demo.DEMOS["tower"].seed)
        for _, target in keyboard_demo.demonstration(obs["joint_position"], "tower"):
            _, _, _, _, info = env.step(target)
            if info["task_metrics"]["stage"] == "ready":
                break
        assert env.unwrapped.stage == "ready"
        env.unwrapped.red_cube.set_pose(sapien.Pose([0.22, 0.18, 0.015]))
        _, _, done, _, info = env.step(target)
        assert info["task_metrics"]["stage"] == "failed" and not done
        assert info["task_metrics"]["success_streak"] == 0
        _, info = env.reset(seed=4)
        assert info["task_metrics"]["stage"] == "pick"
        assert info["task_metrics"]["air_time_s"] == info["task_metrics"]["lift_hold_steps"] == 0


@pytest.mark.parametrize("task", ["stack", "sort"])
def test_seed_zero_placement_via_joint_targets(task):
    with gym.make(f"SO101{task.title()}-v0") as env:
        obs, _ = env.reset(seed=0)
        for _, action in keyboard_demo.demonstration(obs["joint_position"], task):
            _, reward, done, timeout, info = env.step(action)
            if done or timeout:
                break
        assert done and not timeout and reward == 1
        metrics = info["task_metrics"]
        assert metrics["stable"] and not metrics["robot_contact"]
        assert metrics["success_streak"] == env.unwrapped.task_config.success_hold_steps
        if task == "stack":
            assert metrics["stack_supported"] and metrics["center_offset_m"] <= 0.006
        else:
            assert metrics["red_in_target"] and metrics["green_in_target"]
