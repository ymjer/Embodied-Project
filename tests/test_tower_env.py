import gymnasium as gym
import numpy as np
import sapien

from embodied_project.sim.envs.tower import TowerTaskConfig
from embodied_project.rig import CENTER_CELL


def test_preassembled_tower_starts_supported_and_still_requires_a_toss():
    with gym.make("SO101Tower-v0", task_config=TowerTaskConfig(max_episode_steps=20)) as env:
        starts = []
        for seed in (0, 1, 0):
            obs, info = env.reset(seed=seed)
            m = info["task_metrics"]
            assert m["stage"] == "pick" and m["in_target"] and m["stack_supported"]
            assert not m["robot_contact"] and not m["success"]
            np.testing.assert_allclose(m["red_position_m"] - m["green_position_m"], [0, 0, 0.03], atol=1e-4)
            starts.append(m["green_position_m"])
        np.testing.assert_allclose(starts[0], starts[2], atol=1e-5)
        assert not np.allclose(starts[0], starts[1])
        for _ in range(20):
            _, reward, done, timeout, info = env.step(obs["joint_position"])
            assert not done and reward == 0
        m = info["task_metrics"]
        assert timeout and m["tower_intact"] and m["stage"] == "pick"


def test_tower_can_cross_initial_cell_edge_but_not_lateral_limit():
    with gym.make("SO101Tower-v0") as env:
        obs, _ = env.reset(seed=0, options={"spawn_region": [[0.99, 0.5], [0.99, 0.5]]})
        base = env.unwrapped
        for distance, expected_stage in ((0.004, "pick"), (0.025, "failed")):
            for cube in (base.green_cube, base.red_cube):
                pose = cube.pose
                point = pose.p.copy()
                point[0] = base.lift_origin[0] + distance
                cube.set_pose(sapien.Pose(point, pose.q))
            _, reward, _, _, info = env.step(obs["joint_position"])
            m = info["task_metrics"]
            assert m["green_position_m"][0] + base.task_config.cube_half_size_m > CENTER_CELL[1]
            assert not m["in_target"] and m["tower_intact"] and reward == 0
            assert m["stage"] == expected_stage
        assert m["failure_reason"] == "lateral_shift"
