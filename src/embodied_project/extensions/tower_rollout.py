"""Shared native-camera rollouts for the Tower extension, evaluation and learning."""
import cv2
import torch

from embodied_project.policy.tower import TowerPolicy
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from embodied_project.sim.envs.tower import TowerEnv
from embodied_project.sim.observation_conditions import scene_record
from embodied_project.sim.settings import SimulationConfig


def initialize(base):
    global env, mounts, policy
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    env = TowerEnv(sim_config=SimulationConfig(enable_rendering=True, state_only=True, image_width=640,
                                              image_height=480, wrist_camera_profile='course'))
    mounts = {key: camera.local_pose for key, camera in env.cameras.items()}
    policy = TowerPolicy(base)


def reset_scene(env, mounts, seed, targeted, condition):
    effects = scene_record('tower', seed, condition)
    for name, camera in env.cameras.items():
        camera.local_pose = mounts[name]
    apply_mounts(env, effects['mounts'])
    options = {'spawn_region': [[0., 0.], [.5, .5]]} if targeted else None
    obs, info = env.reset(seed=seed, options=options)
    return obs, info, effects


@torch.inference_mode()
def episode(job):
    seed, near, condition = job
    obs, info, effects = reset_scene(env, mounts, seed, near, condition)
    xy = info['task_metrics']['green_position_m'][:2]
    policy.reset()
    lift = flight = grip = False
    clearance = 0.
    for step in range(env.max_episode_steps):
        cameras = policy.required_cameras
        if cameras:
            obs['images'] = env.capture_images(cameras)
            obs = image_observation(obs, effects['images'])
        obs, _, done, truncated, info = env.step(policy(obs))
        m = info['task_metrics']
        held = m['base_held'] and m['tower_intact'] and not m['touching_red']
        grip |= bool(held)
        if held:
            clearance = max(clearance, m['clearance_m'])
        lift |= m['stage'] in ('ready', 'flight', 'catch')
        flight |= bool(env.launch_upward and env.peak_gap >= env.task_config.minimum_toss_gap_m)
        if done or truncated or m['stage'] == 'failed':
            break
    success = bool(m['success'])
    reward = .04*grip + .08*min(clearance/.03, 1.) + .14*lift + .14*flight + .6*success
    return dict(seed=seed, targeted=near, near=bool(xy[0]<.226 and xy[1]<0), estimate=policy.xy.tolist(),
                lift=bool(lift), flight=bool(flight), condition=condition, success=success,
                reason=m['failure_reason'] or ('success' if success else 'time_limit'),
                steps=step+1, reward=float(reward))
