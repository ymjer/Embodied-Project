"""Paired native-course RGB evaluation of the cloned and reinforcement-trained tower policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from embodied_project.policy.tower import TowerPolicy
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from embodied_project.sim.envs.tower import TowerEnv
from embodied_project.sim.observation_conditions import scene_record
from embodied_project.sim.settings import SimulationConfig
from embodied_project.training.reinforcement.tower import counts, execute
from embodied_project.workspace import write_json


def initialize(root):
    global env, policy, mounts
    cv2.setNumThreads(1)
    cfg = SimulationConfig(enable_rendering=True, state_only=True, image_width=640, image_height=480,
                           wrist_camera_profile='course')
    env = TowerEnv(sim_config=cfg)
    mounts = {k: c.local_pose for k,c in env.cameras.items()}
    policy = [TowerPolicy(root/'bc-calibrated.npz'), TowerPolicy(root/'release.npz')]


def episode(job):
    seed, option = job
    actor = policy[option % 2]
    condition = 'strong' if option >= 2 else 'normal'
    effects = scene_record('tower', seed, condition)
    for name, pose in mounts.items():
        env.cameras[name].local_pose = pose
    apply_mounts(env, effects['mounts'])
    obs, info = env.reset(seed=seed)
    truth = info['task_metrics']['green_position_m'][:2].tolist()
    actor.reset()
    lift = flight = False
    for step in range(1, env.max_episode_steps + 1):
        obs['images'] = env.capture_images(actor.required_cameras)
        obs = image_observation(obs, effects['images'])
        action = actor(obs)
        obs, _, done, truncated, info = env.step(action)
        m = info['task_metrics']
        lift |= m['stage'] in ('ready', 'flight', 'catch')
        flight |= bool(env.launch_upward and env.peak_gap >= env.task_config.minimum_toss_gap_m)
        if done or truncated or m['stage'] == 'failed':
            break
    return dict(seed=seed, option=option, condition=condition, xy=truth, estimate=actor.xy.tolist(),
                steps=step, lift=lift, flight=flight, success=bool(m['success']),
                reason=m['failure_reason'] or ('success' if m['success'] else 'time_limit'))


def paired(rows, condition):
    groups = [sorted([r for r in rows if r['condition']==condition and r['option']%2==i],
                     key=lambda r:r['seed']) for i in (0,1)]
    if [r['seed'] for r in groups[0]] != [r['seed'] for r in groups[1]]:
        raise ValueError('Unpaired evaluation layouts')
    bc, rl = (np.asarray([r['success'] for r in group], dtype=int) for group in groups)
    difference = rl - bc
    rng = np.random.default_rng(822)
    boot = rng.choice(difference, (10000,len(difference)), replace=True).mean(axis=1)
    quadrants = [[], [], [], []]
    for row in groups[1]:
        x, y = row['xy']
        quadrants[int(x >= .226) + 2 * int(y >= 0)].append(row)
    return dict(bc=counts(groups[0]), rl=counts(groups[1]), gained=int(sum(difference>0)),
                lost=int(sum(difference<0)), difference_pp=100*difference.mean(),
                paired_ci95_pp=np.percentile(boot*100,[2.5,97.5]).tolist(),
                quadrants=[dict(layouts=len(group), **counts(group)) for group in quadrants])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    for source, target in [('bc','bc-calibrated'), ('deployed','release')]:
        with np.load(args.root/(source+'.npz')) as base, np.load(args.root/'camera.npz') as camera:
            np.savez_compressed(args.root/(target+'.npz'), **dict(base), **dict(camera))
    plan = dict(seed_start=940000, layouts=512, resolution=[640,480], control_hz=20, physics_hz=240,
                profiles=['native_course_rgb_nominal_v1','native_course_rgb_full_v1'])
    write_json(args.root/'course_plan.json', plan)
    jobs = [(s, i) for s in range(940000, 940512) for i in range(4)]
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.root,)) as pool:
        ledger = args.root/'course.jsonl'
        rows = execute(pool, ledger, jobs, episode)
        # Earlier experiment ledgers could end with the motion program. Score
        # those layouts through the environment horizon with the final command held.
        short = [i for i, r in enumerate(rows) if r['reason'] == 'exhausted']
        if short:
            replay = [(rows[i]['seed'], rows[i]['option']) for i in short]
            for i, result in zip(short, pool.map(episode, replay, chunksize=4), strict=True):
                rows[i] = result
            pending = ledger.with_suffix('.pending')
            pending.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
            pending.replace(ledger)
    write_json(args.root/'course.json', dict(plan=plan, normal=paired(rows,'normal'), strong=paired(rows,'strong')))


if __name__ == '__main__':
    main()
