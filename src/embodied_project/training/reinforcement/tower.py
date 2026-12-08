"""Train a contextual macro-action policy with Monte Carlo returns from native Tower episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from embodied_project.policy.tower import TowerPolicy, choose_option, image_features
from embodied_project.sim.envs.tower import TowerEnv
from embodied_project.sim.settings import SimulationConfig
from embodied_project.workspace import write_json


def initialize(checkpoint):
    global env, policy
    import cv2
    cv2.setNumThreads(1)
    cfg = SimulationConfig(state_only=True, enable_rendering=True, image_width=320, image_height=240,
                           wrist_camera_profile='course')
    env = TowerEnv(sim_config=cfg)
    policy = TowerPolicy(checkpoint)


def rollout(job):
    seed, option_id, option, clone = job[:4]
    region = job[4] if len(job) > 4 else None
    obs, _ = env.reset(seed=seed, options={'spawn_region': region} if region is not None else None)
    image = env.capture_images(('front',))['front']
    xy = image_features(image) @ policy.model['camera']
    if option is None:
        option = choose_option(policy.model, xy)
    commands = policy.plan(xy, obs['joint_position'][1], option, clone)
    action = obs['joint_position'].copy()
    grip = lift = flight = False
    elevation = 0.
    for steps, command in enumerate(commands, 1):
        action[1] = command
        _, _, done, truncated, info = env.step(action)
        m = info['task_metrics']
        grip |= bool(m['base_held'] and m['tower_intact'] and not m['touching_red'])
        lift |= m['stage'] in ('ready', 'flight', 'catch')
        flight |= bool(env.launch_upward and env.peak_gap >= env.task_config.minimum_toss_gap_m)
        if m['base_held'] and m['tower_intact']:
            elevation = max(elevation, m['clearance_m'])
        if done or truncated or m['stage'] == 'failed':
            break
    success = bool(m['success'])
    reward = .04 * grip + .08 * np.clip(elevation / .03, 0, 1) + .14 * lift + .14 * flight + .6 * success
    return dict(seed=seed, option=option_id, xy=xy.tolist(), reward=float(reward), steps=steps,
                grip=grip, lift=lift, flight=flight, success=success,
                reason=m['failure_reason'] or ('success' if success else 'exhausted'))


def actions():
    # radial and vertical offsets (m), grasp pitch (rad), fractional toss amplitude, jaw (rad).
    return np.array([
        [0, 0, 0, 0, 0], [0, 0, 0, -.17, 0], [0, 0, 0, -.32, 0],
        [0, 0, 0, .12, 0], [.004, 0, 0, -.12, 0], [-.004, 0, 0, -.12, 0],
        [0, -.003, 0, -.12, 0], [0, .003, 0, -.12, 0],
        [.004, .002, .20, -.12, 0], [.008, .002, .35, -.12, 0],
        [.008, .001, .52, -.16, 0], [.004, -.002, .34, -.12, 0],
        [.006, .004, .62, -.22, -.04], [.002, .001, -.12, -.12, 0],
        [0, 0, 0, -.12, -.07], [0, 0, 0, -.12, .07],
    ], dtype=float)


def fit(model, options, rows, width):
    return dict(**model, options=options, rollout_xy=np.array([r['xy'] for r in rows]),
                option_ids=np.array([r['option'] for r in rows]), returns=np.array([r['reward'] for r in rows]),
                width=width)


def counts(rows):
    return {key: sum(r[key] for r in rows) for key in ('success', 'lift', 'flight', 'steps')}


def execute(pool, path, jobs, worker=rollout):
    rows = []
    if path.exists():
        with path.open('rb+') as stream:
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b'\n'):
                    # A process interruption may leave the last append incomplete.
                    stream.seek(position)
                    stream.truncate()
                    break
                rows.append(json.loads(line))
    seen = {(r['seed'], r['option']) for r in rows}
    planned = {j[:2] for j in jobs}
    if len(seen) != len(rows) or len(planned) != len(jobs) or seen - planned:
        raise ValueError(f'Duplicate or unexpected episode in {path}')
    pending = [j for j in jobs if j[:2] not in seen]
    with path.open('a', encoding='utf8') as f:
        for row in pool.map(worker, pending, chunksize=4):
            f.write(json.dumps(row) + '\n')
            f.flush()
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--layouts', type=int, default=192)
    parser.add_argument('--dev', type=int, default=80)
    parser.add_argument('--test', type=int, default=192)
    args = parser.parse_args()
    out = args.out
    start = time.monotonic()
    with np.load(out / 'bc.npz') as data:
        model = dict(data)
    options = actions()
    plan = dict(layouts=args.layouts, dev=args.dev, test=args.test, train_start=100000, dev_start=200000,
                test_start=300000, options=options.tolist(), widths_m=[.008, .016, .026])
    if (out / 'plan.json').exists() and json.loads((out / 'plan.json').read_bytes()) != plan:
        raise ValueError('Use a separate output directory for a different plan')
    write_json(out / 'plan.json', plan)
    if min(args.layouts, args.dev, args.test, args.workers) < 1 or max(args.layouts, args.dev) > 100000:
        parser.error('Invalid layout count, worker count or overlapping splits')
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(out / 'bc.npz',)) as pool:
        jobs = [(s, i, a, True) for s in range(100000, 100000 + args.layouts) for i, a in enumerate(options)]
        rows = execute(pool, out / 'train.jsonl', jobs)
        dev_scores = {}
        for width in plan['widths_m']:
            candidate = fit(model, options, rows, width)
            file = out / f'dev-{width}.npz'
            np.savez_compressed(file, **candidate)
            with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(file,)) as scoring:
                dev = execute(scoring, out / f'dev-{width}.jsonl',
                              [(200000+s, 0, None, True) for s in range(args.dev)])
            dev_scores[width] = counts(dev)
    width = max(dev_scores, key=lambda key: (dev_scores[key]['success'], dev_scores[key]['lift']))
    np.savez_compressed(out / 'policy.npz', **fit(model, options, rows, width))
    jobs = [(300000+s, i, option, clone) for s in range(args.test)
            for i, option, clone in [(0, np.zeros(5), False), (1, np.zeros(5), True), (2, None, True)]]
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(out / 'policy.npz',)) as pool:
        test = execute(pool, out / 'test.jsonl', jobs)
    names = ['script', 'bc', 'rl']
    report = dict(dev=dev_scores, selected_width_m=width, train=counts(rows), train_episodes=len(rows),
                  test_layouts=args.test, test={n: counts([r for r in test if r['option'] == i])
                                               for i, n in enumerate(names)}, seconds=time.monotonic()-start)
    write_json(out / 'metrics.json', report)
    print(report)


if __name__ == '__main__':
    main()
