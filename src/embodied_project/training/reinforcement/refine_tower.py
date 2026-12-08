"""Expand lift options, then learn a second decision from the measured pre-launch state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from embodied_project.policy.tower import LAUNCH_STEP, adjust_launch, launch_context
from embodied_project.training.reinforcement import tower as trainer
from embodied_project.workspace import write_json


def lift_options():
    # Decouple the grasp and elevated reach near the wrist limit. Last two values
    # change the radial target and pitch only once the gripper has closed.
    return np.array([
        [0,0,0,-.07,.12,0,0], [.004,0,0,-.06,.09,0,0],
        [0,-.003,0,-.04,.08,0,0], [-.004,0,0,0,.09,0,0],
        [0,0,0,-.06,.08,-.007,0], [0,0,0,-.06,.08,.007,0],
        [0,0,0,-.06,.08,-.014,0], [0,-.003,.10,-.08,.08,-.008,-.10],
        [-.004,-.003,.20,-.06,.08,-.012,-.20], [-.006,-.004,.30,0,.08,-.012,-.30],
        [-.006,-.003,.36,-.06,.08,-.018,-.36], [0,-.006,.30,-.06,.08,-.014,-.30],
        [-.008,.001,.24,-.10,.12,-.007,-.24], [-.003,-.003,.15,-.08,.12,0,-.15],
        [0,-.003,0,.06,.08,-.008,0], [.005,-.002,0,0,.12,-.005,0],
    ])


def throw_options():
    return np.array([[0,0,0], [-.06,0,0], [.06,0,0], [.13,0,0], [-.13,0,0],
                     [0,-.018,0], [0,.018,0], [0,0,.035], [0,0,-.035],
                     [-.07,0,.04], [.07,0,-.04], [.06,.016,.03], [.06,-.016,.03]])


def play(job):
    seed, option_id, throw = job[:3]
    env, policy = trainer.env, trainer.policy
    region = job[3] if len(job) > 3 else None
    obs, _ = env.reset(seed=seed, options={'spawn_region': region} if region is not None else None)
    policy.reset()
    context = None
    lift = flight = False
    for step in range(1, env.max_episode_steps + 1):
        obs['images'] = env.capture_images(policy.required_cameras)
        if throw is not None and policy.step_index == LAUNCH_STEP:
            front = env.capture_images(('front',))['front']
            context = launch_context(policy.model, policy.xy, front, obs['joint_position'][1], policy.pick)
            adjust_launch(policy.commands, throw, policy.geometry.arm.limits)
        action = policy(obs)
        obs, _, done, truncated, info = env.step(action)
        m = info['task_metrics']
        lift |= m['stage'] in ('ready', 'catch', 'flight')
        flight |= bool(env.launch_upward and env.peak_gap >= env.task_config.minimum_toss_gap_m)
        if done or truncated or m['stage'] == 'failed' or step >= len(policy.commands):
            break
    success = bool(m['success'])
    return dict(seed=seed, option=option_id, xy=policy.xy.tolist(), steps=step, success=success,
                lift=lift, flight=flight, reason=m['failure_reason'] or ('success' if success else 'exhausted'),
                context=None if context is None else context.tolist(), reward=float(.85*success + .15*flight))


def run(args, name, path, jobs, worker=play):
    with ProcessPoolExecutor(args.workers, initializer=trainer.initialize, initargs=(path,)) as pool:
        return trainer.execute(pool, args.out / (name + '.jsonl'), jobs, worker)


def evaluate(args, name, path, start, n):
    return trainer.counts(run(args, name, path, [(start+s, 0, None) for s in range(n)]))


def load(path):
    with np.load(path) as archive:
        return dict(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    out = args.out
    plan = dict(lift_train=[100000, 100192], launch_train=[410000, 410256],
                development=[450000, 450128], final=[500000, 500320],
                lift_options=lift_options().tolist(), launch_options=throw_options().tolist())
    write_json(out / 'refinement_plan.json', plan)
    old_options = trainer.actions()
    options = np.vstack([np.pad(old_options, ((0, 0), (0, 2))), lift_options()])
    jobs = [(s, i, options[i], True) for s in range(*plan['lift_train'])
            for i in range(len(old_options), len(options))]
    new = run(args, 'lift-train', out / 'bc.npz', jobs, trainer.rollout)
    old = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()]
    if len(old) != len(old_options) * 192:
        raise ValueError('Complete the 192-layout first stage before refinement')
    bc = load(out / 'bc.npz')
    candidates = ['policy', 'lift-small', 'lift-wide']
    for name, width in zip(candidates[1:], (.008, .016)):
        np.savez_compressed(out / (name+'.npz'), **trainer.fit(bc, options, old+new, width))
    dev = {n: evaluate(args, 'hold-dev-'+n, out/(n+'.npz'), 450000, 128) for n in candidates}
    winner = max(dev, key=lambda n: (dev[n]['success'], dev[n]['lift']))
    pick = load(out/(winner+'.npz'))
    throws = throw_options()
    jobs = [(s, i, a) for s in range(*plan['launch_train']) for i, a in enumerate(throws)]
    rollouts = run(args, 'launch-train', out/(winner+'.npz'), jobs)
    visited = [r for r in rollouts if r['context'] is not None]
    late = dict(launch_contexts=np.array([r['context'] for r in visited]), launch_options=throws,
                launch_ids=np.array([r['option'] for r in visited]), launch_returns=np.array([r['reward'] for r in visited]))
    finalists = [winner]
    for width in (.008, .016, .026):
        name = f'launch-{width}'
        np.savez_compressed(out/(name+'.npz'), **pick, **late, launch_width=width)
        dev[name] = evaluate(args, 'hold-dev-'+name, out/(name+'.npz'), 450000, 128)
        finalists.append(name)
    best = max(finalists, key=lambda n: (dev[n]['success'], dev[n]['flight']))
    np.savez_compressed(out/'best.npz', **load(out/(best+'.npz')))
    write_json(out/'selection.json', dict(pick=winner, best=best, dev=dev))
    test = {n: evaluate(args, 'final-'+n, out/(n+'.npz'), 500000, 320)
            for n in dict.fromkeys(['bc', 'policy', winner, best])}
    write_json(out/'final.json', dict(dev=dev, pick=winner, best=best, test=test,
               layouts=320, lift_exploration=trainer.counts(new), launch_exploration=trainer.counts(rollouts),
               additional_training_episodes=len(new)+len(rollouts), launch_decisions=len(visited)))


if __name__ == '__main__':
    main()
