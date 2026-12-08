"""Reward-driven cross-entropy policy search in the short-reach part of the center cell."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from embodied_project.policy.tower import choose_option
from embodied_project.rig import CENTER_CELL, CUBE_HALF_SIZE_M
from embodied_project.training.reinforcement import tower as trainer
from embodied_project.training.reinforcement.refine_tower import evaluate, load, play
from embodied_project.workspace import write_json


# Radial offset, height, pitch, impulse, jaw opening, lift reach and pitch,
# wrist roll, and tangential grasp offset. Distances in metres, angles in radians.
SIGMA = np.array([.008, .005, .18, .12, .10, .009, .17, .40, .006])
LOW = [-.022, -.012, -.19, -.28, -.20, -.025, -.55, -1.0, -.016]
HIGH = [.022, .013, .55, .24, .24, .025, .45, 1.0, .016]
CELLS = np.array([[[i*.20, j*.20], [(i+1)*.20, (j+1)*.20]]
                  for i in range(3) for j in range(3)])


def world_bounds():
    bounds = np.asarray(CENTER_CELL).reshape(2, 2).T
    lo, hi = bounds + np.array([[CUBE_HALF_SIZE_M], [-CUBE_HALF_SIZE_M]])
    return lo + (hi-lo) * CELLS


def warm_start(base, bounds):
    initial = choose_option(base, bounds.mean(axis=0))
    return np.pad(initial, (0, 9-len(initial)))


def trials(args, pool, name, generation, batches, seeds_per_cell, start):
    jobs = [(start+1000*c+s, k, action, True, CELLS[c].tolist())
            for c, candidates in enumerate(batches) for s in range(seeds_per_cell)
            for k, action in enumerate(candidates)]
    rows = trainer.execute(pool, args.out / f'{name}-{generation}.jsonl', jobs)
    scores = np.zeros((len(batches), len(batches[0])))
    for r in rows:
        cell = (r['seed']-start)//1000
        scores[cell, r['option']] += r['reward'] / seeds_per_cell
    return scores, trainer.counts(rows), len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--warm-start', help='Run initial exploration while the launch policy is being trained')
    parser.add_argument('--explore-generations', type=int, choices=range(1,7), default=6)
    args = parser.parse_args()
    root = args.out
    initial = root/(args.warm_start or 'best.npz')
    base = load(initial)
    bounds = world_bounds()
    rng = np.random.default_rng(92451)
    means = np.stack([warm_start(base, b) for b in bounds])
    stdev = np.tile(SIGMA, (len(bounds), 1))
    elites = means[:, None, :]
    hall = []
    accounting = []
    plan = dict(generations=6, population=14, layouts_per_generation=4, cells=CELLS.tolist(),
                selection_layouts_per_cell=16, gate_layouts_per_cell=32,
                test_seeds=[810000, 810512], selection='enable cell if at least 3 additional paired successes on gate')
    plan.update(initial_means=means.tolist(), initial_scales=SIGMA.tolist(), rng_seed=92451)
    manifest = root/'curriculum_plan.json'
    if manifest.exists() and json.loads(manifest.read_bytes()) != plan:
        raise ValueError('Cached curriculum uses different exploration parameters')
    write_json(manifest, plan)
    with ProcessPoolExecutor(args.workers, initializer=trainer.initialize, initargs=(initial,)) as pool:
        for g in range(args.explore_generations):
            fresh = rng.normal(means[:,None], stdev[:,None], (len(bounds), 14-elites.shape[1], 9))
            candidates = np.clip(np.concatenate([elites, fresh], axis=1), LOW, HIGH)
            score, counts, total = trials(args, pool, 'cem', g, candidates, 4, 610000+10000*g)
            accounting.append((total, counts))
            order = np.argsort(-score, axis=1, kind='stable')
            elite = np.take_along_axis(candidates, order[:,:4,None], axis=1)
            elites = elite[:,:2]
            means = .25 * means + .75 * elite.mean(axis=1)
            stdev = np.maximum(.26 * SIGMA, .35*stdev + .65*elite.std(axis=1))
            hall.append(elites.copy())
        if args.warm_start or args.explore_generations < plan['generations']:
            return
        finalists = np.concatenate(hall, axis=1)
        scores, counts, total = trials(args, pool, 'cem', 'selection', finalists, 16, 700000)
        accounting.append((total, counts))
        choices = np.take_along_axis(finalists, scores.argmax(axis=1)[:,None,None], axis=1)
        _, counts, total = trials(args, pool, 'cem', 'gate', choices, 32, 730000)
        jobs = [(730000+1000*c+s, 0, None, CELLS[c].tolist()) for c in range(len(bounds)) for s in range(32)]
        incumbent = trainer.execute(pool, root/'cem-gate-incumbent.jsonl', jobs, play)
    gate = [json.loads(line) for line in (root/'cem-gate.jsonl').read_text().splitlines()]
    tally = lambda rows: np.bincount([(r['seed']-730000)//1000 for r in rows],
                                    weights=[r['success'] for r in rows], minlength=len(bounds)).astype(int)
    new_counts, old_counts = tally(gate), tally(incumbent)
    active = new_counts >= old_counts + 3
    # Extend the outer border by a few millimetres for camera localization uncertainty.
    bounds[:,0] -= (CELLS[:,0] == 0)*.004
    np.savez_compressed(root/'deployed.npz', **base, cell_lower=bounds[active,0],
                        cell_upper=bounds[active,1], cell_actions=choices[active,0])
    write_json(root/'curriculum_selection.json', dict(active=active.tolist(), incumbent=old_counts.tolist(),
               candidate=new_counts.tolist(), training_episodes=sum(a[0] for a in accounting),
               training_steps=sum(a[1]['steps'] for a in accounting), generations=accounting))
    results = {name: evaluate(args, 'independent-'+name, root/(name+'.npz'), 810000, 512)
               for name in ('bc', 'policy', 'best', 'deployed')}
    write_json(root/'independent.json', dict(layouts=512, results=results))


if __name__ == '__main__':
    main()
