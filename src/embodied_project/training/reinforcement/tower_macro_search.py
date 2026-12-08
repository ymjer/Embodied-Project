"""Fit near-base macro choices with paired, binary outcomes on the strong camera course."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from embodied_project.artifacts import digest
from embodied_project.extensions import tower_rollout as simulator
from embodied_project.training.reinforcement.tower import execute
from embodied_project.workspace import write_json


CELL_KEYS = ('cell_lower', 'cell_upper', 'cell_actions')
LOWER = np.array([.150, -.071])
UPPER = np.array([.226, 0.])


def options(base, relative):
    if relative:
        # Each adjustment starts from the action already selected for this image.
        # Include isolated launch / grip / reach changes and smaller coupled changes.
        scale = np.array([.003, .002, .065, .11, .06, .004, .07, .10, .002])
        rng = np.random.default_rng(7318)
        latin = np.column_stack([(rng.permutation(16)+rng.random(16))/16 for _ in scale])
        return np.vstack([np.eye(9), -np.eye(9), 2*latin-1]) * scale
    # Parameters follow TowerPolicy.plan. Explore the pitch and lift reach
    # together so short reaches can clear the wrist joint's lower limit.
    lower = [-.010, -.006, .15, -.20, -.04, -.017, -.50, -.35, -.005]
    upper = [.011, .007, .92, .13, .21, .012, .16, .36, .005]
    rng = np.random.default_rng(321)
    sample = np.column_stack([(rng.permutation(32) + rng.random(32)) / 32 for _ in lower])
    with np.load(base) as model:
        old = np.pad(model['options'][16:], ((0, 0), (0, 2)))
        return np.vstack([model['cell_actions'], old, lower + sample * np.subtract(upper, lower)])


def initialize(base, actions, relative):
    global choices, original, tune_relative
    simulator.initialize(base, None)
    choices = actions
    tune_relative = relative
    original = {k: simulator.policy.model[k] for k in CELL_KEYS}


def rollout(job):
    seed, option = job
    model = simulator.policy.model
    if tune_relative:
        delta = choices[option-1] if option else np.zeros(9)
        model.update(macro_lower=LOWER, macro_upper=UPPER, macro_delta=delta.reshape(1,1,9))
    elif option == 0:
        model.update(original)
    else:
        model.update(cell_lower=LOWER[None], cell_upper=UPPER[None], cell_actions=choices[option-1:option])
        # Preserve the old behavior for estimates just outside the near quadrant.
        for k in CELL_KEYS:
            model[k] = np.concatenate((model[k], original[k]))
    result = simulator.episode((seed, True, 'strong', (1., 1.)))
    return dict(seed=seed, option=option, xy=result['estimate'], success=result['success'],
                lift=result['lift'], flight=result['flight'], steps=result['steps'], reason=result['reason'])


def matrix(rows, ids):
    table = {(row['seed'], row['option']): row for row in rows}
    seeds = sorted({s for s, _ in table})
    xy = np.array([table[s, 0]['xy'] for s in seeds])
    outcomes = np.array([[table[s, i]['success'] for i in ids] for s in seeds], dtype=float)
    return xy, outcomes


def screen(rows, ids):
    xy, scores = matrix(rows, ids)
    order = list(np.argsort(-scores.mean(axis=0), kind='stable')[:5])
    # Retain options that do well in one part of the quadrant even if the
    # rest of the quadrant prefers a different approach.
    mid = np.median(xy, axis=0)
    for x_side in (False, True):
        for y_side in (False, True):
            included = ((xy[:, 0] >= mid[0]) == x_side) & ((xy[:, 1] >= mid[1]) == y_side)
            if included.any():
                order.extend(np.argsort(-scores[included].mean(axis=0), kind='stable')[:3])
    return sorted({0, *[ids[index] for index in order]})


def fit(base, actions, ids, rows, output, relative):
    xy, scores = matrix(rows, ids)
    # The incumbent appears in each layout. Smooth its paired advantage over
    # image-estimated coordinates and emit cells only where an option beats it.
    delta = scores - scores[:, :1]
    grid = np.linspace(LOWER, UPPER, 21)
    correction = np.zeros((len(grid)-1, len(grid)-1, 9))
    bounds, chosen = [], []
    for i in range(len(grid)-1):
        for j in range(len(grid)-1):
            lo = [grid[i, 0], grid[j, 1]]
            hi = [grid[i+1, 0], grid[j+1, 1]]
            center = np.mean([lo, hi], axis=0)
            w = np.exp(-np.square((xy - center) / .010).sum(axis=1)/2)
            gain = w @ delta / (2 + w.sum())
            se = np.sqrt(np.square(w) @ np.square(delta - gain))/(2 + w.sum())
            lower_score = gain - se
            best = int(np.argmax(lower_score))
            if best and lower_score[best] > .025:
                bounds.append((lo, hi))
                chosen.append(actions[ids[best] - 1])
                correction[i,j] = chosen[-1]
    with np.load(base) as source:
        model = dict(source)
    if relative:
        model.update(macro_lower=LOWER, macro_upper=UPPER, macro_delta=correction)
    elif bounds:
        for k, vals in zip(CELL_KEYS, [np.array(bounds)[:,0], np.array(bounds)[:,1], chosen]):
            model[k] = np.concatenate((vals, model[k]))
    np.savez_compressed(output, **model)
    return len(bounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--base', default=Path('models/policies/tower.npz'), type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--relative', action='store_true', help='Tune the position-dependent incumbent macro')
    args = parser.parse_args()
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    actions = options(args.base, args.relative)
    if args.relative:
        with np.load(args.base) as incumbent:
            if 'macro_delta' in incumbent:
                parser.error('Relative tuning requires an incumbent without an existing delta grid')
    plan = dict(base=digest(args.base), screen_start=5300000 if args.relative else 5100000,
                fit_start=5400000 if args.relative else 5200000, screen_layouts=48 if args.relative else 24,
                fit_layouts=160 if args.relative else 128, reward='terminal', actions=actions.tolist())
    path = root/'plan.json'
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError('Existing macro experiment uses a different plan')
    write_json(path, plan)
    ids = list(range(len(actions)+1))
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.base,actions,args.relative)) as pool:
        jobs = [(s,i) for s in range(plan['screen_start'], plan['screen_start']+plan['screen_layouts']) for i in ids]
        first = execute(pool, root/'screen.jsonl', jobs, rollout)
        selected = screen(first, ids)
        jobs = [(s,i) for s in range(plan['fit_start'], plan['fit_start']+plan['fit_layouts']) for i in selected]
        rows = execute(pool, root/'fit.jsonl', jobs, rollout)
    artifact = root/'near-macro.npz'
    cells = fit(args.base, actions, selected, rows, artifact, args.relative)
    write_json(root/'fit.json', dict(selected=selected, cells=cells, episodes=len(first)+len(rows),
                                     steps=sum(r['steps'] for r in first+rows), sha256=digest(artifact)))


if __name__ == '__main__':
    main()
