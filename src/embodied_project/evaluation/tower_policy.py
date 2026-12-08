"""Evaluate a Tower policy on matched nominal, strong and near-base camera layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

from embodied_project.artifacts import digest
from embodied_project.policy.tower_plugin import SELECTED_ARTIFACT
from embodied_project.workspace import write_json


CONDITIONS = (('normal', False), ('strong', False), ('strong', True))
DOMAINS = ("normal", "strong", "strong_near")


def summary(rows):
    groups = {}
    for condition, targeted in CONDITIONS:
        selected = [r for r in rows if r['condition'] == condition and r['targeted'] == targeted]
        groups[condition + ('_near' if targeted else '')] = {
            'layouts': len(selected), **{key: sum(r[key] for r in selected) for key in ('success', 'lift', 'flight')}}
    return groups


def layout_counts(rows, start, layouts):
    expected = {(seed, condition, targeted) for seed in range(start, start + layouts)
                for condition, targeted in CONDITIONS}
    observed = {(row['seed'], row['condition'], row['targeted']) for row in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError('Tower report has missing, unexpected or duplicate layout records')
    return summary(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--base', type=Path, default=Path(SELECTED_ARTIFACT))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--layouts', type=int, default=96)
    parser.add_argument('--start', type=int, default=6000000)
    args = parser.parse_args()
    if min(args.workers, args.layouts) < 1:
        parser.error('Workers and layouts must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the identity of the published baseline comparisons.
    plan = dict(base=digest(args.base), checkpoint=None, layouts=args.layouts, seed=args.start, gains=[1., 1.])
    if args.output.exists():
        report = json.loads(args.output.read_bytes())
        if report['plan'] != plan:
            raise ValueError('Existing results use a different evaluation plan')
        result = layout_counts(report['episodes'], args.start, args.layouts)
        if report['counts'] != result:
            raise ValueError('Tower report counts disagree with its layout records')
        print(result, flush=True)
        return
    from embodied_project.extensions.tower_rollout import episode, initialize

    jobs = [(s, near, condition) for s in range(args.start,args.start+args.layouts)
            for condition, near in CONDITIONS]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=initialize,
                             initargs=(args.base,)) as pool:
        rows = list(pool.map(episode, jobs, chunksize=2))
    result = layout_counts(rows, args.start, args.layouts)
    write_json(args.output, dict(plan=plan, counts=result, episodes=rows))
    print(result, flush=True)


if __name__ == '__main__':
    main()
