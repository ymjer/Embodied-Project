"""Fit reset RGB localization and phase-aligned joint residuals from tower demonstrations."""
import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from embodied_project.data.trajectory import Trajectory
from embodied_project.policy.tower import clone_residual, image_features, phase_commands, tower_geometry
from embodied_project.workspace import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = [json.loads(p.read_bytes()) for p in sorted((args.dataset / 'attempts').glob('*.json'))]
    geometry = tower_geometry()
    features = []
    for row in rows:
        root = args.dataset / row['directory'] / row['replay']['path']
        with np.load(root / 'step-0000000.npz') as archive:
            with Image.open(BytesIO(archive['front'].tobytes())) as image:
                features.append(image_features(image.convert('RGB')))
    features = np.asarray(features)
    truth = np.array([r['green_xy_m'] for r in rows])
    train = np.array([r['split'] == 'train' for r in rows])
    camera = np.linalg.lstsq(features[train], truth[train], rcond=1e-8)[0]
    xy = features @ camera
    residuals, positions, validation = [], [], []
    for row, center in zip(rows, xy):
        if not row['success']:
            continue
        folder = args.dataset / row['directory']
        trace = Trajectory.load(folder / row['trajectory'])
        labels = json.loads((folder / row['labels']).read_bytes())[1:]
        phases = np.array([s['incoming_phase'] for s in labels])
        trajectory = geometry.trajectory(np.r_[center, .015], 0)
        parts = phase_commands(trajectory, trace.states[0])
        pieces, used = [], []
        for (_, name, _, duration), part in zip(trajectory.phases, parts):
            commands = trace.actions[phases == name]
            indices = np.minimum(np.arange(duration), len(commands) - 1)
            pieces.append(commands[indices] - part)
            used.append(np.arange(duration) < len(commands))
        residual = np.concatenate(pieces)
        if row['split'] == 'train':
            positions.append(center)
            residuals.append(residual)
        else:
            validation.append((center, residual, np.concatenate(used)))
    model = dict(camera=camera, demo_xy=np.array(positions), residual=np.asarray(residuals, np.float32))
    np.savez_compressed(args.out / 'bc.npz', **model)
    errors, base = [], []
    for center, residual, used in validation:
        errors.extend(np.abs((clone_residual(model, center) - residual)[used]).ravel())
        base.extend(np.abs(residual[used]).ravel())
    distance = np.linalg.norm(xy[~train] - truth[~train], axis=1) * 1000
    report = dict(camera_train=int(train.sum()), camera_validation=len(distance),
                  camera_median_mm=float(np.median(distance)), camera_p95_mm=float(np.percentile(distance, 95)),
                  demo_train=len(positions), demo_validation=len(validation),
                  nominal_action_mae_rad=float(np.mean(base)), bc_action_mae_rad=float(np.mean(errors)))
    write_json(args.out / 'bc_metrics.json', report)
    print(report)


if __name__ == '__main__':
    main()
