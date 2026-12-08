"""Fit a tape-based camera correction on native course camera randomization."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from embodied_project.policy.tower import image_features
from embodied_project.policy.tower_camera import correction_features, template, track_board
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from embodied_project.sim.envs.tower import TowerEnv
from embodied_project.sim.observation_conditions import scene_record
from embodied_project.sim.settings import SimulationConfig
from embodied_project.workspace import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.out / 'bc.npz') as archive:
        camera = archive['camera']
    cfg = SimulationConfig(enable_rendering=True, state_only=True, image_width=320, image_height=240,
                           wrist_camera_profile='course')
    features, errors = [], []
    with TowerEnv(sim_config=cfg) as env:
        home = {k:c.local_pose for k,c in env.cameras.items()}
        env.reset(seed=20008)
        reference = template(env.capture_images(('front',))['front'])
        for seed in range(900000, 901536):
            effects = scene_record('tower', seed, 'strong')
            for k, pose in home.items():
                env.cameras[k].local_pose = pose
            apply_mounts(env, effects['mounts'])
            _, info = env.reset(seed=seed)
            image = image_observation({'images':env.capture_images(('front',))}, effects['images'])['images']['front']
            pixel = image_features(image)
            features.append(correction_features(pixel, track_board(reference, image)))
            errors.append(info['task_metrics']['green_position_m'][:2] - pixel @ camera)
    x, y = np.asarray(features), np.asarray(errors)
    # The last 256 reset layouts and camera realizations are held out.
    train = 1280
    coef = np.linalg.solve(x[:train].T @ x[:train] + .015*np.eye(x.shape[1]), x[:train].T @ y[:train])
    np.savez_compressed(args.out/'camera.npz', camera_reference=reference, camera_correction=coef)
    distance = lambda a: np.percentile(np.linalg.norm(a, axis=1)*1000, [50, 95, 100]).tolist()
    write_json(args.out/'camera_metrics.json', dict(train=train, validation=len(x)-train, seed_start=900000,
               percentiles=[50, 95, 100], raw_mm=distance(y[train:]), corrected_mm=distance((y-x@coef)[train:])))


if __name__ == '__main__':
    main()
