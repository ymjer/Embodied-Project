"""Vision-conditioned right-arm tower policy. The nine motion phases run at 20 Hz."""
from functools import cached_property

import cv2
import numpy as np

from embodied_project.controllers.tower_teacher import TowerGeometry
from embodied_project.rig import RIGHT_BASE_XYZ, SO101_URDF
from embodied_project.controllers.tower_waypoints import TOWER


LAUNCH_STEP = sum(phase[3] for phase in TOWER[:6])


def tower_geometry():
    base = np.eye(4)
    base[:3, 3] = RIGHT_BASE_XYZ
    return TowerGeometry(SO101_URDF, base)


def image_features(rgb):
    image = cv2.resize(np.asarray(rgb), (320, 240), interpolation=cv2.INTER_AREA)
    red, green, blue = image.astype(np.float32).transpose(2, 0, 1)
    mask = ((red > 90) & (red > 1.45 * green) & (red > 1.45 * blue)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if len(centers) < 2 or stats[1:, -1].max() < 20:
        raise ValueError("Cannot localize the red cube in the reset front image")
    u, v = (centers[1 + np.argmax(stats[1:, -1])] - [160., 120.]) / 60.
    return np.array([1., u, v, u*u, u*v, v*v, u**3, u*u*v, u*v*v, v**3])


def phase_commands(trajectory, initial, amplitude=1., jaw=0.):
    parts = []
    start = initial
    held = trajectory.phases[5][2]
    for i, (_, _, target, duration) in enumerate(trajectory.phases):
        target = target.copy()
        if i == 6:
            target = held + amplitude * (target - held)
        if i >= 3:
            target[5] += jaw
        mix = np.minimum(1., np.arange(1, duration + 1) / (duration * trajectory.ramp))
        parts.append(start + mix[:, None] * (target - start))
        start = target
    return parts


def clone_residual(model, xy):
    distance = np.sum(np.square(model['demo_xy'] - xy), axis=1)
    indices = np.argsort(distance)[:8]
    weights = np.exp(-(distance[indices] - distance[indices[0]]) / (2 * .012**2))
    return np.einsum('i,itj->tj', weights / weights.sum(), model['residual'][indices])


def choose_option(model, xy):
    if 'returns' not in model:
        return np.zeros(5)
    return local_action(model['rollout_xy'], xy, model['width'], model['option_ids'],
                        model['returns'], model['options'])


def specialist(model, xy):
    if 'cell_lower' in model:
        matches = np.all((xy >= model['cell_lower']) & (xy < model['cell_upper']), axis=1)
        if np.any(matches):
            return model['cell_actions'][np.flatnonzero(matches)[0]]
    return None


def local_macro_delta(model, xy, option):
    grid = model.get('macro_delta')
    if grid is None:
        return option
    lower, upper = model['macro_lower'], model['macro_upper']
    if np.any(xy < lower) or np.any(xy >= upper):
        return option
    index = ((xy-lower)/(upper-lower) * grid.shape[:2]).astype(int)
    delta = grid[index[0], index[1]]
    if not np.any(delta):
        return option
    return np.pad(option, (0, 9-len(option))) + delta


def local_action(contexts, query, width, ids, returns, options):
    distance = np.sum(np.square(contexts - query), axis=1)
    local = np.exp(-(distance - distance.min()) / (2 * float(width)**2))
    counts = np.bincount(ids, weights=local, minlength=len(options))
    totals = np.bincount(ids, weights=local * returns, minlength=len(counts))
    # Shrink sparsely sampled actions toward the local mean.
    scores = (totals + 1.5 * totals.sum() / counts.sum()) / (counts + 1.5)
    return options[np.argmax(scores)]


def locate(model, image, motion=None):
    features = image_features(image)
    xy = features @ model['camera']
    if motion is not None:
        from embodied_project.policy.tower_camera import correction_features
        xy += correction_features(features, motion) @ model['camera_correction']
    return xy


def launch_context(model, xy, image, q, option, motion=None):
    # Front-camera displacement after lifting, measured jaw opening and chosen impulse.
    # Bound the visual term when the jaw hides the red cube.
    try:
        displacement = locate(model, image, motion) - xy
    except ValueError:
        displacement = np.zeros(2)
    return np.r_[xy, np.clip(displacement, -.035, .035), .06 * q[5], .06 * option[3]]


def adjust_launch(commands, option, limits):
    strength, pan, radial = option
    start = commands[LAUNCH_STEP - 1]
    # Modify the impulse over the two upward commands and the return stroke.
    commands[LAUNCH_STEP:LAUNCH_STEP + 3, :4] += strength * (
        commands[LAUNCH_STEP:LAUNCH_STEP + 3, :4] - start[:4])
    catch = commands[LAUNCH_STEP + 2:]
    # Ramp the correction as the green cube moves back to catch height.
    ramp = np.minimum(np.arange(1, len(catch) + 1) / 2., 1.)
    catch[:, :4] += ramp[:, None] * np.array([pan, radial, -radial, 0.])
    np.clip(commands, *limits, out=commands)


class TowerPolicy:
    def __init__(self, checkpoint):
        with np.load(checkpoint, allow_pickle=False) as data:
            self.model = dict(data)
        self.reset()

    @cached_property
    def geometry(self):
        return tower_geometry()

    def reset(self):
        self.commands = None
        self.step_index = 0
        self.special = None
        self.motion = None

    @property
    def required_cameras(self):
        launch = self.step_index == LAUNCH_STEP and 'launch_returns' in self.model and self.special is None
        return ('front',) if self.commands is None or launch else ()

    def plan(self, xy, initial, option, clone=True):
        radial, height, pitch, amplitude, jaw = option[:5]
        lift_radial, lift_pitch = option[5:7] if len(option) >= 7 else (0., 0.)
        roll_delta, tangent = option[7:9] if len(option) == 9 else (0., 0.)
        trajectory = self.geometry.trajectory(np.r_[xy, .015], 0, radial_m=radial,
                                              height_m=height, pitch_rad=pitch,
                                              lift_radial_m=lift_radial, lift_pitch_delta=lift_pitch,
                                              roll_delta=roll_delta, tangent_m=tangent)
        raw = np.concatenate(phase_commands(trajectory, initial, 1. + amplitude, jaw))
        if clone:
            raw += clone_residual(self.model, xy)
        return np.clip(raw, *self.geometry.arm.limits).astype(np.float32)

    def start(self, xy, initial):
        self.xy = np.asarray(xy)
        self.special = specialist(self.model, self.xy)
        option = self.special if self.special is not None else choose_option(self.model, self.xy)
        self.pick = local_macro_delta(self.model, self.xy, option)
        self.commands = self.plan(self.xy, initial, self.pick)

    def __call__(self, observation):
        action = observation['joint_position'].copy()
        if self.commands is None:
            front = observation['images']['front']
            self.motion = None
            if 'camera_correction' in self.model:
                from embodied_project.policy.tower_camera import track_board
                self.motion = track_board(self.model['camera_reference'], front)
            self.start(locate(self.model, front, self.motion), action[1])
        if self.step_index == LAUNCH_STEP and 'launch_returns' in self.model and self.special is None:
            context = launch_context(self.model, self.xy, observation['images']['front'], action[1],
                                     self.pick, self.motion)
            option = local_action(self.model['launch_contexts'], context, self.model['launch_width'],
                                  self.model['launch_ids'], self.model['launch_returns'], self.model['launch_options'])
            adjust_launch(self.commands, option, self.geometry.arm.limits)
        action[1] = self.commands[min(self.step_index, len(self.commands) - 1)]
        self.step_index += 1
        return action
