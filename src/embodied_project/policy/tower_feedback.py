"""Choose at most one bounded correction after closing the jaw or during the first lift."""

import numpy as np
import torch
from torch import nn

from embodied_project.controllers.tower_waypoints import PHASE_ENDS
from embodied_project.perception.tower_grasp import (
    SIDE,
    VIEWS,
    GraspObserver,
    rgb_input,
)

FORMAT = "tower_grasp_returns_v2"
CLOSE, LIFT = PHASE_ENDS[3], PHASE_ENDS[3] + 8
DECISIONS = (CLOSE, LIFT)
HISTORY = (-6, -4, -2, 0)
SAMPLES = {
    step + offset: (phase, frame)
    for phase, step in enumerate(DECISIONS)
    for frame, offset in enumerate(HISTORY)
}
JOINT_LIMIT = np.array([0.06, 0.14, 0.14, 0.16, 0.22, 0.12], np.float32)
PIXEL_SHAPE = (len(HISTORY), len(VIEWS), 3, SIDE, SIDE)
STATE_SHAPE = (len(HISTORY), 14)  # measured q, reference minus measured q, estimated XY


# Paired changes around the incumbent, in jaw radians and radial lift metres.
CORRECTIONS = ((-0.05, 0.0), (0.05, 0.0), (0.0, -0.003), (0.0, 0.003))


def correction(base, initial, option, step):
    """Blend into a local change, carrying the final offset through the incumbent toss."""
    jaw, radial = CORRECTIONS[option - 1]
    end = PHASE_ENDS[4]
    delta = np.zeros_like(base.commands)
    if radial:
        option = np.pad(base.pick, (0, 9 - len(base.pick)))
        option[5] += radial
        alternative = base.plan(base.xy, initial, option)
        delta[step:end] = np.clip(alternative[step:end] - base.commands[step:end], -JOINT_LIMIT, JOINT_LIMIT)
    else:
        delta[step:end, 5] = jaw
    delta[end:] = delta[end - 1]
    blend = 6
    delta[step : step + blend] *= (np.arange(1, blend + 1) / blend)[:, None]
    return delta


class FeedbackPolicy:
    """Collection, forced alternatives and native inference share action timing and limits."""

    def __init__(self, base, selector=None, *, record=False, forced=None):
        self.base, self.selector = base, selector
        self.record, self.forced = record, forced
        self.reset()

    def reset(self):
        self.base.reset()
        self.choice = None
        self.delta = None
        self.pixels = np.zeros((2, *PIXEL_SHAPE), np.uint8)
        self.state = np.zeros((2, *STATE_SHAPE), np.float32)
        self.reached = np.zeros(2, bool)

    @property
    def observing(self):
        return self.record or self.selector is not None

    @property
    def diagnostics(self):
        return {"choice": self.choice}

    @property
    def required_cameras(self):
        if self.observing and self.choice is None and self.base.step_index in SAMPLES:
            return VIEWS
        return self.base.required_cameras

    def __call__(self, obs):
        step = self.base.step_index
        q = obs["joint_position"][1]
        if step == 0:
            self.initial = q.copy()
        action = self.base(obs)
        if self.choice is None and step in SAMPLES:
            phase, frame = SAMPLES[step]
            if self.observing:
                self.pixels[phase, frame] = [rgb_input(obs["images"][v]) for v in VIEWS]
                self.state[phase, frame] = np.r_[q, action[1] - q, self.base.xy]
            if step == DECISIONS[phase]:
                self.reached[phase] = True
                option = 0
                if self.selector is not None:
                    option = self.selector.choose(phase, self.pixels[phase], self.state[phase])
                elif self.forced is not None and self.forced[0] == phase:
                    option = self.forced[1]
                if option:
                    self.choice = (phase, option)
                    self.delta = correction(self.base, self.initial, option, step)
        if self.delta is not None:
            action[1] = np.clip(
                action[1] + self.delta[min(step, len(self.delta) - 1)], *self.base.geometry.arm.limits
            )
        return action


@torch.inference_mode()
def encode(observer, pixels, state):
    """Batch the same four pre-action observations for fitting and execution."""
    device = next(observer.parameters()).device
    sensor = torch.as_tensor(state, device=device).reshape(-1, STATE_SHAPE[-1])
    rgb = torch.as_tensor(pixels, device=device).reshape(-1, *PIXEL_SHAPE[1:])
    latent = observer.encode({view: rgb[:, i] for i, view in enumerate(VIEWS)}, sensor[:, :6])
    prediction = observer.readout[-1](latent)
    return torch.cat((sensor, latent, prediction), dim=-1).reshape(len(state), len(HISTORY), -1)


class ReturnHead(nn.Module):
    def __init__(self, features, options):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.network = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(features * len(HISTORY), 96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, options),
            nn.Tanh(),
        )
        nn.init.zeros_(self.network[-2].weight)
        nn.init.zeros_(self.network[-2].bias)

    def forward(self, history):
        return self.network(((history - self.center) / self.scale).clamp(-8, 8))


def select_option(scores, margin):
    best = scores.argmax(axis=-1)
    return np.where(scores.max(axis=-1) > margin, best + 1, 0)


class ReturnSelector:
    def __init__(self, observer, heads, margins):
        self.observer, self.heads, self.margins = observer, heads, margins

    @torch.inference_mode()
    def choose(self, phase, pixels, state):
        x = encode(self.observer, pixels[None], state[None])
        return int(select_option(self.heads[phase](x)[0].cpu().numpy(), self.margins[phase]))

    @classmethod
    def load(cls, path, observer_path, base_sha):
        from embodied_project.artifacts import digest

        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["format"], saved["base"], saved["observer"]) != (
            FORMAT,
            base_sha,
            digest(observer_path),
        ) or saved["corrections"] != [list(pair) for pair in CORRECTIONS]:
            raise ValueError("Feedback policy requires the matching base and grasp observer")
        observer = GraspObserver.load(observer_path)
        if observer.views != VIEWS:
            raise ValueError("Tower feedback requires front and right wrist cameras")
        heads = []
        for state in saved["heads"]:
            head = ReturnHead(saved["features"], saved["options"])
            head.load_state_dict(state)
            heads.append(head.eval())
        return cls(observer, heads, saved["margins"])
