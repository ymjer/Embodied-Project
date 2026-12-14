"""Adapt a Track 1 dummy_eval.py policy to the console's live observations."""

import importlib.util
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np

from joint_units import SINGLE_LIMITS_DEG


class PolicyFileAdapter:
    def __init__(self, path: Path):
        self.path = path
        self.module = None
        self.policy = None
        self.match_stack_degrees = False
        self.actions = iter(())

    def reset(self, task_name, *, normalized=False):
        self.actions = iter(())
        self.normalized = normalized
        self.mode = "dual_arm" if task_name == "sort" else "single_arm"
        if self.module is None:
            name = f"_track1_{uuid4().hex}"
            spec = importlib.util.spec_from_file_location(name, self.path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module  # Required for classes decorated with dataclass.
            try:
                spec.loader.exec_module(module)
                factory = getattr(module, "DummyPolicy", None)
                config = getattr(module, "DummyPolicyConfig", None)
                if not callable(factory) or not callable(config):
                    raise TypeError("DummyPolicy and DummyPolicyConfig must be callable.")
            except BaseException:
                del sys.modules[name]
                raise
            self.module = module
        self.policy = self.module.DummyPolicy(
            config=self.module.DummyPolicyConfig(policy_type=self.mode)
        )
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()
        self.match_stack_degrees = (
            normalized and task_name == "stack" and getattr(self.policy, "match_stack_degrees", False) is True
        )
        if normalized:
            # External policies already using dataset units need no hook.
            enable = getattr(self.policy, "enable_normalized", None)
            if callable(enable):
                enable()

    def set_normalized_scales(self, scales):
        """Supply degrees per native unit to policies that opt into calibration."""
        configure = getattr(self.policy, "set_normalized_scales", None)
        if self.normalized and callable(configure):
            configure({side: scale.copy() for side, scale in scales.items()})

    def get_action(self, observation, *, strict=False, on_raw=None):
        raw = next(self.actions, None)
        if raw is None:
            state = {side: values.copy() for side, values in observation["state"].items()}
            state["arm"] = state["right_arm"]
            inputs = {
                "images": observation["images"],
                "state": state,
                "prompt": observation["task"]["prompt"],
            }
            predict = getattr(self.policy, "get_action", None)
            if predict is None:
                predict = self.policy.get_actions
            actions = np.asarray(predict(inputs), dtype=np.float32)
            width = 12 if self.mode == "dual_arm" else 6
            if actions.ndim == 1:
                actions = actions[None, :]
            if actions.ndim != 2 or actions.shape[1] != width or not len(actions):
                raise ValueError(f"Submission must return shape ({width},) or (H, {width}) with H >= 1.")
            if not np.isfinite(actions).all():
                raise ValueError("Submission returned non-finite joint targets.")
            self.actions = iter(actions.copy())
            raw = next(self.actions)
        if on_raw is not None:
            on_raw(raw)
        if self.normalized:
            return raw
        low, high = SINGLE_LIMITS_DEG.T
        return np.clip(raw.reshape(-1, 6), low, high).reshape(-1)
