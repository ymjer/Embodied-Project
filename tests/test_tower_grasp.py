import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.perception.tower_grasp import (
    SIDE,
    VIEWS,
    GraspObserver,
    grasped,
    pose_target,
)
from embodied_project.policy.tower import tower_geometry
from embodied_project.policy.tower_feedback import (
    CLOSE,
    CORRECTIONS,
    DECISIONS,
    FORMAT,
    HISTORY,
    LIFT,
    FeedbackPolicy,
    ReturnHead,
    correction,
    encode,
    select_option,
)
from embodied_project.training.reinforcement.tower_feedback.__main__ import (
    DEFAULT_CONFIG,
    make_plan,
    sample_token,
)
from embodied_project.training.reinforcement.tower_feedback.fit import (
    apply_choice,
    choose_margin,
    terminal_targets,
)
from embodied_project.evaluation.tower_suite import evaluation_summary
from embodied_project.training.reinforcement.tower_feedback.sampling import matched


def test_grasp_label_and_tool_relative_coordinates_round_trip():
    geometry = tower_geometry()
    q = np.array([-0.5, 0.5, 1.0, -1.2, 1.3, 0.1])
    pose = geometry.arm.gripper(q)
    offset = np.array([0.004, -0.002, 0.008])
    green = pose[:3, 3] + pose[:3, :3] @ (geometry.cube_in_gripper + offset)
    target = pose_target(geometry, q, green, green + [0.002, 0.003, 0.03])
    np.testing.assert_allclose(target, [*offset, 0.002, 0.003], atol=1e-7)
    assert grasped({"base_held": True, "tower_intact": True, "touching_red": False})
    assert not grasped({"base_held": True, "tower_intact": True, "touching_red": True})
    assert not grasped({"base_held": True, "tower_intact": False, "touching_red": False})


def test_late_policy_wait_value_uses_actual_chosen_branch_and_missing_labels_are_excluded():
    # Layout 0 can be saved late, layout 1 is already successful, layout 2 terminates before lift.
    data = {
        "base": np.array([0, 1, 0]),
        "reached": np.array([[1, 1], [1, 1], [1, 0]], bool),
        "valid": np.ones(3, bool),
        "domain": np.arange(3),
        "returns": np.array([[[0, 1], [0, 1]], [[1, 0], [1, 0]], [[0, 1], [-1, -1]]]),
    }
    late = np.array([[0.4], [-0.4], [0.9]])
    margin, _ = choose_margin(data, 1, late, data["base"], np.zeros(3, bool))
    waiting, picks = apply_choice(data, 1, late, margin, data["base"])
    np.testing.assert_array_equal(waiting, [1, 1, 0])
    np.testing.assert_array_equal(picks, [1, 0, 0])
    np.testing.assert_array_equal(terminal_targets(data, 0, waiting, np.arange(3)), [[0], [-1], [1]])
    # A gain in one domain cannot hide a loss in another when selecting intervention margins.
    bad = np.array([[0.3], [0.9], [0.0]])
    margin, _ = choose_margin(data, 1, bad, data["base"], np.zeros(3, bool))
    assert margin == 1 and not select_option(bad, margin).any()
    assert int(select_option(np.array([0.0, 0.0]), 0.0)) == 0
    data["valid"][0] = False
    _, picks = apply_choice(data, 1, late, 0.0, data["base"])
    assert not picks.any()


def test_feedback_uses_only_preaction_frames_and_performs_the_same_forced_correction():
    class Base:
        geometry = SimpleNamespace(arm=SimpleNamespace(limits=(-1.0, 1.0)))
        required_cameras = ()
        xy = (0.2, 0.03)

        def reset(self):
            self.step_index = 0
            self.commands = np.zeros((260, 6), np.float32)

        def __call__(self, obs):
            self.step_index += 1
            return np.zeros((2, 6), np.float32)

        def plan(self, *args):
            return self.commands + 0.04

    class Select:
        def __init__(self, act_at):
            self.act_at = act_at
            self.calls = []

        def choose(self, phase, pixels, state):
            self.calls.append(phase)
            np.testing.assert_array_equal(pixels[:, 1, 0, 0, 0], DECISIONS[phase] + np.array(HISTORY))
            np.testing.assert_array_equal(state[:, 0], DECISIONS[phase] + np.array(HISTORY))
            return int(self.act_at == phase)

    for phase, step in enumerate(DECISIONS):
        selector = Select(phase)
        live = FeedbackPolicy(Base(), selector)
        forced = FeedbackPolicy(Base(), forced=(phase, 1))
        for t in range(180):
            q = np.full((2, 6), t, np.float32)
            image = np.full((SIDE, SIDE, 3), t, np.uint8)
            obs = {"joint_position": q, "images": {v: image for v in live.required_cameras}}
            out = live(obs)
            np.testing.assert_array_equal(out, forced({"joint_position": q}))
            if t < step:
                assert np.all(out == 0)
            if t == step:
                np.testing.assert_allclose(out[1], [0, 0, 0, 0, 0, -0.05 / 6], rtol=1e-5)
        assert live.choice == forced.choice == (phase, 1)
        assert selector.calls == list(range(phase + 1))
    assert LIFT - CLOSE == 8


def test_observer_outputs_and_zero_return_head_have_the_same_online_and_batched_inputs():
    observer = GraspObserver().eval()
    rng = np.random.default_rng(23)
    pixels = rng.integers(256, size=(2, 4, 2, 3, SIDE, SIDE), dtype=np.uint8)
    state = rng.normal(size=(2, 4, 14)).astype(np.float32)
    encoded = encode(observer, pixels, state)
    torch.testing.assert_close(encoded[:1], encode(observer, pixels[:1], state[:1]))
    pixels = torch.from_numpy(pixels[:, 0])
    q = torch.from_numpy(state[:, 0, :6])
    torch.testing.assert_close(encoded[:, 0, -6:], observer({v: pixels[:, i] for i, v in enumerate(VIEWS)}, q))
    assert not ReturnHead(encoded.shape[-1], 3)(encoded.clone()).detach().count_nonzero()


def test_native_matching_counts_and_seed_isolation():
    assert matched((("hold",), np.zeros(2)), (("hold",), np.array([1.0, -0.5])))
    assert not matched((("pick",), np.zeros(2)), (("hold",), np.zeros(2)))
    assert not matched(((), np.zeros(2)), ((), np.array([1.1, 0.0])))
    cfg = json.loads(DEFAULT_CONFIG.read_bytes())
    cfg["validation"] = cfg["train"]
    with pytest.raises(ValueError, match="overlap"):
        make_plan(cfg, False)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        evaluation_summary([], [1])


def test_local_lift_adjusts_the_incumbent_and_preserves_its_toss():
    from embodied_project.controllers.tower_waypoints import PHASE_ENDS

    commands = np.zeros((250, 6), np.float32)
    commands[200:, 2] = 0.4
    base = SimpleNamespace(pick=np.array([0.001, 0.002, 0.2, 0.1, -0.05]), xy=(0.23, 0.01), commands=commands)

    def plan(xy, initial, option):
        np.testing.assert_array_equal(option[:5], base.pick)
        assert option[5] == pytest.approx(0.003)
        result = commands.copy()
        result[LIFT:, 1] += 0.08
        result[200:, 2] += 0.25
        return result

    base.plan = plan
    delta = correction(base, None, 4, LIFT)
    assert not np.any(delta[:LIFT])
    assert delta[LIFT, 1] == pytest.approx(0.08 / 6)
    end = PHASE_ENDS[4] - 1
    np.testing.assert_allclose(np.diff((commands + delta)[end:], axis=0), np.diff(commands[end:], axis=0))


def test_portable_sample_binding_and_workbench_candidate(tmp_path):
    from embodied_project.artifacts import digest
    from embodied_project.policy.registry import PolicyContext, policies

    plan = make_plan(json.loads(DEFAULT_CONFIG.read_bytes()), False)
    assert sample_token(plan, {**plan, "evaluation": [9990000, 2], "epochs": 1})
    with pytest.raises(ValueError, match="Incompatible"):
        sample_token(plan, {**plan, "options": [[0, 1]]})
    head = ReturnHead(116, len(CORRECTIONS))
    ckpt = tmp_path / "feedback.pt"
    torch.save(
        {
            "format": FORMAT,
            "base": plan["base_sha256"],
            "observer": plan["observer_sha256"],
            "features": 116,
            "options": len(CORRECTIONS),
            "corrections": plan["options"],
            "margins": [1.0, 1.0],
            "heads": [head.state_dict()] * 2,
        },
        ckpt,
    )
    spec = policies()["tower_rl"]
    pinned = spec.configure("tower", {"feedback": str(ckpt)})
    assert pinned["feedback_sha256"] == digest(ckpt) and pinned["observer_sha256"] == plan["observer_sha256"]
    assert isinstance(spec.build(PolicyContext("tower"), pinned), FeedbackPolicy)
    with pytest.raises(ValueError, match="SHA-256"):
        spec.configure("tower", {**pinned, "observer_sha256": "changed"})
