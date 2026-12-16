"""Real-robot console adapter: LeRobot calibration bridge, task routing and 20 Hz -> 30 Hz pacing."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Literal

import numpy as np

from embodied_project.artifacts import manifest, verify_files
from embodied_project.conventions import JOINT_NAMES
from embodied_project.data.adapters import JointCalibration, course_input
from embodied_project.policy.contract import CONTROL_HZ
from embodied_project.policy.observations import camera_observation
from embodied_project.tasks import TASKS, TaskLayout
from embodied_project.workspace import PROJECT_ROOT

PolicyMode = Literal["single_arm", "dual_arm"]

DEG_PER_RAD_LEROBOT = (180.0 / np.pi) * (4096.0 / 4095.0)

SINGLE_LIMITS_DEG = np.array([
    [-110.0, 110.0],
    [-100.0, 100.0],
    [-97.0, 97.0],
    [-95.0, 95.0],
    [-158.0, 163.0],
    [-10.0, 100.0],
], dtype=np.float32)

NOMINAL_CALIBRATIONS = {
    "lift": "configs/calibration/lift-sim-nominal.json",
    "stack": "configs/calibration/lift-sim-nominal.json",
    "sort": "configs/calibration/sort-sim-nominal.json",
}

_CONTROLLER_CACHE: dict[tuple[str, str, str, bool], object] = {}


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _find_lerobot_arm_file(cal_dir: Path, arm: str) -> Path | None:
    if not cal_dir.is_dir():
        return None
    preferred = cal_dir / ("so101_rf.json" if arm == "right" else "so101_lf.json")
    if preferred.is_file():
        return preferred
    patterns = ("*_rf.json", "*right*.json") if arm == "right" else ("*_lf.json", "*left*.json")
    for pat in patterns:
        matches = sorted(p for p in cal_dir.glob(pat) if p.is_file())
        if len(matches) == 1:
            return matches[0]
    return None


def apply_gripper_squeeze(
    command_rad: np.ndarray,
    rows: list[int],
    *,
    right_squeeze_rad: float | None = None,
    left_squeeze_rad: float | None = None,
) -> np.ndarray:
    """Smoothly add inward closing margin below 0.45 rad without affecting open/release angles."""
    cmd = np.asarray(command_rad, dtype=np.float32).copy()
    sq_r = (
        float(os.environ.get("EMBODIED_GRIPPER_SQUEEZE_RAD", "0.22"))
        if right_squeeze_rad is None
        else float(right_squeeze_rad)
    )
    sq_l = (
        float(os.environ.get("EMBODIED_LEFT_GRIPPER_SQUEEZE_RAD", "0.30"))
        if left_squeeze_rad is None
        else float(left_squeeze_rad)
    )
    for row in rows:
        sq = sq_l if row == 0 else sq_r
        if sq > 0.0:
            g = float(cmd[row, 5])
            if g < 0.45:
                frac = float(np.clip((0.45 - g) / (0.45 - 0.20), 0.0, 1.0))
                cmd[row, 5] = g - sq * frac
    return cmd


def select_inference_device(requested: str | None = None) -> str:
    choice = (requested or os.environ.get("EMBODIED_DEVICE", "")).strip().lower()
    if choice in ("cpu", "cuda"):
        return choice
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_console_task(policy_type: PolicyMode, prompt: str = "") -> str:
    if policy_type == "dual_arm":
        return "sort"
    if policy_type != "single_arm":
        raise ValueError(f"Unsupported policy_type: {policy_type!r}")
    text = (prompt or "").strip().lower()
    if "sort" in text:
        raise ValueError("Sort requires policy_type='dual_arm'")
    if "stack" in text:
        return "stack"
    if "lift" in text:
        return "lift"
    fallback = os.environ.get("EMBODIED_SINGLE_ARM_TASK", "lift").strip().lower()
    if fallback not in ("lift", "stack"):
        raise ValueError(f"Invalid EMBODIED_SINGLE_ARM_TASK={fallback!r}; expected 'lift' or 'stack'")
    return fallback


def lerobot_arm_calibration(data: dict) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Convert a LeRobot follower JSON dict (range_min/range_max/drive_mode) to (scale, offset)."""
    scales, offsets = [], []
    for name in JOINT_NAMES:
        if name not in data or not isinstance(data[name], dict):
            raise ValueError(f"Missing LeRobot calibration entry for joint {name!r}")
        entry = data[name]
        rmin = float(entry["range_min"])
        rmax = float(entry["range_max"])
        span = rmax - rmin
        if not (0.0 < span <= 4095.0):
            raise ValueError(f"Invalid encoder span {span} for joint {name!r}")
        sign = -1.0 if int(entry.get("drive_mode", 0)) else 1.0
        ticks_per_rad = sign * 4096.0 / (2.0 * np.pi)
        if name == "gripper":
            scales.append(ticks_per_rad * (100.0 / span))
            offsets.append((2048.0 - rmin) / span * 100.0)
        else:
            scales.append(ticks_per_rad * (200.0 / span))
            offsets.append((2048.0 - rmin) / span * 200.0 - 100.0)
    return tuple(scales), tuple(offsets)


def load_arm_or_task_calibration(
    task: str,
    *,
    root: Path = PROJECT_ROOT,
    calibration: str | Path | None = None,
    left_calibration: str | Path | None = None,
    right_calibration: str | Path | None = None,
    lerobot_cal_dir: str | Path | None = None,
) -> JointCalibration:
    """Load nominal calibration or override with a JointCalibration JSON or LeRobot arm JSON(s)."""
    root = Path(root).resolve()
    layout = TASKS[task]
    cal_arg = calibration or os.environ.get("EMBODIED_CALIBRATION") or None
    left_arg = left_calibration or os.environ.get("EMBODIED_LEFT_CALIBRATION") or None
    right_arg = right_calibration or os.environ.get("EMBODIED_RIGHT_CALIBRATION") or None

    nominal_path = root / NOMINAL_CALIBRATIONS[task]
    base = JointCalibration.from_file(nominal_path, layout)

    if cal_arg is not None:
        path = Path(cal_arg).expanduser()
        if not path.is_absolute():
            path = (root / path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "scale" in payload and "offset" in payload:
            return JointCalibration.from_file(path, layout)
        if len(layout.arms) != 1:
            raise ValueError("Dual-arm LeRobot calibration requires left and right arm JSON files")
        return JointCalibration(*lerobot_arm_calibration(payload))

    if left_arg is None and right_arg is None:
        if not _env_flag("EMBODIED_AUTO_LEROBOT_CAL", True):
            return base
        cal_dir = (
            Path(lerobot_cal_dir).expanduser()
            if lerobot_cal_dir is not None
            else Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "so_follower"
        )
        scales = list(base.scale)
        offsets = list(base.offset)
        changed = False
        for row, arm in enumerate(layout.arms):
            fp = _find_lerobot_arm_file(cal_dir, arm)
            if fp is None:
                continue
            payload = json.loads(fp.read_text(encoding="utf-8"))
            arm_scale, arm_offset = lerobot_arm_calibration(payload)
            if arm == "left":
                sl = slice(6 * row, 6 * (row + 1))
                scales[sl] = arm_scale
                offsets[sl] = arm_offset
            else:
                # Keep right arm joints 0..4 nominal and adopt live gripper calibration.
                scales[6 * row + 5] = arm_scale[5]
                offsets[6 * row + 5] = arm_offset[5]
            changed = True
        return JointCalibration(tuple(scales), tuple(offsets)) if changed else base

    scales = list(base.scale)
    offsets = list(base.offset)
    overrides = {"left": left_arg, "right": right_arg}
    for row, arm in enumerate(layout.arms):
        chosen = overrides[arm]
        if chosen is None:
            continue
        path = Path(chosen).expanduser()
        if not path.is_absolute():
            path = (root / path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        arm_scale, arm_offset = lerobot_arm_calibration(payload)
        sl = slice(6 * row, 6 * (row + 1))
        scales[sl] = arm_scale
        offsets[sl] = arm_offset
    return JointCalibration(tuple(scales), tuple(offsets))


def adapt_calibration(
    base: JointCalibration,
    layout: TaskLayout,
    *,
    normalized: bool = True,
    scales: dict[str, np.ndarray] | None = None,
) -> JointCalibration:
    """Adapt a normalized JointCalibration to console degree mode or live follower encoder spans."""
    if normalized and not scales:
        return base
    out_scale = np.asarray(base.scale, dtype=np.float64).copy()
    out_offset = np.asarray(base.offset, dtype=np.float64).copy()
    for row, arm in enumerate(layout.arms):
        sl_arm = slice(6 * row, 6 * row + 5)
        b_scale = out_scale[sl_arm]
        b_offset = out_offset[sl_arm]
        ref_deg_per_norm = DEG_PER_RAD_LEROBOT / np.abs(b_scale)
        deg_scale = np.sign(b_scale) * DEG_PER_RAD_LEROBOT
        deg_offset = b_offset * ref_deg_per_norm
        if not normalized:
            out_scale[sl_arm] = deg_scale
            out_offset[sl_arm] = deg_offset
        elif scales and f"{arm}_arm" in scales:
            live = np.asarray(scales[f"{arm}_arm"], dtype=np.float64)
            if live.shape != (6,) or np.any(live[:5] <= 0):
                raise ValueError(f"Invalid normalized scale vector for {arm}_arm")
            out_scale[sl_arm] = deg_scale / live[:5]
            out_offset[sl_arm] = deg_offset / live[:5]
    return JointCalibration(tuple(out_scale.tolist()), tuple(out_offset.tolist()))


def clamp_console_targets(
    targets: np.ndarray,
    layout: TaskLayout,
    *,
    normalized: bool = True,
    scales: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Clip policy joint commands to the console's per-arm limits so commands stay valid and unclipped."""
    arr = np.asarray(targets, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    num_arms = len(layout.arms)
    reshaped = arr.reshape(-1, num_arms, 6).copy()
    for row, arm in enumerate(layout.arms):
        side = f"{arm}_arm"
        if normalized:
            if scales and side in scales:
                scale = np.asarray(scales[side], dtype=np.float32)
                low, high = SINGLE_LIMITS_DEG.T / scale
                low = np.maximum(low, np.array([-100.0, -100.0, -100.0, -100.0, -100.0, 0.0], dtype=np.float32))
                high = np.minimum(high, np.float32(100.0))
            else:
                low = np.array([-100.0, -100.0, -100.0, -100.0, -100.0, 0.0], dtype=np.float32)
                high = np.full(6, 100.0, dtype=np.float32)
        else:
            low, high = SINGLE_LIMITS_DEG.T.copy()
            low[5] = 0.0
        reshaped[:, row, :] = np.clip(reshaped[:, row, :], low, high)
    result = reshaped.reshape(-1, num_arms * 6)
    return result[0] if single else result


class _LiftGraspStackController:
    """Real-robot Stack controller: reuses Lift's grasp, then carries directly onto green with guaranteed release."""

    required_cameras = ("front", "right_wrist")

    def __init__(self, lift_ctrl, stack_ctrl):
        self.lift_ctrl = lift_ctrl
        self.stack_ctrl = stack_ctrl
        self.reset()

    def reset(self):
        self.lift_ctrl.reset()
        self.stack_ctrl.reset()
        self._stage = "grasp"
        self._green_samples: list[tuple[np.ndarray, float]] = []
        self._green_xy: np.ndarray | None = None
        self._green_yaw = 0.0
        self._place_moves: list[tuple[str, np.ndarray, int]] = []
        self._place_idx = 0
        self._place_tick = 0
        self._start_q: np.ndarray | None = None
        self._target_q: np.ndarray | None = None
        self._last_cmd: np.ndarray | None = None
        self._grasp_steps = 0

    def _sample_green(self, obs) -> None:
        try:
            poses = self.stack_ctrl.planner.estimator.estimate(obs, ("red", "green"), {})
            if "green" in poses and np.isfinite(poses["green"].xy_m).all():
                self._green_samples.append(
                    (np.asarray(poses["green"].xy_m, dtype=np.float64), float(poses["green"].yaw_rad))
                )
                xs = [p[0][0] for p in self._green_samples]
                ys = [p[0][1] for p in self._green_samples]
                self._green_xy = np.array([float(np.median(xs)), float(np.median(ys))], dtype=np.float64)
                self._green_yaw = float(np.median([p[1] for p in self._green_samples]))
        except Exception:
            pass

    def _plan_place(self, measured_right: np.ndarray, obs) -> None:
        from embodied_project.controllers.tabletop.geometry import BASES, kinematics, reachable_hover
        from embodied_project.controllers.tabletop.planner import TOOLS
        from embodied_project.rig import CUBE_HALF_SIZE_M

        if self._green_xy is None:
            self._sample_green(obs)
        if self._green_xy is None:
            self._green_xy = np.array([0.226, -0.179], dtype=np.float64)

        planner = self.lift_ctrl.planner
        res_off = planner.residual.offset(self._green_xy, BASES["right"], placing=False)
        place_z_extra = float(os.environ.get("EMBODIED_STACK_Z_EXTRA_M", "0.003"))
        place_xyz = np.r_[self._green_xy, 3.0 * CUBE_HALF_SIZE_M + place_z_extra] + res_off
        carry_xyz = place_xyz + np.array([0.0, 0.0, 0.068])
        retreat_xyz = place_xyz + np.array([0.0, 0.0, 0.078])

        heading = float(getattr(planner, "heading", self._green_yaw))
        model = kinematics("right")
        tool_loaded = TOOLS["lift"][1]
        tool_open = TOOLS["lift"][0]

        def solve_safe(xyz, opening, seed, tool):
            for h in (heading, self._green_yaw, 0.0):
                try:
                    return model.grasp(xyz, h, opening, seed, tool)
                except ValueError:
                    pass
            return reachable_hover(lambda p: model.grasp(p, 0.0, opening, seed, tool), xyz, {}, "right", 4)

        q_carry = solve_safe(carry_xyz, 0.09, measured_right, tool_loaded)
        q_lower = solve_safe(place_xyz, 0.09, q_carry, tool_loaded)
        q_open = q_lower.copy()
        q_open[5] = 0.95
        q_retreat = solve_safe(retreat_xyz, 0.95, q_open, tool_open)

        self._place_moves = [
            ("carry", q_carry, 30),
            ("lower", q_lower, 26),
            ("open", q_open, 22),
            ("retreat", q_retreat, 22),
        ]
        self._place_idx = 0
        self._place_tick = 0
        self._start_q = None
        self._target_q = None

    def __call__(self, obs) -> np.ndarray:
        from embodied_project.conventions import ARM_INDEX

        row = ARM_INDEX["right"]
        if self._stage == "grasp":
            if len(self._green_samples) < 3:
                self._sample_green(obs)
            cmd = np.asarray(self.lift_ctrl(obs), dtype=np.float32)
            self._last_cmd = cmd.copy()
            self._grasp_steps += 1
            if self.lift_ctrl.planner.finished or self._grasp_steps >= 190:
                self._plan_place(self._last_cmd[row].copy(), obs)
                self._stage = "place"
            return cmd

        if self._stage == "place":
            if self._place_idx >= len(self._place_moves):
                self._stage = "hold"
                return self._last_cmd.copy()
            name, target, steps = self._place_moves[self._place_idx]
            if self._place_tick == 0:
                self._start_q = self._last_cmd[row].copy()
                self._target_q = np.asarray(target, dtype=np.float32).copy()
            self._place_tick += 1
            frac = min(1.0, self._place_tick / (0.80 * steps))
            q_cmd = self._start_q + frac * (self._target_q - self._start_q)
            if name == "open":
                q_cmd[:5] = self._start_q[:5]
            self._last_cmd[row] = q_cmd
            if self._place_tick >= steps:
                self._place_tick = 0
                self._place_idx += 1
                if self._place_idx >= len(self._place_moves):
                    self._stage = "hold"
            return self._last_cmd.copy()

        return self._last_cmd.copy()


def _load_cached_controller(task: str, device: str, root: Path, *, sort_direct: bool | None = None):
    from embodied_project.policy import PolicyContext, policies

    root = Path(root).resolve()
    direct = (task == "sort" and _env_flag("EMBODIED_SORT_DIRECT", True)) if sort_direct is None else bool(sort_direct)
    key = (str(root), task, device, direct)
    controller = _CONTROLLER_CACHE.get(key)
    if controller is not None:
        return controller

    data = manifest(root)
    item = data["tasks"][task]
    verify_files(root, {k: data["files"][k] for k in [*item["assets"], item["actor"]]})
    spec = policies(root)[item["controller"]]
    options = dict(artifact=item["actor"], sha256=item["sha256"], **item["controls"])
    if "device" in spec.schema:
        options["device"] = device
    controller = spec.build(PolicyContext(task, root=root), spec.configure(task, options, root))
    if task == "sort" and direct:
        controller.pickup_guard = None
        controller.planner.fast_handoff = False
        controller.planner.guarded_stages = False

    # Warm up PyTorch kernels once so the first live console step has no cold-start spike.
    dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_state = {"joint_position": np.zeros((2, 6), dtype=np.float32), "task_id": task, "prompt": task}
    dummy_images = {cam: dummy_rgb for cam in TASKS[task].cameras}
    controller.reset()
    controller(camera_observation(dummy_state, dummy_images))
    controller.reset()

    _CONTROLLER_CACHE[key] = controller
    return controller


@dataclass
class ConsolePolicyConfig:
    policy_type: PolicyMode = "single_arm"
    action_horizon: int = 1
    device: str | None = None
    pace_to_30hz: bool | None = None
    normalized: bool | None = None


class ConsolePolicyRunner:
    """Track 1 robot_console policy adapter supporting Lift, Stack and Sort."""

    def __init__(
        self,
        config: ConsolePolicyConfig | None = None,
        *,
        root: Path = PROJECT_ROOT,
        calibration: str | Path | None = None,
        left_calibration: str | Path | None = None,
        right_calibration: str | Path | None = None,
    ):
        cfg = config or ConsolePolicyConfig()
        if cfg.policy_type not in ("single_arm", "dual_arm"):
            raise ValueError("policy_type must be 'single_arm' or 'dual_arm'")
        self.config = cfg
        self.policy_type: PolicyMode = cfg.policy_type
        self.action_dim = 12 if cfg.policy_type == "dual_arm" else 6
        self.root = Path(root).resolve()
        self.device = select_inference_device(cfg.device)
        if cfg.pace_to_30hz is None:
            env_pace = os.environ.get("EMBODIED_PACE_30HZ", "1").strip().lower()
            self.pace_to_30hz = env_pace not in ("0", "false", "no", "off")
        else:
            self.pace_to_30hz = bool(cfg.pace_to_30hz)

        self._cal_overrides = (calibration, left_calibration, right_calibration)
        self._base_calibrations: dict[str, JointCalibration] = {}
        self.normalized = bool(cfg.normalized) if cfg.normalized is not None else False
        self._scales: dict[str, np.ndarray] | None = None
        self._active_task: str | None = None
        self._controller = None
        self._policy_steps = 0
        self._last_target: np.ndarray | None = None
        self._last_step_time: float | None = None

        # Pre-warm task controllers during initialization/reset so frame-0 observation-to-action latency stays <100ms.
        preload = ("sort",) if self.policy_type == "dual_arm" else ("lift", "stack")
        for task in preload:
            _load_cached_controller(task, self.device, self.root)
        if self.policy_type == "dual_arm":
            self._activate_task("sort")

    def _activate_task(self, task: str) -> None:
        if task not in self._base_calibrations:
            cal, left_cal, right_cal = self._cal_overrides
            self._base_calibrations[task] = load_arm_or_task_calibration(
                task,
                root=self.root,
                calibration=cal,
                left_calibration=left_cal,
                right_calibration=right_cal,
            )
        if task == "stack" and _env_flag("EMBODIED_STACK_USE_LIFT_GRASP", True):
            lift_ctrl = _load_cached_controller("lift", self.device, self.root)
            stack_ctrl = _load_cached_controller("stack", self.device, self.root)
            self._controller = _LiftGraspStackController(lift_ctrl, stack_ctrl)
        else:
            self._controller = _load_cached_controller(task, self.device, self.root)
        self._controller.reset()
        self._active_task = task
        self._policy_steps = 0
        self._last_target = None
        self._last_step_time = None

    def reset(self, **kwargs) -> None:
        # PolicyFileAdapter calls reset() first, then enable_normalized() when normalized=True.
        self.normalized = bool(self.config.normalized) if self.config.normalized is not None else False
        self._scales = None
        self._policy_steps = 0
        self._last_target = None
        self._last_step_time = None
        if self._controller is not None:
            self._controller.reset()

    def enable_normalized(self) -> None:
        self.normalized = True

    def set_normalized_scales(self, scales: dict[str, np.ndarray]) -> None:
        self._scales = {side: np.asarray(scale, dtype=np.float64).copy() for side, scale in scales.items()}

    def get_action(self, observation: dict) -> np.ndarray:
        from embodied_project.conventions import ARM_INDEX

        prompt = observation.get("prompt", "")
        if not prompt and isinstance(observation.get("task"), dict):
            prompt = observation["task"].get("prompt", "")
        task = resolve_console_task(self.policy_type, prompt)
        if task != self._active_task or self._controller is None:
            self._activate_task(task)

        layout = TASKS[task]
        cal = adapt_calibration(
            self._base_calibrations[task],
            layout,
            normalized=self.normalized,
            scales=self._scales,
        )
        inputs = course_input(layout, observation)
        rows = [ARM_INDEX[arm] for arm in layout.arms]
        measured = np.zeros((2, 6), dtype=np.float32)
        measured[rows] = cal.to_radians(inputs["state"]).reshape(-1, 6)
        state = {"joint_position": measured, "task_id": task, "prompt": inputs["prompt"]}
        images = {name: inputs["images"][name] for name in self._controller.required_cameras}
        command_rad = self._controller(camera_observation(state, images))
        cmd_send = apply_gripper_squeeze(command_rad, rows)
        raw_target = cal.from_radians(cmd_send[rows].reshape(-1))
        target = clamp_console_targets(raw_target, layout, normalized=self.normalized, scales=self._scales)

        now = time.monotonic()
        if (
            self.pace_to_30hz
            and self._policy_steps % 2 == 1
            and self._last_target is not None
            and self._last_step_time is not None
            and (now - self._last_step_time) < (1.0 / CONTROL_HZ + 0.008)
        ):
            mid = 0.5 * (self._last_target + target)
            mid = clamp_console_targets(mid, layout, normalized=self.normalized, scales=self._scales)
            chunk = np.stack((mid, target)).astype(np.float32)
        else:
            chunk = target[None, :].astype(np.float32)

        self._last_target = target.copy()
        self._last_step_time = now
        self._policy_steps += 1
        return chunk

    get_actions = get_action
