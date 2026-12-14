"""Desktop and headless console for the local SO-101 followers."""

import argparse
import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import queue
import signal
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

from camera_monitor import CAMERAS, capture
from lift_loop import JOINTS, PROMPT, RATE, run_lift

try:
    import tkinter as tk
    from tkinter import font as tkfont, ttk

    from PIL import Image, ImageTk

    from arm_port_finder import ArmPortFinder
except ImportError as error:
    GUI_IMPORT_ERROR = str(error)
else:
    GUI_IMPORT_ERROR = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy_adapter import PolicyFileAdapter
from joint_units import SINGLE_LIMITS_DEG, degrees_to_normalized, normalized_to_degrees

TASK_RUN_SECONDS = 45
GRIPPER_MAX_TORQUE = 1000  # 100% in Feetech register units.
CAMERA_MAX_AGE = 0.4
CAMERA_START_TIMEOUT = 8.0
HOME_TOLERANCE = np.array([20, 18, 12, 12, 15, 8])
RESET_GRIPPER_OPEN = 50.0
RESET_TOLERANCE = np.full(6, 3.0)
RESET_STEP = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 4.0])
RESET_PROGRESS = 0.5
RESET_STALL_READS = 30
ALL_JOINTS = slice(None)
CAMERA_ROLES = dict(zip(("left_wrist", "front", "right_wrist"), CAMERAS))
ARM_LABELS = {"left_arm": "Left arm", "right_arm": "Right arm"}
RUN_LOG = logging.getLogger("robot_console.run")


def log_run(event, **fields):
    if RUN_LOG.handlers:
        RUN_LOG.info(json.dumps({"time": time.time(), "event": event, **fields}))


@dataclass(frozen=True)
class Task:
    prompt: str
    homes: dict

    @property
    def camera_roles(self):
        if "left_arm" in self.homes:
            return {"front": "front", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
        return {"front": "front", "wrist": "right_wrist"}


@dataclass(frozen=True)
class ActionValues:
    raw: np.ndarray
    limited: np.ndarray
    sent: np.ndarray | None = None


# Mean first-frame joint positions from the local demonstrations, in policy order.
TASKS = {
    "lift": Task(PROMPT, {
        "right_arm": (8.16, -89.46, 88.48, 71.62, 7.98, 22.41),
    }),
    "stack": Task("stack the red cube on the green cube", {
        "right_arm": (3.14, -93.87, 92.35, 71.37, 3.92, 22.72),
    }),
    "sort": Task("sort the cubes by color", {
        "left_arm": (-4.34, -93.55, 91.68, 70.69, -2.18, 14.37),
        "right_arm": (8.83, -87.42, 89.96, 70.31, 3.60, 22.48),
    }),
}


class Stopped(Exception):
    pass


def resolve_submission(path):
    path = Path(path).expanduser().resolve()
    if path.suffix != ".py" or not path.is_file():
        raise ValueError("Policy file must be an existing .py file.")
    return path


def pose_mismatches(state, targets, joints, tolerance):
    problems = []
    for side, target in targets.items():
        position = state[side][joints]
        excess = np.abs(position - target) - tolerance
        index = int(np.argmax(excess))
        if excess[index] > 0:
            joint = JOINTS[joints][index]
            unit = "%" if joint == "gripper" else "°"
            problems.append(
                f"{ARM_LABELS[side]} {joint.replace('_', ' ')} is {position[index]:.1f}{unit}, "
                f"target {target[index]:.1f}{unit} (±{tolerance[index]:g}{unit})"
            )
    return problems


def normalized_scale(spans):
    """Degrees per normalized unit on this follower. Gripper stays in percent."""
    spans = np.asarray(spans, dtype=float)
    if spans.shape != (5,) or not np.all((spans > 0) & (spans <= 4095)):
        raise ValueError("Invalid calibrated encoder spans")
    return np.r_[spans * (360.0 / 4095.0 / 200.0), 1.0]


def limit_normalized(raw, scale):
    # Preserve the console's physical limits without treating a normalized
    # target as an angle. Leave in-range values untouched for LeRobot.
    low, high = SINGLE_LIMITS_DEG.T / scale
    low = np.maximum(low, [-100, -100, -100, -100, -100, 0])
    return np.clip(raw, low, np.minimum(high, 100))


class CommandGate:
    def __init__(self):
        self.latched = threading.Event()
        self.lock = threading.Lock()
        self.stop_requested = False

    def check(self):
        if self.stop_requested or self.latched.is_set():
            raise Stopped()

    def call(self, operation, *args, **kwargs):
        # A transaction already admitted may finish. No queue of commands is kept.
        with self.lock:
            self.check()
            return operation(*args, **kwargs)


class GatedConfigurationBus:
    """Let LeRobot configure the follower with a stop check between writes."""

    def __init__(self, bus, gate):
        self.bus = bus
        self.gate = gate

    def __getattr__(self, name):
        attribute = getattr(self.bus, name)
        if callable(attribute):
            return lambda *args, **kwargs: self.gate.call(attribute, *args, **kwargs)
        return attribute

    def configure_motors(self):
        # Route the individual reads and writes in LeRobot's setup through the gate.
        type(self.bus).configure_motors(self)

    def write(self, data_name, motor, value, **kwargs):
        if data_name == "Max_Torque_Limit" and motor == "gripper":
            value = GRIPPER_MAX_TORQUE
        return self.gate.call(self.bus.write, data_name, motor, value, **kwargs)

    @contextmanager
    def torque_disabled(self):
        for joint in JOINTS:
            self.disable_torque(joint)
        try:
            yield
        finally:
            if not self.gate.latched.is_set():
                for joint in JOINTS:
                    self.enable_torque(joint)


class CameraWorkers:
    def __init__(self, frames, capture_frame=capture):
        self.frames = frames
        self.capture_frame = capture_frame
        self.workers = {}

    def update(self, ports):
        changed = {
            role: (stop, worker)
            for role, (path, stop, worker) in self.workers.items()
            if ports.get(role) != path
        }
        for stop, _ in changed.values():
            stop.set()
        # A port may be moving to another role. Release all changed ports before opening any.
        if any(worker.is_alive() for _, worker in changed.values()):
            return False
        for role in changed:
            del self.workers[role]
        for role, path in ports.items():
            if role not in self.workers:
                _, _, pixel_format = CAMERA_ROLES[role]
                stop = threading.Event()
                worker = threading.Thread(
                    target=self.capture_frame, args=(path, pixel_format, self.frames, stop), daemon=True
                )
                self.workers[role] = (path, stop, worker)
                worker.start()
        return True

    def close(self):
        for _, stop, _ in self.workers.values():
            stop.set()
        for _, _, worker in self.workers.values():
            worker.join(timeout=0.5)


class Controller:
    def __init__(self, arms, frames, submission=None, simulation=None, normalized=True):
        self.arms = arms
        self.frames = frames
        self.simulation = simulation
        self.normalized = normalized
        self.scales = {}
        self.camera_ports = {} if simulation else {
            role: path for role, (path, _, _) in CAMERA_ROLES.items()
        }
        self.gate = CommandGate()
        self.set_submission(submission)
        self.action_values = {}

    def set_submission(self, path):
        self.submission = path
        self.policy = PolicyFileAdapter(path) if path else None

    def camera_workers(self):
        return CameraWorkers(self.frames, self.simulation.capture if self.simulation else capture)

    def set_simulation_task(self, name):
        self.camera_ports = self.simulation.select_task(name, TASKS[name])

    def open_robots(self, sides, robots, *, normalized=False):
        self.scales = {}
        if self.simulation:
            from console_simulation import SIMULATED_SPANS

            self.gate.check()
            robots.update((side, self.simulation.followers[side]) for side in sides)
            for side, robot in robots.items():
                if normalized:
                    self.scales[side] = normalized_scale(SIMULATED_SPANS[side])
                robot.set_units(self.scales.get(side, ()))
            return

        from lerobot.robots import make_robot_from_config
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

        configs = [self.arms[side] for side in sides]
        for side, (port, ident) in zip(sides, configs):
            if not port or not ident:
                raise RuntimeError(f"Configure the {ARM_LABELS[side].lower()} port and calibration ID.")
        if len({Path(port).resolve() for port, _ in configs}) != len(configs):
            raise RuntimeError("Each follower must use a different serial port.")
        for side, (port, ident) in zip(sides, configs):
            self.gate.check()
            if not Path(port).exists():
                raise RuntimeError(f"{side} serial port is missing: {port}")
            robot = make_robot_from_config(SOFollowerRobotConfig(
                port=port, id=ident, disable_torque_on_disconnect=False,
                num_read_retries=0, use_degrees=not normalized,
            ))
            robots[side] = robot
            if not robot.calibration:
                raise RuntimeError(f"No saved calibration for {side} ({ident}).")
            if normalized:
                joints = [robot.calibration[j] for j in JOINTS[:-1]]
                self.scales[side] = normalized_scale([j.range_max - j.range_min for j in joints])
            self.gate.call(robot.bus.connect)
            if not self.gate.call(lambda: robot.is_calibrated):
                raise RuntimeError(
                    f"{ARM_LABELS[side]} on {port} does not match {ident}.json. "
                    "Check the arm port and calibration ID before recalibrating."
                )
            modes = self.gate.call(robot.bus.sync_read, "Operating_Mode", normalize=False)
            if any(mode != 0 for mode in modes.values()):
                raise RuntimeError(f"Configure {side} for Feetech position mode before using the console.")

    def read_state(self, robots):
        state = {}
        for side, robot in robots.items():
            raw = self.gate.call(robot.get_observation)
            vector = np.asarray([raw[f"{joint}.pos"] for joint in JOINTS], dtype=np.float32)
            if not np.isfinite(vector).all():
                raise RuntimeError(f"Invalid position from {side}.")
            state[side] = vector
        return state

    def camera_samples(self, task):
        paths = {name: self.camera_ports[role] for name, role in task.camera_roles.items()}
        samples = {name: self.frames.get(path) for name, path in paths.items()}
        now = time.monotonic()
        for name, sample in samples.items():
            if sample is None or now - sample[0] > CAMERA_MAX_AGE:
                raise RuntimeError(f"No fresh frame from {name} ({paths[name]}).")
        log_run("camera_age", seconds={name: round(now - sample[0], 4)
                                      for name, sample in samples.items()})
        return samples

    @staticmethod
    def prepare_frame(frame):
        if frame.shape[:2] != (480, 640):
            frame = cv2.resize(frame, (640, 480))
        return frame

    def images(self, task_name):
        images = {}
        for name, (_, frame) in self.camera_samples(TASKS[task_name]).items():
            frame = self.prepare_frame(frame)
            images[name] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return images

    def observation(self, name, task, robots, *, require_home=False):
        images = self.images(name)
        state = self.read_state(robots)
        log_run("measured", joints={side: values.tolist() for side, values in state.items()})
        if require_home:
            degrees = {
                side: normalized_to_degrees(values, self.scales[side]) if self.match_stack_degrees
                else values * self.scales.get(side, 1.0)
                for side, values in state.items()
            }
            problems = pose_mismatches(degrees, task.homes, ALL_JOINTS, HOME_TOLERANCE)
            if problems:
                raise RuntimeError("Starting pose mismatch. " + ". ".join(problems) + ". Use Reset.")
        return {"images": images, "state": state, "task": {"name": name, "prompt": task.prompt}}

    def action(self, observation, count):
        self.gate.check()
        raw = None

        def capture_raw(values):
            nonlocal raw
            raw = values

        started = time.monotonic()
        action = self.policy.get_action(observation, strict=True, on_raw=capture_raw)
        expected_shape = (count * len(JOINTS),)
        if raw is None or raw.shape != expected_shape or action.shape != expected_shape:
            raise RuntimeError("Policy returned invalid joint targets.")
        if not np.isfinite(raw).all() or not np.isfinite(action).all():
            raise RuntimeError("Policy returned non-finite joint targets.")
        targets = action.reshape(count, len(JOINTS))
        if self.normalized:
            targets = np.stack([
                limit_normalized(row, self.scales[side])
                for side, row in zip(observation["state"], targets)
            ])
        self.action_values = {
            side: ActionValues(original, limited)
            for side, original, limited in zip(observation["state"], raw.reshape(targets.shape), targets)
        }
        log_run("policy_targets", seconds=round(time.monotonic() - started, 4), arms={
            side: {"raw": values.raw.tolist(), "limited": values.limited.tolist()}
            for side, values in self.action_values.items()
        })
        return targets

    def send(self, robot, target):
        return self.gate.call(robot.send_action, {
            f"{joint}.pos": float(value) for joint, value in zip(JOINTS, target)
        })

    def send_policy_target(self, side, robot, target):
        written = self.send(robot, target)
        sent = np.asarray([written[f"{joint}.pos"] for joint in JOINTS])
        # The follower bus clamps normalized gripper commands before encoding.
        sent[-1] = np.clip(sent[-1], 0.0, 100.0)
        values = self.action_values[side]
        self.action_values = {**self.action_values, side: ActionValues(values.raw, values.limited, sent)}
        log_run("command_sent", arm=side, target=sent.tolist())

    @property
    def match_stack_degrees(self):
        return bool(self.scales) and isinstance(self.policy, PolicyFileAdapter) and self.policy.match_stack_degrees

    def enable_hold(self, robots, state):
        for side, robot in robots.items():
            target = state[side]
            if self.match_stack_degrees:
                scale = self.scales[side]
                target = degrees_to_normalized(normalized_to_degrees(target, scale), scale)
            self.send(robot, target)
            for joint in JOINTS:
                self.gate.call(robot.bus.enable_torque, joint)

    def move_to_reset_targets(self, robots, targets, joints, phase, *, stall_tolerance=None):
        best_errors = {}
        stalled_reads = 0
        while True:
            tick = time.monotonic()
            state = self.read_state(robots)
            positions = {side: values[joints] for side, values in state.items()}
            errors = {side: targets[side] - positions[side] for side in robots}
            if all(np.all(np.abs(error) <= RESET_TOLERANCE[joints]) for error in errors.values()):
                return

            progressed = False
            for side, error in errors.items():
                remaining = np.abs(error)
                best = best_errors.setdefault(side, np.full_like(remaining, np.inf))
                improved = remaining <= best - RESET_PROGRESS
                if improved.any():
                    best[improved] = remaining[improved]
                    progressed = True
            stalled_reads = 0 if progressed else stalled_reads + 1
            if stalled_reads >= RESET_STALL_READS:
                tolerance = RESET_TOLERANCE[joints] if stall_tolerance is None else stall_tolerance
                problems = pose_mismatches(state, targets, joints, tolerance)
                if not problems:
                    return
                raise RuntimeError(f"Reset stalled while {phase}. " + ". ".join(problems) + ".")

            step = RESET_STEP[joints]
            for side, robot in robots.items():
                target = positions[side] + np.clip(errors[side], -step, step)
                self.gate.call(robot.send_action, {
                    f"{joint}.pos": float(value) for joint, value in zip(JOINTS[joints], target)
                })
            self.gate.latched.wait(max(0, 1 / RATE - (time.monotonic() - tick)))

    def home(self, task, robots):
        state = self.read_state(robots)
        self.enable_hold(robots, state)
        if not pose_mismatches(state, task.homes, ALL_JOINTS, RESET_TOLERANCE):
            return
        gripper = slice(-1, None)
        arm = slice(None, -1)
        self.move_to_reset_targets(
            robots, dict.fromkeys(robots, np.array([RESET_GRIPPER_OPEN])), gripper, "opening the gripper"
        )
        self.move_to_reset_targets(
            robots, {side: pose[arm] for side, pose in task.homes.items()}, arm, "returning the arm",
            stall_tolerance=HOME_TOLERANCE[arm],
        )
        self.move_to_reset_targets(
            robots, task.homes, ALL_JOINTS, "settling into the starting pose",
            stall_tolerance=HOME_TOLERANCE,
        )

    def configure_gripper_limits(self, robots):
        # Stack and Sort skip Lift's full follower configuration. Only unlock
        # a gripper if its saved limit needs changing. enable_hold re-engages it.
        if self.simulation is not None:
            return
        for side, robot in robots.items():
            bus = GatedConfigurationBus(robot.bus, self.gate)
            register = "Max_Torque_Limit"
            if bus.read(register, "gripper", normalize=False) == GRIPPER_MAX_TORQUE:
                continue
            bus.disable_torque("gripper")
            bus.write(register, "gripper", GRIPPER_MAX_TORQUE, normalize=False)
            if bus.read(register, "gripper", normalize=False) != GRIPPER_MAX_TORQUE:
                raise RuntimeError(f"Could not verify the gripper torque limit for {side}.")

    def run_lift(self, robots, task):
        robot = robots["right_arm"]
        bus = robot.bus
        robot.bus = GatedConfigurationBus(bus, self.gate)
        try:
            robot.configure()
        finally:
            robot.bus = bus

        def send(action):
            self.camera_samples(task)
            self.send_policy_target("right_arm", robot, action)

        run_lift(
            lambda: self.observation("lift", task, robots),
            lambda observation: self.action(observation, 1)[0],
            send,
            self.gate.latched.wait,
            seconds=TASK_RUN_SECONDS,
        )
        self.gate.check()

    def release_torque(self, robots):
        sides = (list(self.simulation.followers) if self.simulation else
                 [side for side, (port, _) in self.arms.items() if port])
        if not sides:
            raise RuntimeError("Configure an arm port before releasing torque.")
        self.open_robots(sides, robots)
        released = []
        failures = []
        for side, robot in robots.items():
            label = ARM_LABELS[side]
            try:
                self.gate.call(robot.bus.disable_torque)
            except ConnectionError as error:
                failures.append(f"{label}: {error}")
            else:
                released.append(label.lower())
        status = f"Torque released on {' and '.join(released)}." if released else ""
        if failures:
            raise RuntimeError(" ".join(filter(None, [status, "Torque release failed.", *failures])))
        return f"{status} Move the joints by hand."

    def execute(self, operation, name):
        log_run("operation_started", operation=operation, task=name,
                joint_units="normalized" if self.normalized and operation in ("check", "run") else "degrees",
                submission=str(self.submission) if self.submission else None,
                simulated=self.simulation is not None, joint_order=JOINTS,
                cameras=self.camera_ports,
                arms={side: {"port": port, "calibration_id": ident}
                      for side, (port, ident) in self.arms.items()})
        try:
            result = self.execute_operation(operation, name)
        except Stopped:
            log_run("operation_stopped", operation=operation, task=name)
            raise
        except (Exception, SystemExit) as error:
            log_run("operation_error", operation=operation, task=name,
                    error_type=type(error).__name__, message=str(error))
            raise
        log_run("operation_finished", operation=operation, task=name, result=result)
        return result

    def execute_operation(self, operation, name):
        task = TASKS[name]
        robots = {}
        try:
            if operation == "release":
                return self.release_torque(robots)
            if operation != "home":
                if self.policy is None:
                    raise RuntimeError("Choose a policy file before checking readiness.")
                self.camera_samples(task)
                self.policy.reset(task_name=name, normalized=self.normalized)
            self.open_robots(task.homes, robots, normalized=self.normalized and operation != "home")
            if operation == "home":
                self.home(task, robots)
                return "Starting pose verified. Check readiness before running."

            if name in ("stack", "sort") and self.normalized and self.submission is not None:
                self.policy.set_normalized_scales(self.scales)
            observation = self.observation(name, task, robots, require_home=True)
            if operation == "run" and name == "lift":
                self.run_lift(robots, task)
                return "Policy run finished. Followers are holding their last targets."
            action = self.action(observation, len(robots))
            self.camera_samples(task)
            if operation == "check":
                return "Readiness checks passed. Ready to run."

            self.configure_gripper_limits(robots)
            self.enable_hold(robots, self.read_state(robots))
            deadline = time.monotonic() + TASK_RUN_SECONDS
            tick = time.monotonic()
            while True:
                # Capture time may advance while the model is running. Abort on feed loss.
                self.camera_samples(task)
                for (side, robot), target in zip(robots.items(), action):
                    self.send_policy_target(side, robot, target)
                self.gate.latched.wait(max(0, 1 / RATE - (time.monotonic() - tick)))
                self.gate.check()
                if time.monotonic() >= deadline:
                    return "Policy run finished. Followers are holding their last targets."
                tick = time.monotonic()
                observation = self.observation(name, task, robots)
                action = self.action(observation, len(robots))
                if time.monotonic() >= deadline:
                    return "Policy run finished. Followers are holding their last targets."
        finally:
            for robot in robots.values():
                robot.bus.disconnect(disable_torque=False)


class Console:
    def __init__(self, root, controller):
        self.root = root
        self.controller = controller
        self.results = queue.SimpleQueue()
        self.busy = False
        self.ready = False
        self.closing = False
        self.task = tk.StringVar(value="lift")
        self.policy_path = tk.StringVar(value=str(controller.submission or ""))
        self.normalized = tk.BooleanVar(value=controller.normalized)
        self.status = tk.StringVar(value="Select a task, then check readiness.")
        self.prompt = tk.StringVar()
        self.feed_keys = {}
        self.feed_images = {}
        self.displayed_actions = None
        self.cameras = controller.camera_workers()
        self.camera_switching = False
        self.port_finder = None
        self.update_title()
        root.geometry("1450x845")
        root.minsize(1080, 725)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.stop())
        self.configure_styles()

        panel = ttk.Frame(root, padding=(24, 20))
        panel.pack(fill="both", expand=True)

        top = ttk.Frame(panel)
        top.pack(fill="x", pady=(0, 18))
        heading = "SO-101 Simulation" if controller.simulation else "SO-101 Robot Console"
        ttk.Label(top, text=heading, style="Title.TLabel").pack(side="left")
        self.stop_button = ttk.Button(top, text="Emergency stop (Esc)",
                                      style="Stop.TButton", command=self.stop)
        self.stop_button.pack(side="right")
        self.reset = ttk.Button(top, text="Reset stop", command=self.reset_stop)
        self.reset.pack(side="right", padx=(0, 8))

        policy_row = ttk.Frame(panel)
        policy_row.pack(fill="x", pady=(0, 14))
        ttk.Label(policy_row, text="Policy file").pack(side="left", padx=(0, 10))
        self.policy_entry = ttk.Entry(policy_row, textvariable=self.policy_path, font=self.body_font)
        self.policy_entry.pack(side="left", fill="x", expand=True)
        self.policy_entry.bind("<Return>", self.apply_policy_file)
        self.policy_apply_button = ttk.Button(policy_row, text="Apply file", command=self.apply_policy_file)
        self.policy_apply_button.pack(side="left", padx=(8, 0))
        self.policy_file_state = ttk.Label(policy_row, width=15, anchor="center")
        self.policy_file_state.pack(side="left", padx=(8, 0))
        self.units_toggle = ttk.Checkbutton(
            policy_row, text="Normalized · original calibration", variable=self.normalized,
            command=self.change_units,
        )
        self.units_toggle.pack(side="left", padx=(10, 0))

        feeds = ttk.Frame(panel)
        feeds.pack(fill="both", expand=True)
        self.tiles = {}
        self.feed_states = {}
        self.feed_ports = {}
        feeds.rowconfigure(0, weight=1)
        for column, (role, (_, name, _)) in enumerate(CAMERA_ROLES.items()):
            feeds.columnconfigure(column, weight=1, uniform="feed")
            card = ttk.Frame(feeds, style="Card.TFrame", padding=1)
            card.grid(row=0, column=column, sticky="nsew",
                      padx=(0 if column == 0 else 6, 0 if column == 2 else 6))
            header = ttk.Frame(card, style="Card.TFrame", padding=(12, 8))
            header.pack(fill="x")
            ttk.Label(header, text=name, style="CardTitle.TLabel").pack(anchor="w")
            self.feed_ports[role] = ttk.Label(header, text=self.feed_label(role),
                                             style="Meta.TLabel")
            self.feed_ports[role].pack(anchor="w")
            canvas = tk.Canvas(card, bg="#182230", bd=0, highlightthickness=0,
                               width=1, height=1)
            canvas.pack(fill="both", expand=True)
            image = canvas.create_image(0, 0)
            placeholder = canvas.create_text(0, 0, text="Waiting for camera",
                                             fill="#d0dae6", font=self.body_font)
            self.tiles[role] = (canvas, image, placeholder)
            footer = ttk.Frame(card, style="Card.TFrame", padding=(12, 7))
            footer.pack(fill="x")
            self.feed_states[role] = ttk.Label(footer, text="Offline", style="Offline.TLabel")
            self.feed_states[role].pack(side="left")

        actions = ttk.Frame(feeds, style="Card.TFrame", padding=(14, 12))
        actions.grid(row=0, column=3, sticky="nsew", padx=(12, 0))
        ttk.Label(actions, text="Policy actions", style="CardTitle.TLabel").pack(anchor="w")
        table_panel = ttk.Frame(actions, style="Card.TFrame")
        table_panel.pack(fill="both", expand=True, pady=(8, 6))
        self.action_table = ttk.Treeview(
            table_panel, columns=("joint", "raw", "limited", "target"), show="headings",
            height=5, selectmode="none", style="Action.Treeview",
        )
        scrollbar = ttk.Scrollbar(table_panel, orient="vertical", command=self.action_table.yview)
        scrollbar.pack(side="right", fill="y")
        self.action_table.configure(yscrollcommand=scrollbar.set)
        for key, heading, width in (
            ("joint", "Joint", 146), ("raw", "Raw", 54), ("limited", "Limited", 67),
            ("target", "Target", 67),
        ):
            anchor = "w" if key == "joint" else "e"
            self.action_table.heading(key, text=heading, anchor=anchor)
            self.action_table.column(key, width=width, minwidth=width, stretch=key == "joint", anchor=anchor)
        self.action_table.tag_configure("limited", foreground="#9b1c2b", background="#fff0f1")
        self.action_table.pack(side="left", fill="both", expand=True)
        self.units_label = ttk.Label(actions, style="Meta.TLabel")
        self.units_label.pack(anchor="w")
        self.port_widgets = []
        if not controller.simulation:
            ttk.Separator(actions).pack(fill="x", pady=12)
            self.build_port_controls(actions)

        task_panel = ttk.Frame(panel, style="Card.TFrame", padding=(14, 12))
        task_panel.pack(fill="x", pady=(14, 0))
        task_panel.columnconfigure(0, weight=1)
        task_info = ttk.Frame(task_panel, style="Card.TFrame")
        task_info.grid(row=0, column=0, sticky="w", padx=(0, 8))
        selector_row = ttk.Frame(task_info, style="Card.TFrame")
        selector_row.pack(anchor="w")
        ttk.Label(selector_row, text="Task", style="CardTitle.TLabel").pack(side="left", padx=(0, 10))
        self.selectors = []
        for name in TASKS:
            selector = ttk.Radiobutton(selector_row, text=name.capitalize(), value=name,
                                       variable=self.task, command=self.select_task,
                                       style="Task.TRadiobutton")
            selector.pack(side="left", padx=(0, 4))
            self.selectors.append(selector)
        ttk.Label(task_info, textvariable=self.prompt, style="Meta.TLabel").pack(anchor="w", pady=(6, 0))

        self.buttons = {}
        for column, (key, label) in enumerate(
            (("release", "Release torque"), ("home", "Reset"),
             ("check", "Check readiness"), ("run", "Run policy")), start=1
        ):
            style = "Run.TButton" if key == "run" else "TButton"
            button = ttk.Button(task_panel, text=label, style=style,
                                command=lambda op=key: self.start(op))
            button.grid(row=0, column=column, padx=(7, 0))
            self.buttons[key] = button

        status_row = ttk.Frame(panel)
        status_row.pack(fill="x", pady=(12, 0))
        self.indicator = ttk.Label(status_row, width=13, anchor="w", style="Indicator.TLabel")
        self.indicator.pack(side="left", anchor="n")
        status_text = ttk.Label(status_row, textvariable=self.status, style="Status.TLabel", justify="left")
        status_text.pack(side="left", fill="x", expand=True)
        status_row.bind("<Configure>", lambda event: status_text.configure(
            wraplength=max(200, event.width - self.indicator.winfo_reqwidth())))
        self.policy_path.trace_add("write", self.policy_file_edited)
        if not controller.simulation:
            for value in (*self.port_inputs.values(), *self.arm_ids.values()):
                value.trace_add("write", self.ports_edited)
        self.cameras.update(controller.camera_ports)
        self.select_task()
        self.tick()

    def update_title(self):
        title = "SO-101 Robot Console"
        if self.controller.simulation:
            title += " · Simulation"
        if self.controller.submission:
            title += f" · {self.controller.submission.name}"
        self.root.title(title)

    @property
    def policy_file_pending(self):
        return self.policy_path.get().strip() != str(self.controller.submission or "")

    def policy_file_edited(self, *_):
        self.ready = False
        self.refresh()

    def change_units(self):
        if self.busy or self.changing_ports:
            self.normalized.set(self.controller.normalized)
            return
        self.controller.normalized = self.normalized.get()
        self.select_task()
        if not self.controller.gate.latched.is_set():
            mode = "Normalized policy using saved calibration" if self.controller.normalized else "Degree policy"
            self.status.set(f"{mode}. Check readiness again.")

    def apply_policy_file(self, _event=None):
        if self.busy or self.changing_ports:
            return "break"
        value = self.policy_path.get().strip()
        try:
            path = resolve_submission(value) if value else None
        except (OSError, RuntimeError, ValueError) as error:
            self.status.set(str(error))
            return "break"
        self.controller.set_submission(path)
        self.policy_path.set(str(path or ""))
        self.update_title()
        self.select_task()
        if not self.controller.gate.latched.is_set():
            self.status.set(f"Selected {path.name}. Check readiness." if path else "Policy file cleared.")
        return "break"

    def feed_label(self, role):
        path = self.controller.camera_ports.get(role)
        if self.controller.simulation:
            return "Recorded video" if path else "Unused for this task"
        return path

    def build_port_controls(self, card):
        ports = ttk.Frame(card, style="Card.TFrame")
        ports.pack(fill="x")
        ports.columnconfigure(1, weight=1)
        ttk.Label(ports, text="Device ports", style="CardTitle.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 5)
        )
        self.port_inputs = {}
        self.arm_ids = {}
        labels = {role: name for role, (_, name, _) in CAMERA_ROLES.items()} | ARM_LABELS
        for row, (role, name) in enumerate(labels.items(), start=1):
            camera = role in CAMERA_ROLES
            current = self.controller.camera_ports[role] if camera else self.controller.arms[role][0]
            value = tk.StringVar(value=current or "")
            self.port_inputs[role] = value
            ttk.Label(ports, text=name, style="Meta.TLabel").grid(row=row, column=0, sticky="w", padx=(0, 6))
            dropdown = ttk.Combobox(ports, textvariable=value, width=16, font=self.body_font)
            dropdown.configure(postcommand=lambda box=dropdown, is_camera=camera:
                               self.list_ports(box, is_camera))
            dropdown.grid(row=row, column=1, sticky="ew", pady=2)
            self.port_widgets.append(dropdown)
            if not camera:
                ident = tk.StringVar(value=self.controller.arms[role][1] or "")
                self.arm_ids[role] = ident
                entry = ttk.Entry(ports, textvariable=ident, width=10, font=self.body_font)
                entry.grid(row=row, column=2, padx=(6, 0), pady=2)
                self.port_widgets.append(entry)
        ttk.Label(ports, text="Calibration ID", style="Meta.TLabel").grid(
            row=3, column=2, padx=(6, 0), sticky="s"
        )
        buttons = ttk.Frame(ports, style="Card.TFrame")
        buttons.grid(row=len(labels) + 1, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        for side in ARM_LABELS:
            button = ttk.Button(buttons, text=f"Find {side.split('_')[0]}",
                                command=lambda role=side: self.find_arm_port(role))
            button.pack(side="left", padx=(0, 4))
            self.port_widgets.append(button)
        self.apply_ports_button = ttk.Button(buttons, text="Apply ports", command=self.apply_ports)
        self.apply_ports_button.pack(side="right")
        self.port_widgets.append(self.apply_ports_button)

    def list_ports(self, dropdown, camera):
        dev = Path("/dev")
        patterns = ("video[0-9]*",) if camera else ("serial/by-id/*", "ttyACM*", "ttyUSB*")
        discovered = [str(path) for pattern in patterns for path in sorted(dev.glob(pattern))]
        configured = (self.controller.camera_ports.values() if camera
                      else (port for port, _ in self.controller.arms.values()))
        dropdown.configure(values=tuple(dict.fromkeys(
            path for path in (*configured, *discovered, dropdown.get()) if path
        )))

    @property
    def changing_ports(self):
        return self.camera_switching or self.port_finder is not None

    def find_arm_port(self, side):
        if self.busy or self.changing_ports:
            return

        def finish(port):
            self.port_finder = None
            self.select_task()
            if port and not self.controller.gate.latched.is_set():
                self.status.set(f"{ARM_LABELS[side]} port detected. Click Apply ports.")
            if port:
                self.port_inputs[side].set(port)

        try:
            self.port_finder = ArmPortFinder(self.root, ARM_LABELS[side], finish)
        except OSError as error:
            self.status.set(f"Could not start lerobot-find-port. {error}")
            return
        self.select_task()

    def selected_ports(self):
        cameras = {role: self.port_inputs[role].get().strip() for role in CAMERA_ROLES}
        arms = {
            role: (self.port_inputs[role].get().strip(), self.arm_ids[role].get().strip())
            for role in ARM_LABELS
        }
        return cameras, arms

    @property
    def ports_pending(self):
        if self.controller.simulation:
            return False
        return self.selected_ports() != (self.controller.camera_ports, self.controller.arms)

    def ports_edited(self, *_):
        self.ready = False
        if not self.controller.gate.latched.is_set():
            if self.ports_pending:
                self.status.set("Port changes pending. Click Apply ports before continuing.")
            else:
                self.status.set("Using the active ports. Check readiness again.")
        self.refresh()

    def apply_ports(self):
        if self.busy or self.changing_ports:
            return
        cameras, arms = self.selected_ports()
        camera_paths = {Path(path).resolve() for path in cameras.values() if path}
        if len(camera_paths) != len(cameras):
            self.status.set("Choose a different port for each camera.")
            return
        arm_ports = [Path(port).resolve() for port, _ in arms.values() if port]
        if len(set(arm_ports)) != len(arm_ports):
            self.status.set("Both arms point to the same device. Choose a different port for each arm, then Apply ports.")
            return
        self.controller.camera_ports = cameras
        self.controller.arms = arms
        for role, label in self.feed_ports.items():
            label.configure(text=cameras[role])
        self.camera_switching = not self.cameras.update(cameras)
        self.select_task()
        if not self.controller.gate.latched.is_set():
            if self.camera_switching:
                self.status.set("Switching camera ports…")
            else:
                self.status.set(f"Ports applied. Left {arms['left_arm'][0]} · Right {arms['right_arm'][0]}. "
                                "Check readiness again.")

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        surface, card, text, muted = "#edf1f6", "#ffffff", "#172334", "#42536a"
        border, accent = "#ccd6e3", "#2056a2"
        families = {name.casefold() for name in tkfont.families(self.root)}
        family = next((name for name in ("Inter", "Noto Sans", "DejaVu Sans")
                       if name.casefold() in families),
                      tkfont.nametofont("TkDefaultFont", root=self.root).actual("family"))
        self.body_font = tkfont.Font(root=self.root, family=family, size=-16)
        heading = (family, -17, "bold")
        self.root.option_add("*TCombobox*Listbox.font", self.body_font)
        self.root.configure(background=surface)
        style.configure(".", font=self.body_font)
        style.configure("TFrame", background=surface)
        style.configure("TLabel", background=surface, foreground=text)
        style.configure("TCheckbutton", background=surface, foreground=text)
        style.configure("Card.TFrame", background=card)
        style.configure("CardTitle.TLabel", background=card, foreground=text, font=heading)
        style.configure("Meta.TLabel", background=card, foreground=muted)
        style.configure("Live.TLabel", background=card, foreground="#136340")
        style.configure("Offline.TLabel", background=card, foreground="#875417")
        style.configure("Indicator.TLabel", foreground=accent, font=(family, -19, "bold"))
        style.configure("Title.TLabel", font=(family, -28, "bold"))
        style.configure("Status.TLabel", foreground=text, font=(family, -19))
        style.configure("TSeparator", background=border)
        style.configure("Action.Treeview", background=card, fieldbackground=card, foreground=text,
                        bordercolor=border, relief="flat", rowheight=self.body_font.metrics("linespace") + 8)
        style.configure("Action.Treeview.Heading", background=surface, foreground=text,
                        bordercolor=border, relief="flat", font=heading, padding=(5, 5))
        style.configure("TButton", background=card, foreground=text, bordercolor=border,
                        lightcolor=card, darkcolor=card, focuscolor=accent, padding=(10, 7))
        style.map("TButton", background=[("disabled", surface), ("active", "#e0ebf9")],
                  foreground=[("disabled", "#596b82")],
                  bordercolor=[("focus", accent)])
        style.configure("Run.TButton", background=accent, foreground=card, bordercolor=accent,
                        lightcolor=accent, darkcolor=accent, font=heading)
        style.map("Run.TButton", background=[("disabled", surface), ("active", "#184683")],
                  foreground=[("disabled", "#596b82")])
        style.configure("Stop.TButton", background="#a12232", foreground=card, bordercolor="#a12232",
                        lightcolor="#a12232", darkcolor="#a12232", focuscolor=card, font=heading)
        style.map("Stop.TButton", background=[("active", "#84182a")])
        style.configure("Task.TRadiobutton", background=card, foreground=text, padding=(6, 5),
                        indicatorbackground=card, indicatorforeground=accent, focuscolor=accent)
        style.map("Task.TRadiobutton", background=[("active", "#e0ebf9")],
                  foreground=[("disabled", "#596b82"), ("selected", accent)],
                  indicatorbackground=[("selected", "#dbe9fb")])
        for field in ("TEntry", "TCombobox"):
            style.configure(field, background=surface, fieldbackground=card, foreground=text,
                            bordercolor=border, lightcolor=card, darkcolor=card, padding=(4, 3))
            style.map(field, bordercolor=[("focus", accent)],
                      fieldbackground=[("disabled", surface)],
                      foreground=[("disabled", "#596b82")])

    def select_task(self, _event=None):
        name = self.task.get()
        simulation = self.controller.simulation
        if simulation and simulation.task_name != name:
            self.controller.set_simulation_task(name)
            for role, label in self.feed_ports.items():
                label.configure(text=self.feed_label(role))
            self.camera_switching = not self.cameras.update(self.controller.camera_ports)
        self.ready = False
        self.controller.action_values = {}
        self.prompt.set(TASKS[name].prompt.capitalize())
        if not self.controller.gate.latched.is_set():
            self.status.set("Use Reset if needed, then Check readiness.")
        self.refresh()

    def refresh(self):
        stopped = self.controller.gate.latched.is_set()
        changing = self.busy or self.changing_ports
        pending = self.ports_pending
        available = not changing and not stopped and not pending
        edit_state = "disabled" if changing else "normal"
        self.policy_entry.configure(state=edit_state)
        self.policy_apply_button.configure(state=edit_state)
        self.units_toggle.configure(state=edit_state)
        self.policy_file_state.configure(text=(
            "Unapplied" if self.policy_file_pending else "Active" if self.controller.submission else "No file selected"
        ))
        for widget in self.port_widgets:
            widget.configure(state="disabled" if changing else "normal")
        for selector in self.selectors:
            selector.configure(state="disabled" if changing else "normal")
        self.indicator.configure(text=("Stop latched" if stopped else "Working" if changing
                                       else "Apply ports" if pending
                                       else "Ready" if self.ready else "Standby"))
        for key, button in self.buttons.items():
            enabled = available
            if key in ("check", "run"):
                enabled = enabled and self.controller.policy is not None and not self.policy_file_pending
            if key == "run":
                enabled = enabled and self.ready
            button.configure(state="normal" if enabled else "disabled")
        self.reset.configure(state="normal" if stopped and not self.busy else "disabled")

    def start(self, operation):
        if self.busy or self.changing_ports or self.controller.gate.latched.is_set():
            return
        if self.ports_pending:
            self.ports_edited()
            return
        if operation in ("check", "run") and self.policy_file_pending:
            return
        if operation == "run" and not self.ready:
            return
        self.busy = True
        self.ready = False
        self.controller.action_values = {}
        self.status.set({"release": "Releasing torque on the configured arms…",
                         "home": "Opening grippers, then returning to the starting pose…",
                         "check": "Checking cameras, followers and policy…",
                         "run": "Running policy…"}[operation])
        if operation == "run" and self.task.get() == "lift":
            self.status.set("Running Lift for up to 45 seconds. Press Esc or Emergency Stop to end early.")
        self.refresh()
        name = self.task.get()
        threading.Thread(target=self.work, args=(operation, name), daemon=True).start()

    def work(self, operation, name):
        try:
            result = self.controller.execute(operation, name)
            self.results.put((operation == "check", result))
        except Stopped:
            self.results.put((False, "Stopped."))
        except (Exception, SystemExit) as error:
            self.results.put((False, str(error) or type(error).__name__))

    def stop(self):
        self.controller.gate.latched.set()
        self.ready = False
        self.status.set("Stop latched. An in-flight transaction may finish and followers may hold their last targets.")
        self.refresh()

    def reset_stop(self):
        if self.busy:
            return
        self.controller.gate.latched.clear()
        self.select_task()

    def close(self):
        self.stop()
        self.closing = True
        if self.port_finder:
            self.port_finder.close()
        if not self.busy:
            self.root.destroy()

    def show_actions(self):
        values = self.controller.action_values
        if values is self.displayed_actions:
            return
        self.displayed_actions = values
        unit = "Normalized −100 to 100" if values and self.controller.normalized else "Angles in °"
        self.units_label.configure(text=f"Target shows the {'policy command' if values else 'reset pose'}.\n"
                                        f"{unit} · gripper in %.")
        table = self.action_table
        active_rows = []
        for side, targets in TASKS[self.task.get()].homes.items():
            action = values.get(side)
            prefix = "L" if side == "left_arm" else "R"
            for index, (joint, target) in enumerate(zip(JOINTS, targets)):
                row = f"{side}:{joint}"
                active_rows.append(row)
                policy_fields = ("—", "—")
                tags = ()
                if action is not None:
                    raw, limited = action.raw[index], action.limited[index]
                    sent = action.sent[index] if action.sent is not None else None
                    policy_fields = (f"{raw:.1f}", f"{limited:.1f}")
                    target = limited if sent is None else sent
                    if (not np.isfinite(raw) or not np.isfinite(limited)
                            or not np.isclose(raw, limited)
                            or (joint == "gripper" and not 0 <= limited <= 100)
                            or (sent is not None and not np.isclose(limited, sent))):
                        tags = ("limited",)
                fields = (f"{prefix} {joint.replace('_', ' ')}", *policy_fields, f"{target:.1f}")
                if table.exists(row):
                    table.item(row, values=fields, tags=tags)
                else:
                    table.insert("", "end", iid=row, values=fields, tags=tags)
        for row in table.get_children():
            if row not in active_rows:
                table.delete(row)

    def tick(self):
        if self.camera_switching and self.cameras.update(self.controller.camera_ports):
            self.camera_switching = False
            self.select_task()
        try:
            self.ready, message = self.results.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            if self.closing:
                self.root.destroy()
                return
            if self.controller.gate.latched.is_set():
                self.ready = False
            else:
                self.status.set(message)
            self.refresh()
        self.show_actions()
        now = time.monotonic()
        for role, (canvas, image, placeholder) in self.tiles.items():
            path = self.controller.camera_ports.get(role)
            sample = self.controller.frames.get(path)
            live = sample is not None and now - sample[0] <= CAMERA_MAX_AGE
            width, height = canvas.winfo_width(), canvas.winfo_height()
            key = (sample[0] if live else None, path, width, height)
            if self.feed_keys.get(role) == key or min(width, height) < 2:
                continue
            was_live = self.feed_keys.get(role, (None,))[0] is not None
            self.feed_keys[role] = key
            if live != was_live:
                self.feed_states[role].configure(
                    text="Live" if live else "Offline",
                    style="Live.TLabel" if live else "Offline.TLabel")
            canvas.coords(image, width // 2, height // 2)
            canvas.coords(placeholder, width // 2, height // 2)
            if live:
                frame = sample[1]
                source_height, source_width = frame.shape[:2]
                scale = min(width / source_width, height / source_height)
                size = (max(1, round(source_width * scale)), max(1, round(source_height * scale)))
                pixels = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)))
                canvas.itemconfigure(image, image=photo)
                self.feed_images[role] = photo
            else:
                canvas.itemconfigure(image, image="")
                self.feed_images.pop(role, None)
            canvas.itemconfigure(placeholder, state="hidden" if live else "normal")
        self.root.after(15, self.tick)


def run_headless(controller, operation, name):
    cameras = controller.camera_workers()
    interrupted_by = signal.SIGINT

    def request_stop(signum, _frame):
        nonlocal interrupted_by
        interrupted_by = signum
        # A signal may arrive while this thread is inside Event.wait().
        controller.gate.stop_requested = True

    handlers = {
        signum: signal.signal(signum, request_stop)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        if controller.simulation:
            controller.set_simulation_task(name)
            print("Simulation mode. Using recorded video and virtual followers.", flush=True)
        if operation in ("check", "run"):
            task = TASKS[name]
            controller.gate.check()
            cameras.update({role: controller.camera_ports[role] for role in task.camera_roles.values()})
            print(f"Waiting for {name.capitalize()} cameras…", flush=True)
            deadline = time.monotonic() + CAMERA_START_TIMEOUT
            while True:
                controller.gate.check()
                try:
                    controller.camera_samples(task)
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        log_run("camera_start_error", task=name, cameras=controller.camera_ports)
                        raise
                    controller.gate.latched.wait(0.1)
                else:
                    break
            print(f"Checking {name.capitalize()} readiness…", flush=True)
            print(controller.execute("check", name), flush=True)
            controller.gate.check()

        if operation != "check":
            if operation == "run":
                print(f"Running {name.capitalize()}. Press Ctrl+C to stop.", flush=True)
            controller.gate.check()
            result = controller.execute("home" if operation == "reset" else operation, name)
            controller.gate.check()
            if result:
                print(result, flush=True)
        return 0
    except Stopped:
        print("Stopped. Followers may hold their last targets.", file=sys.stderr, flush=True)
        return 128 + interrupted_by
    except (Exception, SystemExit) as error:
        print(str(error) or type(error).__name__, file=sys.stderr, flush=True)
        return 1
    finally:
        controller.gate.latched.set()
        cameras.close()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    # Supply the path to your dummy_eval.py directly after robot_console.py.
    parser.add_argument("submission", nargs="?", type=Path,
                        help="Student Python file using the Track 1 dummy_eval.py interface")
    parser.add_argument("--headless", action="store_true", help="Run a console operation in the terminal")
    parser.add_argument("--normalized", action=argparse.BooleanOptionalAction, default=True,
                        help="Use normalized policy units with each follower's saved calibration (default on)")
    parser.add_argument("--recordings", type=Path, default=ROOT / "data" / "eai",
                        help="Simulation directory containing task folders")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "outputs" / "console_logs",
                        help="Directory for session diagnostic logs")
    parser.add_argument("--simulate", action="store_true", help="Use recorded video and virtual followers")
    parser.add_argument("--task", choices=TASKS, help="Task for headless mode (default: lift)")
    parser.add_argument("--operation", choices=("reset", "check", "run", "release"),
                        help="Headless operation. Run checks readiness before moving.")
    parser.add_argument("--right-port", default="", help="Right follower serial device")
    parser.add_argument("--right-id", default="", help="Right follower calibration ID")
    parser.add_argument("--left-port", default="", help="Left follower serial device")
    parser.add_argument("--left-id", default="", help="Left follower calibration ID")
    parser.add_argument("--left-camera", help="Video device for the left wrist camera")
    parser.add_argument("--front-camera", help="Video device for the front camera")
    parser.add_argument("--right-camera", help="Video device for the right wrist camera")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.headless and args.operation is None:
        parser.error("--headless requires --operation")
    if not args.headless and (args.operation or args.task):
        parser.error("--operation and --task require --headless")
    if not args.headless and GUI_IMPORT_ERROR:
        parser.error(f"Desktop console dependencies are unavailable. {GUI_IMPORT_ERROR}")
    if args.submission is not None:
        try:
            args.submission = resolve_submission(args.submission)
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
    if args.headless and args.operation in ("check", "run") and args.submission is None:
        parser.error("Provide the path to your dummy_eval.py for check or run")
    if args.simulate:
        from console_simulation import ConsoleSimulation

        controller = Controller({}, {}, submission=args.submission,
                                simulation=ConsoleSimulation(args.recordings.resolve()))
    else:
        controller = Controller({
            "left_arm": (args.left_port, args.left_id),
            "right_arm": (args.right_port, args.right_id),
        }, {}, submission=args.submission)
        for role, path in (("left_wrist", args.left_camera), ("front", args.front_camera),
                           ("right_wrist", args.right_camera)):
            if path is not None:
                controller.camera_ports[role] = path
        paths = {Path(path).resolve() for path in controller.camera_ports.values() if path}
        if len(paths) != len(CAMERA_ROLES):
            parser.error("choose a different port for each camera")
    controller.normalized = args.normalized
    if controller.normalized:
        print("Normalized policy enabled. Using original follower ranges for joint inputs and targets.")
    try:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=time.strftime("console-%Y%m%d-%H%M%S-"),
            suffix=".jsonl", dir=args.log_dir, delete=False,
        )
    except OSError as error:
        parser.error(f"Could not open the diagnostic log. {error}")
    handler = logging.StreamHandler(log_file)
    RUN_LOG.setLevel(logging.INFO)
    RUN_LOG.propagate = False
    RUN_LOG.addHandler(handler)
    print(f"Console log: {Path(log_file.name).resolve()}", flush=True)
    try:
        if args.headless:
            return run_headless(controller, args.operation, args.task or "lift")

        root = tk.Tk()
        console = Console(root, controller)
        try:
            root.mainloop()
        finally:
            controller.gate.latched.set()
            if console.port_finder:
                console.port_finder.close()
            console.cameras.close()
    finally:
        RUN_LOG.removeHandler(handler)
        handler.close()
        log_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
