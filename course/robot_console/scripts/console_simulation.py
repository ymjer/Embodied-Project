"""Recorded camera feeds and virtual followers for console practice."""

import time

import av

from lift_loop import JOINTS, RATE

# Encoder spans from the original local followers, for recording-only mode.
SIMULATED_SPANS = {
    "left_arm": (2559, 2369, 2214, 2273, 4095),
    "right_arm": (2558, 2318, 2227, 2380, 4095),
}


class VirtualBus:
    def __init__(self):
        self.enabled = set()

    def enable_torque(self, motor=None):
        self.enabled.update(JOINTS if motor is None else (motor,))

    def disable_torque(self):
        self.enabled.clear()

    def disconnect(self, *, disable_torque):
        if disable_torque:
            self.disable_torque()


class VirtualFollower:
    def __init__(self, pose):
        self.bus = VirtualBus()
        self.positions = {f"{joint}.pos": float(value) for joint, value in zip(JOINTS, pose)}
        self.scale = {}

    def set_units(self, scale):
        # Store positions in degrees across unit switches and resets.
        self.scale = {f"{j}.pos": float(s) for j, s in zip(JOINTS, scale)}

    def configure(self):
        self.bus.enable_torque()

    def get_observation(self):
        return {k: v / self.scale.get(k, 1.0) for k, v in self.positions.items()}

    def send_action(self, action):
        for key, value in action.items():
            if key.removesuffix(".pos") in self.bus.enabled:
                self.positions[key] = (min(100.0, max(0.0, value)) if key == "gripper.pos"
                                       else value * self.scale.get(key, 1.0))
        return action


class ConsoleSimulation:
    def __init__(self, recordings):
        self.recordings = recordings
        self.task_name = None
        self.followers = {}

    def select_task(self, name, task):
        if name != self.task_name:
            self.followers = {
                side: VirtualFollower(task.homes.get(side, (0.0,) * len(JOINTS)))
                for side in ("left_arm", "right_arm")
            }
            self.task_name = name
        folder = self.recordings / name / "videos"
        return {
            role: str(folder / f"observation.images.{camera}" / "chunk-000" / "file-000.mp4")
            for camera, role in task.camera_roles.items()
        }

    @staticmethod
    def capture(path, _pixel_format, latest, stop):
        try:
            while not stop.is_set():
                with av.open(path) as recording:
                    tick = time.monotonic()
                    for frame in recording.decode(video=0):
                        if stop.is_set():
                            return
                        image = frame.to_ndarray(format="bgr24")
                        latest[path] = (time.monotonic(), image)
                        tick += 1 / RATE
                        if stop.wait(max(0, tick - time.monotonic())):
                            return
        except (OSError, av.FFmpegError):
            return
        finally:
            latest.pop(path, None)
