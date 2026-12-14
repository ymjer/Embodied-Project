"""Shared control loop for the standalone Lift runner and desktop console."""

import time

RATE = 30
PROMPT = "lift the cube"
FRONT_CAM = "/dev/video4"
WRIST_CAM = "/dev/video0"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def run_lift(read_observation, predict, send, wait, *, seconds=None):
    """Run a fresh observation, inference and send before each 1/30-second sleep."""
    deadline = time.monotonic() + seconds if seconds is not None else float("inf")
    while time.monotonic() < deadline:
        observation = read_observation()
        action = predict(observation)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        send(action)
        wait(min(1 / RATE, remaining))
