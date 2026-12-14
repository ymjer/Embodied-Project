"""Conversions between native SO-101 joint units and float32 degree values."""

import numpy as np


# Joint position limits in console order. The gripper uses the normalized percentage scale.
SINGLE_LIMITS_DEG = np.array([
    [-110.0, 110.0],
    [-100.0, 100.0],
    [-97.0, 97.0],
    [-95.0, 95.0],
    [-158.0, 163.0],
    [-10.0, 100.0],
], dtype=np.float32)


def _spans(scale):
    # Invert degrees per normalized unit. The gripper is already in percent.
    return np.rint(np.asarray(scale[:5], dtype=float) * (4095 * 200 / 360))


def normalized_to_degrees(position, scale):
    """Recover the same reading as LeRobot's degree mode for an encoder sample."""
    native = np.asarray(position, dtype=np.float32)
    spans = _spans(scale)
    ticks = np.rint((native[..., :5].astype(float) + 100) / 200 * spans)
    # Leave continuous inputs (e.g. simulated poses) between ticks untouched.
    encoded = (ticks / spans * 200 - 100).astype(np.float32)
    degrees = (native * scale).astype(np.float32)
    degrees[..., :5] = np.where(
        encoded == native[..., :5], (ticks - spans / 2) * 360 / 4095, degrees[..., :5]
    )
    return degrees


def degrees_to_normalized(target, scale):
    """Match the integer tick LeRobot would encode from the degree target."""
    degrees = np.asarray(target, dtype=np.float32)
    spans = _spans(scale)
    native = (degrees / scale).astype(np.float32)
    # Both modes truncate after adding the integer range minimum. At a tick
    # boundary float32 rounding can put the normalized value on the wrong side.
    wanted = np.floor(degrees[..., :5].astype(float) * 4095 / 360 + spans / 2)
    joints = native[..., :5]
    actual = np.floor((joints.astype(float) + 100) / 200 * spans)
    direction = np.where(actual < wanted, np.float32(np.inf), np.float32(-np.inf))
    np.nextafter(joints, direction, out=joints, where=actual != wanted)
    # Native mode cannot represent ticks outside the saved calibration.
    np.clip(joints, -100, 100, out=joints)
    return native
