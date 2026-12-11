"""
3D orientation maths for the 3D simulation, using quaternions.

Why quaternions? In 2D the rocket's orientation is one number, its tilt
angle. In 3D it can tilt in two directions and spin, and storing that as
three angles breaks down at certain orientations ("gimbal lock"). A
quaternion stores an orientation as four numbers [w, x, y, z] that never
break down, and they are cheap to update every time step.

The idea in plain words: any orientation can be reached from upright by
one rotation, by some angle, about some axis. The quaternion for that is

    q = [cos(angle/2), sin(angle/2) * axis]

Coordinates (same as the CAD and the 2D sim): +Y is up, X and Z are the
two horizontal directions. The rocket's long axis is its body +Y axis,
so an upright rocket has q = [1, 0, 0, 0] (no rotation).
"""

import numpy as np

UP = np.array([0.0, 1.0, 0.0])


def identity():
    """The 'no rotation' quaternion: an upright rocket."""
    return np.array([1.0, 0.0, 0.0, 0.0])


def from_axis_angle(axis, angle):
    """Quaternion for a rotation of `angle` radians about `axis`."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    half = angle / 2
    return np.concatenate(([np.cos(half)], np.sin(half) * axis))


def multiply(q, r):
    """Combine two rotations: first r, then q (the Hamilton product)."""
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = r
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def normalize(q):
    """Scale q back to length 1. Rounding errors slowly stretch it."""
    return q / np.linalg.norm(q)


def rotate(q, v):
    """Turn vector v from body coordinates into world coordinates."""
    w, x, y, z = q
    # Rotation matrix form of the quaternion (equivalent to q * v * q^-1).
    m = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return m @ np.asarray(v, dtype=float)


def derivative(q, omega_body):
    """
    How fast q changes when the rocket spins at angular velocity
    omega_body (rad/s, measured in body coordinates): dq/dt = q * [0, w] / 2.
    The simulation integrates this with RK4, like any other state.
    """
    return 0.5 * multiply(q, np.concatenate(([0.0], omega_body)))


def tilt(q):
    """Angle (rad) between the rocket's long axis and straight up."""
    axis_world = rotate(q, UP)
    return float(np.arccos(np.clip(axis_world @ UP, -1.0, 1.0)))
