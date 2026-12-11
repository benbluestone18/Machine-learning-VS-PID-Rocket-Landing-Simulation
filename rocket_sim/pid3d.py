"""
Classical controller for the 3D rocket: the same cascaded PID loops as
the 2D controller (pid_controller.py), with the sideways and attitude
loops run for both horizontal directions.

  1. VERTICAL:  unchanged from 2D.
  2. SIDEWAYS:  X and Z position and speed -> a target lean, as a
                direction and an amount (capped at 15 degrees).
  3. ATTITUDE:  target lean vs. actual lean -> the two gimbal angles.
                The ring hinge turns the rocket about its body X axis and
                the engine hinge about its body Z axis.

The tilt error is measured as a rotation: "which axis, and how far, would
turn the rocket's long axis onto the target direction". Working it out in
body coordinates means the controller still steers the right way if the
rocket has rolled.
"""

import math

import numpy as np

from rocket_sim import rotation3d as rot
from rocket_sim.physics import GRAVITY
from rocket_sim.physics3d import FUEL, OMEGA, QUAT, VX, VY, VZ, X, Y, Z
from rocket_sim.pid_controller import PIDController


class PIDController3D:
    # Same gains as the 2D controller, so any difference in results comes
    # from flying in 3D, not from retuning.
    DESCENT_GAIN = PIDController.DESCENT_GAIN
    TOUCHDOWN_SPEED = PIDController.TOUCHDOWN_SPEED
    MAX_DESCENT = PIDController.MAX_DESCENT
    KP_VERTICAL = PIDController.KP_VERTICAL
    KI_VERTICAL = PIDController.KI_VERTICAL
    KP_SIDE = PIDController.KP_SIDE
    KI_SIDE = PIDController.KI_SIDE
    KD_SIDE = PIDController.KD_SIDE
    MAX_TILT = PIDController.MAX_TILT
    KP_ATTITUDE = PIDController.KP_ATTITUDE
    KD_ATTITUDE = PIDController.KD_ATTITUDE

    def __init__(self, vehicle, dt):
        self.vehicle = vehicle
        self.dt = dt
        self.reset()

    def reset(self):
        self.vertical_integral = 0.0
        self.side_integral = np.zeros(2)   # [x, z]

    def height_above_ground(self, state):
        """Height of the feet above the ground, assuming the rocket is near upright."""
        _, com_y, _ = self.vehicle.mass_properties(state[FUEL])
        return state[Y] - (com_y - self.vehicle.leg_foot_y)

    def act(self, state, gimbal_now):
        """Return (throttle, [ring angle, engine angle])."""
        v = self.vehicle
        mass, com_y, pitch_inertia = v.mass_properties(state[FUEL])
        q = state[QUAT]
        up = rot.rotate(q, rot.UP)            # rocket's long axis, in world coordinates

        # 1. VERTICAL: identical to 2D. up[1] is cos(tilt); the gimbal's
        # small extra tilt is ignored here (it was a tiny correction in 2D).
        h = max(self.height_above_ground(state), 0.0)
        target_vy = -min(self.TOUCHDOWN_SPEED + self.DESCENT_GAIN * h, self.MAX_DESCENT)
        vy_error = target_vy - state[VY]
        self.vertical_integral = np.clip(self.vertical_integral + vy_error * self.dt, -2.0, 2.0)
        wanted_accel_y = self.KP_VERTICAL * vy_error + self.KI_VERTICAL * self.vertical_integral
        thrust = mass * (GRAVITY + wanted_accel_y) / max(up[1], 0.5)
        throttle = thrust / v.max_thrust

        # 2. SIDEWAYS: the 2D loop, once for X and once for Z.
        pos = np.array([state[X], state[Z]])
        vel = np.array([state[VX], state[VZ]])
        self.side_integral = np.clip(self.side_integral + pos * self.dt, -5.0, 5.0)
        wanted_accel = -(self.KP_SIDE * pos + self.KI_SIDE * self.side_integral
                         + self.KD_SIDE * vel)
        # Lean the long axis toward the wanted acceleration. Small angles:
        # leaning by angle a pushes sideways at about g * a.
        lean = wanted_accel / GRAVITY                     # [toward +x, toward +z] (rad)
        size = np.linalg.norm(lean)
        if size > self.MAX_TILT:
            lean *= self.MAX_TILT / size
        size = min(size, self.MAX_TILT)
        horizontal = lean / size * math.sin(size) if size > 0 else np.zeros(2)
        target_up = np.array([horizontal[0], math.cos(size), horizontal[1]])

        # 3. ATTITUDE: the rotation that takes `up` onto `target_up`, in body
        # coordinates. For small angles its size is the tilt error.
        error_world = np.cross(up, target_up)
        q_inverse = q * np.array([1.0, -1.0, -1.0, -1.0])
        error_body = rot.rotate(q_inverse, error_world)
        omega = state[OMEGA]
        wanted = self.KP_ATTITUDE * error_body - self.KD_ATTITUDE * omega

        # Each hinge makes torque = -lever * thrust * sin(angle) about its
        # own axis (see physics3d.py), so solve for the angle, as in 2D.
        lever = com_y - v.gimbal_pivot_y
        actual_thrust = float(np.clip(throttle, v.min_throttle, 1.0)) * v.max_thrust

        def hinge(wanted_accel):
            s = -pitch_inertia * wanted_accel / (lever * actual_thrust)
            return math.asin(float(np.clip(s, -1.0, 1.0)))

        # wanted = [about body X, about body Y (roll), about body Z].
        # Roll can't be controlled by the engine, so wanted[1] is unused.
        return throttle, [hinge(wanted[0]), hinge(wanted[2])]
