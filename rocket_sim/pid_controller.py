"""
Classical controller: cascaded PID loops.

"Cascaded" means loops feed into each other:

  1. VERTICAL:  height -> target descent speed -> throttle.
     The target speed shrinks as the ground gets closer
     (fast when high, about 1 m/s at touchdown).

  2. SIDEWAYS:  sideways position and speed -> how far to tilt.
     To move toward the pad the rocket leans its thrust that way.

  3. ATTITUDE:  target tilt vs. actual tilt -> gimbal angle.
     The gimbal swings the engine, which twists the rocket
     toward the target tilt.

Each loop uses P (react to the error now), I (react to error that has
built up over time, e.g. steady wind) and/or D (react to how fast the
error is changing, which damps overshoot).

For the 3D version the SIDEWAYS and ATTITUDE loops simply run twice,
once per horizontal direction.
"""

import math

import numpy as np

from .physics import FUEL, GRAVITY, OMEGA, THETA, VX, VY, X, Y


class PIDController:
    # --- Vertical loop ---
    DESCENT_GAIN = 0.3      # target descent speed per metre of height (1/s)
    TOUCHDOWN_SPEED = 0.8   # m/s, target speed just above the ground
    MAX_DESCENT = 7.0       # m/s, never descend faster than this
    KP_VERTICAL = 2.0       # 1/s
    KI_VERTICAL = 0.5       # 1/s^2

    # --- Sideways loop ---
    KP_SIDE = 0.5           # 1/s^2
    KI_SIDE = 0.05          # 1/s^3
    KD_SIDE = 1.4           # 1/s
    MAX_TILT = math.radians(15.0)

    # --- Attitude loop ---
    KP_ATTITUDE = 9.0       # 1/s^2
    KD_ATTITUDE = 6.0       # 1/s

    def __init__(self, vehicle, dt, touchdown_speed=None, descent_gain=None, max_descent=None):
        """The three descent-profile settings can be overridden to change priorities."""
        self.vehicle = vehicle
        self.dt = dt  # controller time step (s)
        if touchdown_speed is not None:
            self.TOUCHDOWN_SPEED = touchdown_speed
        if descent_gain is not None:
            self.DESCENT_GAIN = descent_gain
        if max_descent is not None:
            self.MAX_DESCENT = max_descent
        self.reset()

    def reset(self):
        self.vertical_integral = 0.0
        self.side_integral = 0.0

    def height_above_ground(self, state):
        """Height of the feet above the ground, assuming the rocket is near upright."""
        _, com_y, _ = self.vehicle.mass_properties(state[FUEL])
        return state[Y] - (com_y - self.vehicle.leg_foot_y)

    def act(self, state, gimbal_now):
        v = self.vehicle
        mass, com_y, inertia = v.mass_properties(state[FUEL])
        theta, omega = state[THETA], state[OMEGA]

        # 1. VERTICAL: pick a target descent speed for this height.
        h = max(self.height_above_ground(state), 0.0)
        target_vy = -min(self.TOUCHDOWN_SPEED + self.DESCENT_GAIN * h, self.MAX_DESCENT)
        vy_error = target_vy - state[VY]
        self.vertical_integral = np.clip(self.vertical_integral + vy_error * self.dt, -2.0, 2.0)
        wanted_accel_y = self.KP_VERTICAL * vy_error + self.KI_VERTICAL * self.vertical_integral
        # Thrust needed = weight + extra for the wanted acceleration,
        # divided by cos(tilt) because a tilted engine pushes up less.
        thrust = mass * (GRAVITY + wanted_accel_y) / max(math.cos(theta + gimbal_now), 0.5)
        throttle = thrust / v.max_thrust

        # 2. SIDEWAYS: wanted sideways acceleration toward the pad (x = 0).
        self.side_integral = np.clip(self.side_integral + state[X] * self.dt, -5.0, 5.0)
        wanted_accel_x = -(self.KP_SIDE * state[X] + self.KI_SIDE * self.side_integral
                           + self.KD_SIDE * state[VX])
        # Leaning by theta pushes sideways at about -g * theta (small angles).
        target_theta = float(np.clip(-wanted_accel_x / GRAVITY, -self.MAX_TILT, self.MAX_TILT))

        # 3. ATTITUDE: twist toward the target tilt, damped by the tilt rate.
        wanted_angular_accel = self.KP_ATTITUDE * (target_theta - theta) - self.KD_ATTITUDE * omega
        # torque = inertia * angular accel, and torque = -lever * thrust * sin(gimbal)
        lever = com_y - v.gimbal_pivot_y
        actual_thrust = float(np.clip(throttle, v.min_throttle, 1.0)) * v.max_thrust
        sin_gimbal = -inertia * wanted_angular_accel / (lever * actual_thrust)
        gimbal = math.asin(float(np.clip(sin_gimbal, -1.0, 1.0)))

        return throttle, gimbal
