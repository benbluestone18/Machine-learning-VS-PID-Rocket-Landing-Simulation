"""
3D rigid-body physics for the landing rocket.

This is the 2D model (physics.py) extended to three dimensions. The rocket
can now drift in both horizontal directions, tilt in any direction, and
spin about its long axis. The engine uses both gimbal axes from the CAD.

State vector (14 numbers):
    x, y, z         position of the centre of mass (m); Y is up
    vx, vy, vz      velocity of the centre of mass (m/s)
    qw, qx, qy, qz  orientation as a quaternion (see rotation3d.py)
    wx, wy, wz      angular velocity in BODY coordinates (rad/s);
                    wy is roll (spin about the long axis)
    fuel            propellant left (kg)

Engine gimbal (matches the CAD joints):
    The ring tilts the engine about the body X axis (angle gimbal_x), and
    the engine tilts inside the ring about the body Z axis (angle gimbal_z).
    With gimbal_x = 0 this is exactly the 2D model: gimbal_z is the 2D
    "delta", and motion stays in the X-Y plane.

Roll: thrust passes through the long axis, so the engine can never make
the rocket spin about it. Nothing in this model creates roll either, so
roll stays at zero unless the rocket starts with some.
"""

import numpy as np

from rocket_sim import rotation3d as rot
from rocket_sim.physics import AIR_DENSITY, GRAVITY

# Index names for the state vector.
X, Y, Z, VX, VY, VZ, QW, QX, QY, QZ, WX, WY, WZ, FUEL = range(14)
POS = slice(X, Z + 1)
VEL = slice(VX, VZ + 1)
QUAT = slice(QW, QZ + 1)
OMEGA = slice(WX, WZ + 1)


def thrust_direction_body(gimbal_x, gimbal_z):
    """
    Unit vector, in body coordinates, that the thrust pushes along.
    Start with the body's +Y axis, tilt it about Z (the engine hinge),
    then about X (the ring hinge).
    """
    sz, cz = np.sin(gimbal_z), np.cos(gimbal_z)
    sx, cx = np.sin(gimbal_x), np.cos(gimbal_x)
    return np.array([-sz, cz * cx, cz * sx])


def drag_force(vehicle, q, velocity, wind):
    """
    Same simple drag as the 2D model: the air's velocity relative to the
    rocket is split into a part along the body (small frontal area) and a
    part across it (large side area), and each is opposed separately.
    """
    v_rel = velocity - wind
    up = rot.rotate(q, rot.UP)
    v_axial = v_rel @ up
    v_side = v_rel - v_axial * up          # the sideways part, as a vector
    side_speed = np.linalg.norm(v_side)

    r = vehicle.body_radius
    cda_axial = 0.75 * np.pi * r ** 2
    cda_side = 1.0 * (2 * r * vehicle.length)
    return -0.5 * AIR_DENSITY * (cda_axial * abs(v_axial) * v_axial * up
                                 + cda_side * side_speed * v_side)


def derivatives(state, vehicle, thrust, gimbal_x, gimbal_z, wind):
    """
    How fast each part of the state is changing right now.

    Moving:  F = m a, as in 2D but with 3D vectors.
    Turning: torque = I * angular acceleration, plus one new 3D term,
             -omega x (I omega), which appears whenever a body spins about
             more than one axis at once (Euler's rotation equations).
    """
    fuel = state[FUEL]
    if fuel <= 0.0:
        thrust = 0.0

    q = state[QUAT]
    omega = state[OMEGA]
    mass, com_y, pitch_inertia = vehicle.mass_properties(fuel)
    inertia = np.array([pitch_inertia, vehicle.roll_inertia(fuel), pitch_inertia])
    lever = com_y - vehicle.gimbal_pivot_y

    # Forces, in world coordinates.
    thrust_body = thrust * thrust_direction_body(gimbal_x, gimbal_z)
    force = (rot.rotate(q, thrust_body)
             + np.array([0.0, -mass * GRAVITY, 0.0])
             + drag_force(vehicle, q, state[VEL], wind))

    # Torque, in body coordinates: thrust acts at the gimbal pivot,
    # `lever` metres below the centre of mass (torque = r x F).
    pivot = np.array([0.0, -lever, 0.0])
    torque = np.cross(pivot, thrust_body)
    angular_accel = (torque - np.cross(omega, inertia * omega)) / inertia

    deriv = np.zeros(14)
    deriv[POS] = state[VEL]
    deriv[VEL] = force / mass
    deriv[QUAT] = rot.derivative(q, omega)
    deriv[OMEGA] = angular_accel
    deriv[FUEL] = -vehicle.fuel_flow(thrust)
    return deriv


def rk4_step(state, dt, vehicle, thrust, gimbal_x, gimbal_z, wind):
    """Runge-Kutta 4 step, as in 2D, then re-normalise the quaternion."""
    def f(s):
        return derivatives(s, vehicle, thrust, gimbal_x, gimbal_z, wind)

    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    new_state = state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    new_state[QUAT] = rot.normalize(new_state[QUAT])
    new_state[FUEL] = max(new_state[FUEL], 0.0)
    return new_state


def initial_state(position, velocity=(0, 0, 0), q=None, omega=(0, 0, 0), fuel=3.0):
    """Build a 14-number state vector from readable pieces."""
    q = rot.identity() if q is None else q
    return np.concatenate((position, velocity, q, omega, [fuel])).astype(float)
