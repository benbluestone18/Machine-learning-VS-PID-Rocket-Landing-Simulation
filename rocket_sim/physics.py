"""
2D rigid-body physics for the landing rocket.

The rocket moves in the vertical X-Y plane (Y is up) and can tilt
(rotate about the Z axis). The CAD gimbal's pitch hinge, also about Z,
steers it.

State vector (7 numbers):
    x, y      position of the centre of mass (m)
    vx, vy    velocity of the centre of mass (m/s)
    theta     tilt from vertical (rad). Positive = counter-clockwise,
              i.e. the nose leans toward -x.
    omega     tilt rate (rad/s)
    fuel      propellant left (kg)

Sign conventions:
    The body "up" axis is  u = (-sin(theta), cos(theta)).
    The engine gimbal angle delta rotates the engine counter-clockwise
    relative to the body, so thrust points along
        d = (-sin(theta + delta), cos(theta + delta)).
    Thrust acts at the gimbal pivot, a distance L below the centre of mass.
    The torque about the centre of mass works out to
        torque = -L * T * sin(delta)
    so a positive gimbal angle turns the rocket clockwise.
"""

import math

import numpy as np

GRAVITY = 9.81      # m/s^2
AIR_DENSITY = 1.225  # kg/m^3, sea level

# Index names for the state vector, so code reads state[Y] not state[1].
X, Y, VX, VY, THETA, OMEGA, FUEL = range(7)


def body_up(theta):
    """Unit vector along the rocket's long axis (toward the nose)."""
    return np.array([-math.sin(theta), math.cos(theta)])


def thrust_direction(theta, delta):
    """Unit vector the thrust pushes along (engine axis, toward the nose)."""
    return np.array([-math.sin(theta + delta), math.cos(theta + delta)])


def drag_force(vehicle, theta, velocity, wind_x):
    """
    Simple aerodynamic drag. The air's velocity relative to the rocket is
    split into a component along the body (small frontal area) and one
    across it (large side area). Each produces a drag force opposing it.
    """
    v_rel = velocity - np.array([wind_x, 0.0])
    up = body_up(theta)
    side = np.array([math.cos(theta), math.sin(theta)])
    v_axial = v_rel @ up
    v_side = v_rel @ side

    r = vehicle.body_radius
    cda_axial = 0.75 * math.pi * r ** 2      # drag coefficient x frontal area
    cda_side = 1.0 * (2 * r * vehicle.length)  # drag coefficient x side area

    return -0.5 * AIR_DENSITY * (cda_axial * abs(v_axial) * v_axial * up
                                 + cda_side * abs(v_side) * v_side * side)


def derivatives(state, vehicle, thrust, delta, wind_x):
    """
    How fast each part of the state is changing right now.
    This is Newton's second law, F = m a, for moving, and
    torque = I * angular acceleration, for turning.
    """
    theta, omega, fuel = state[THETA], state[OMEGA], state[FUEL]
    if fuel <= 0.0:
        thrust = 0.0  # out of fuel: the engine stops

    mass, com_y, inertia = vehicle.mass_properties(fuel)
    lever = com_y - vehicle.gimbal_pivot_y  # pivot sits this far below the CoM

    velocity = np.array([state[VX], state[VY]])
    force = (thrust * thrust_direction(theta, delta)
             + np.array([0.0, -mass * GRAVITY])
             + drag_force(vehicle, theta, velocity, wind_x))
    accel = force / mass

    torque = -lever * thrust * math.sin(delta)
    angular_accel = torque / inertia

    return np.array([
        state[VX], state[VY],          # position changes by velocity
        accel[0], accel[1],            # velocity changes by acceleration
        omega,                         # tilt changes by tilt rate
        angular_accel,                 # tilt rate changes by angular acceleration
        -vehicle.fuel_flow(thrust),    # fuel goes down as it burns
    ])


def rk4_step(state, dt, vehicle, thrust, delta, wind_x):
    """
    Advance the state by dt seconds with the Runge-Kutta 4 method:
    look at the slope at the start, twice in the middle and at the end
    of the step, then take a weighted average. It is far more accurate
    than one big straight-line step.
    """
    def f(s):
        return derivatives(s, vehicle, thrust, delta, wind_x)

    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    new_state = state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    new_state[FUEL] = max(new_state[FUEL], 0.0)
    return new_state


class Simulation:
    """
    One landing attempt. Holds the rocket's state plus the engine's
    actual gimbal angle (which lags behind the command), and steps time.
    """

    def __init__(self, vehicle, state, dt=0.01, thrust_scale=1.0):
        self.vehicle = vehicle
        self.state = np.array(state, dtype=float)
        self.dt = dt
        self.time = 0.0
        self.gimbal = 0.0    # actual engine angle (rad)
        self.throttle_cmd = vehicle.min_throttle
        self.throttle = vehicle.min_throttle  # actual throttle (lags the command)
        self.thrust = 0.0
        # Real engines differ slightly from their rating. The controller is
        # NOT told this number; it has to cope with it.
        self.thrust_scale = thrust_scale

    def apply_limits(self, throttle_cmd, gimbal_cmd):
        """
        Clip commands to what the hardware can do, then move the hardware
        toward them: the gimbal at its maximum rate, and the throttle with a
        short lag (an engine can't change thrust instantly).
        """
        v = self.vehicle
        self.throttle_cmd = float(np.clip(throttle_cmd, v.min_throttle, 1.0))
        self.throttle += (self.throttle_cmd - self.throttle) * min(self.dt / v.throttle_lag, 1.0)
        target = float(np.clip(gimbal_cmd, -v.gimbal_max, v.gimbal_max))
        max_move = v.gimbal_rate * self.dt
        self.gimbal += float(np.clip(target - self.gimbal, -max_move, max_move))

    def step(self, throttle_cmd, gimbal_cmd, wind_x=0.0):
        """Advance one time step (dt) with the given commands."""
        self.apply_limits(throttle_cmd, gimbal_cmd)
        self.thrust = self.throttle * self.vehicle.max_thrust * self.thrust_scale
        self.state = rk4_step(self.state, self.dt, self.vehicle,
                              self.thrust, self.gimbal, wind_x)
        self.time += self.dt

    def foot_positions(self):
        """World (x, y) of the left and right landing-leg feet."""
        v = self.vehicle
        s = self.state
        _, com_y, _ = v.mass_properties(s[FUEL])
        up = body_up(s[THETA])
        side = np.array([math.cos(s[THETA]), math.sin(s[THETA])])
        com = np.array([s[X], s[Y]])
        down = v.leg_foot_y - com_y  # foot height measured from the CoM (negative)
        return [com + down * up + sign * v.leg_foot_x * side for sign in (-1, 1)]

    def touched_down(self):
        """True once either foot reaches the ground (y = 0)."""
        return min(p[1] for p in self.foot_positions()) <= 0.0
