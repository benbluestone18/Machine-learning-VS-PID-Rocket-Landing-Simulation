"""
Vehicle model: the rocket's mass properties and engine.

The dry (empty) vehicle comes straight from the Fusion CAD export,
cad/exports/vehicle_params.json. This module adds:

  * propellant, modelled as a solid cylinder of liquid filling the tank
    from the bottom up. The fuel sits low (0.30-0.42 m), below the dry
    centre of mass (0.60 m), so a full tank pulls the centre of mass down
    and it rises as fuel burns. Sloshing is ignored. And
  * the engine: thrust, throttle range, fuel consumption and gimbal limits.

Coordinates (same as the CAD): body axis +Y, nozzle exit plane at y = 0.
All units are SI (metres, kilograms, seconds, newtons, radians).
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

G0 = 9.80665  # standard gravity, used to convert Isp into fuel flow (m/s^2)

REPO_ROOT = Path(__file__).resolve().parent.parent
CAD_PARAMS_PATH = REPO_ROOT / "cad" / "exports" / "vehicle_params.json"


@dataclass(frozen=True)
class Vehicle:
    # --- From CAD (dry vehicle) ---
    dry_mass: float            # kg
    dry_com_y: float           # m, height of dry centre of mass above nozzle exit
    dry_pitch_inertia: float   # kg*m^2, about the dry centre of mass
    dry_roll_inertia: float    # kg*m^2, about the long (body) axis
    gimbal_pivot_y: float      # m, height of the engine pivot above nozzle exit
    gimbal_max: float          # rad, mechanical gimbal limit
    leg_foot_x: float          # m, sideways distance of each foot from the axis
    leg_foot_y: float          # m, foot height relative to nozzle exit (negative = below)
    length: float              # m, nozzle exit to nose tip
    body_radius: float         # m

    # --- Propellant tank (inner dimensions, from the CAD parameters) ---
    tank_inner_radius: float   # m
    tank_bottom_y: float       # m, inner floor of the tank
    propellant_density: float  # kg/m^3
    propellant_capacity: float  # kg loaded at the start

    # --- Engine (fictional but physically consistent; see README) ---
    max_thrust: float          # N at 100% throttle
    min_throttle: float        # fraction of max thrust (engine can't throttle lower)
    isp: float                 # s, specific impulse (fuel efficiency)
    gimbal_rate: float         # rad/s, how fast the actuator can move the engine
    throttle_lag: float        # s, time constant of the engine's thrust response

    # ------------------------------------------------------------------
    def fuel_flow(self, thrust):
        """Fuel burned per second (kg/s) at a given thrust (N)."""
        return thrust / (self.isp * G0)

    def mass_properties(self, fuel):
        """
        Total mass, centre-of-mass height and pitch inertia for a given
        amount of fuel left in the tank (kg).

        Uses the parallel-axis theorem: each part's inertia about its own
        centre, plus mass x (distance to the combined centre)^2.
        """
        fuel = max(fuel, 0.0)
        m_dry, y_dry, i_dry = self.dry_mass, self.dry_com_y, self.dry_pitch_inertia
        if fuel == 0.0:
            return m_dry, y_dry, i_dry

        # Fuel column: a solid cylinder sitting on the tank floor.
        r = self.tank_inner_radius
        h = fuel / (self.propellant_density * math.pi * r ** 2)
        y_fuel = self.tank_bottom_y + h / 2
        # Inertia of a solid cylinder about a sideways axis through its centre.
        i_fuel = fuel * (3 * r ** 2 + h ** 2) / 12

        m = m_dry + fuel
        y_com = (m_dry * y_dry + fuel * y_fuel) / m
        inertia = (i_dry + m_dry * (y_dry - y_com) ** 2
                   + i_fuel + fuel * (y_fuel - y_com) ** 2)
        return m, y_com, inertia

    def roll_inertia(self, fuel):
        """
        Inertia about the rocket's long axis (kg*m^2) for a given amount of
        fuel. Used by the 3D simulation. The fuel column sits on the axis,
        so no parallel-axis term is needed: a solid cylinder spinning about
        its own axis has inertia m * r^2 / 2.
        """
        fuel = max(fuel, 0.0)
        return self.dry_roll_inertia + fuel * self.tank_inner_radius ** 2 / 2


def load_vehicle(path=CAD_PARAMS_PATH):
    """Build the Vehicle from the CAD export plus the engine/propellant choices."""
    with open(path) as f:
        cad = json.load(f)
    p = cad["params_mm"]  # raw CAD dimensions in millimetres
    mm = 1e-3

    return Vehicle(
        dry_mass=cad["dry_mass_kg"],
        dry_com_y=cad["center_of_mass_m"][1],
        dry_pitch_inertia=cad["pitch_inertia_about_com_kgm2"],
        dry_roll_inertia=cad["roll_inertia_about_com_kgm2"],
        gimbal_pivot_y=cad["gimbal_pivot_y_m"],
        gimbal_max=math.radians(cad["gimbal_max_deg"]),
        leg_foot_x=cad["leg_footprint_radius_m"],
        leg_foot_y=-cad["ground_clearance_m"],
        length=(p["tube_bottom_y"] + p["tube_length"] + p["nose_length"]) * mm,
        body_radius=cad["body_diameter_m"] / 2,
        tank_inner_radius=(p["tank_outer_radius"] - p["tank_wall"]) * mm,
        tank_bottom_y=(p["tank_bottom_y"] + p["tank_wall"]) * mm,
        propellant_density=800.0,   # roughly kerosene
        propellant_capacity=3.0,
        max_thrust=240.0,
        min_throttle=0.4,
        isp=200.0,
        gimbal_rate=math.radians(60.0),
        throttle_lag=0.15,
    )
