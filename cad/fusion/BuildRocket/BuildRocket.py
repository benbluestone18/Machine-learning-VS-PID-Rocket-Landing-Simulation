"""
BuildRocket.py -- Autodesk Fusion script
=======================================

Builds the CAD model of the self-landing TVC test vehicle ("hopper") and
exports everything the simulation needs:

    cad/exports/rocket.step            full assembly (STEP)
    cad/exports/rocket.stl             mesh for quick viewing (GitHub renders STL)
    cad/exports/rocket_iso.png         rendered image for the README
    cad/exports/vehicle_params.json    mass, centre of mass, pitch and roll inertia,
                                       gimbal geometry -> read by the simulation

How to run (Fusion):
    Utilities -> Scripts and Add-Ins -> "+" (add script) -> pick this folder
    -> select BuildRocket -> Run.

Coordinate system:
    The rocket's long axis is +Y. The nozzle exit plane is at Y = 0.
    The 2D simulation uses the X-Y plane and rotates about Z (pitch).

All dimensions below are in millimetres. Change a value in PARAMS and re-run
the script to regenerate the model and every export.
"""

import json
import math
import os
import traceback

import adsk.core
import adsk.fusion

# ---------------------------------------------------------------------------
# Design parameters (mm, degrees). Edit these, then re-run the script.
# ---------------------------------------------------------------------------
PARAMS = {
    # Airframe tube
    "body_outer_dia": 150.0,
    "body_wall": 2.5,
    "tube_bottom_y": 180.0,      # aft end of tube (engine hangs below this)
    "tube_length": 1200.0,

    # Nose cone (thin shell)
    "nose_length": 300.0,
    "nose_wall": 3.0,

    # Propellant tank (closed thin-walled cylinder inside the tube)
    "tank_outer_radius": 65.0,
    "tank_wall": 2.0,
    "tank_bottom_y": 300.0,
    "tank_top_y": 1100.0,

    # Bulkheads (solid discs that fill the tube's inner diameter)
    "bulkhead_thickness": 8.0,
    "thrust_bulkhead_y": 240.0,  # bottom face of the thrust bulkhead

    # Engine + gimbal
    "gimbal_pivot_y": 230.0,     # engine pivots about this point on the axis
    "chamber_radius": 25.0,
    "chamber_bottom_y": 150.0,
    "throat_radius": 14.0,
    "throat_y": 130.0,
    "nozzle_exit_radius": 45.0,  # nozzle exit plane is at y = 0
    "engine_wall": 3.0,
    "gimbal_ring_inner_r": 28.0,
    "gimbal_ring_outer_r": 34.0,
    "gimbal_ring_height": 16.0,
    "gimbal_max_deg": 8.0,       # actuator limit, recorded for the simulation

    # Landing legs (solid square struts, patterned around the axis)
    "leg_count": 4,
    "leg_attach_y": 420.0,       # where the leg meets the tube
    "leg_foot_radius": 450.0,    # radial distance of the foot from the axis
    "leg_foot_y": -100.0,        # foot height (below nozzle exit = clearance)
    "leg_section": 15.0,         # square cross-section size
}

# Materials: the first library material whose name contains one of these
# keywords (in order) is used. Names differ between Fusion versions, so the
# script searches instead of hard-coding one exact name.
MATERIAL_KEYWORDS = {
    "aluminum": ["Aluminum 6061", "Aluminum"],
    "steel": ["Steel, Alloy", "Steel"],
    "plastic": ["ABS Plastic", "ABS"],
}

# Which material each component gets.
COMPONENT_MATERIAL = {
    "Airframe": "aluminum",
    "NoseCone": "plastic",
    "PropellantTank": "aluminum",
    "Bulkheads": "aluminum",
    "Engine": "steel",
    "GimbalRing": "steel",
    "LandingLegs": "aluminum",
}

# Output folder: <repo>/cad/exports  (this file is <repo>/cad/fusion/BuildRocket/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "exports"))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def cm(mm):
    """Fusion's API always works in centimetres internally."""
    return mm / 10.0


def point(x_mm, y_mm):
    return adsk.core.Point3D.create(cm(x_mm), cm(y_mm), 0)


def draw_polygon(sketch, pts_mm):
    """Draw a closed polygon from (x, y) mm points, with connected corners."""
    lines = sketch.sketchCurves.sketchLines
    first = lines.addByTwoPoints(point(*pts_mm[0]), point(*pts_mm[1]))
    prev = first
    for p in pts_mm[2:]:
        prev = lines.addByTwoPoints(prev.endSketchPoint, point(*p))
    lines.addByTwoPoints(prev.endSketchPoint, first.startSketchPoint)


def new_component(root, name):
    occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    occ.component.name = name
    return occ.component


def revolve_polygon(comp, pts_mm, body_name):
    """Sketch a closed profile on the XY plane and revolve it 360 deg about Y."""
    sketch = comp.sketches.add(comp.xYConstructionPlane)
    sketch.name = body_name + "_profile"
    draw_polygon(sketch, pts_mm)
    profile = sketch.profiles.item(0)
    revolves = comp.features.revolveFeatures
    rev_in = revolves.createInput(
        profile,
        comp.yConstructionAxis,
        adsk.fusion.FeatureOperations.NewBodyFeatureOperation,
    )
    rev_in.setAngleExtent(False, adsk.core.ValueInput.createByString("360 deg"))
    feature = revolves.add(rev_in)
    body = feature.bodies.item(0)
    body.name = body_name
    return body


def find_material(app, keywords):
    """Return the first library material whose name contains a keyword."""
    for keyword in keywords:
        for i in range(app.materialLibraries.count):
            lib = app.materialLibraries.item(i)
            for j in range(lib.materials.count):
                mat = lib.materials.item(j)
                if keyword.lower() in mat.name.lower():
                    return mat
    return None


# ---------------------------------------------------------------------------
# Geometry builders (one Fusion component per physical part)
# ---------------------------------------------------------------------------
def build_airframe(root, p):
    comp = new_component(root, "Airframe")
    r_out = p["body_outer_dia"] / 2
    r_in = r_out - p["body_wall"]
    y0 = p["tube_bottom_y"]
    y1 = y0 + p["tube_length"]
    revolve_polygon(comp, [(r_in, y0), (r_out, y0), (r_out, y1), (r_in, y1)], "AirframeTube")
    return comp


def build_nose(root, p):
    comp = new_component(root, "NoseCone")
    r = p["body_outer_dia"] / 2
    y0 = p["tube_bottom_y"] + p["tube_length"]
    tip = y0 + p["nose_length"]
    t = p["nose_wall"]
    # Thin conical shell: outer surface, then inner surface offset by the wall.
    revolve_polygon(comp, [(r, y0), (0, tip), (0, tip - t * 3), (r - t, y0)], "NoseCone")
    return comp


def build_tank(root, p):
    comp = new_component(root, "PropellantTank")
    r = p["tank_outer_radius"]
    t = p["tank_wall"]
    y0, y1 = p["tank_bottom_y"], p["tank_top_y"]
    # "C"-shaped half-section -> revolves into a closed, hollow cylinder.
    revolve_polygon(
        comp,
        [(0, y0), (r, y0), (r, y1), (0, y1), (0, y1 - t), (r - t, y1 - t), (r - t, y0 + t), (0, y0 + t)],
        "PropellantTank",
    )
    return comp


def build_bulkheads(root, p):
    comp = new_component(root, "Bulkheads")
    r_in = p["body_outer_dia"] / 2 - p["body_wall"]
    t = p["bulkhead_thickness"]
    yb = p["thrust_bulkhead_y"]
    revolve_polygon(comp, [(0, yb), (r_in, yb), (r_in, yb + t), (0, yb + t)], "ThrustBulkhead")
    ytop = p["tube_bottom_y"] + p["tube_length"] - t
    revolve_polygon(comp, [(0, ytop), (r_in, ytop), (r_in, ytop + t), (0, ytop + t)], "ForwardBulkhead")
    return comp


def build_engine(root, p):
    comp = new_component(root, "Engine")
    w = p["engine_wall"]
    rc, yc = p["chamber_radius"], p["chamber_bottom_y"]
    rt, yt = p["throat_radius"], p["throat_y"]
    re = p["nozzle_exit_radius"]
    ytop = p["gimbal_pivot_y"]
    # Outer wall going down (chamber -> throat -> exit), inner wall coming back up.
    revolve_polygon(
        comp,
        [(rc, ytop), (rc, yc), (rt, yt), (re, 0), (re - w, 0), (rt - w, yt), (rc - w, yc), (rc - w, ytop)],
        "EngineChamberAndNozzle",
    )
    return comp


def build_gimbal_ring(root, p):
    comp = new_component(root, "GimbalRing")
    ri, ro = p["gimbal_ring_inner_r"], p["gimbal_ring_outer_r"]
    h = p["gimbal_ring_height"]
    yc = p["gimbal_pivot_y"]
    revolve_polygon(comp, [(ri, yc - h / 2), (ro, yc - h / 2), (ro, yc + h / 2), (ri, yc + h / 2)], "GimbalRing")
    return comp


def build_legs(root, p):
    comp = new_component(root, "LandingLegs")
    r_out = p["body_outer_dia"] / 2
    ax, ay = r_out, p["leg_attach_y"]
    fx, fy = p["leg_foot_radius"], p["leg_foot_y"]
    w = p["leg_section"]

    # Unit direction along the strut, and the normal that points away from the tube.
    dx, dy = fx - ax, fy - ay
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    sketch = comp.sketches.add(comp.xYConstructionPlane)
    sketch.name = "Leg_profile"
    draw_polygon(sketch, [(ax, ay), (fx, fy), (fx + nx * w, fy + ny * w), (ax + nx * w, ay + ny * w)])

    extrudes = comp.features.extrudeFeatures
    ext_in = extrudes.createInput(
        sketch.profiles.item(0), adsk.fusion.FeatureOperations.NewBodyFeatureOperation
    )
    # Symmetric about the XY plane so the leg is centred in Z.
    ext_in.setSymmetricExtent(adsk.core.ValueInput.createByReal(cm(w)), True)
    leg = extrudes.add(ext_in).bodies.item(0)
    leg.name = "Leg"

    bodies = adsk.core.ObjectCollection.create()
    bodies.add(leg)
    patterns = comp.features.circularPatternFeatures
    pat_in = patterns.createInput(bodies, comp.yConstructionAxis)
    pat_in.quantity = adsk.core.ValueInput.createByReal(float(p["leg_count"]))
    pat_in.totalAngle = adsk.core.ValueInput.createByString("360 deg")
    pat_in.isSymmetric = False
    patterns.add(pat_in)
    return comp, length


# ---------------------------------------------------------------------------
# Assembly: rigid structure + 2-axis gimbal
# ---------------------------------------------------------------------------
def occurrence_of(root, comp):
    return root.occurrencesByComponent(comp).item(0)


def add_gimbal_hinge(root, occ_one, occ_two, pivot_point, axis_direction, limit_deg, name):
    """As-built revolute joint through the pivot point, limited to +/- limit_deg."""
    geometry = adsk.fusion.JointGeometry.createByPoint(pivot_point)
    joint_in = root.asBuiltJoints.createInput(occ_one, occ_two, geometry)
    joint_in.setAsRevoluteJointMotion(axis_direction)
    joint = root.asBuiltJoints.add(joint_in)
    joint.name = name
    limits = joint.jointMotion.rotationLimits
    limits.isMinimumValueEnabled = True
    limits.minimumValue = math.radians(-limit_deg)
    limits.isMaximumValueEnabled = True
    limits.maximumValue = math.radians(limit_deg)
    return joint


def build_assembly(root, components, p):
    """
    Lock the structure together and mount the engine on a 2-axis gimbal:

        Airframe --(hinge about X: yaw)--> GimbalRing --(hinge about Z: pitch)--> Engine

    The 2D simulation uses the pitch hinge (rotation about Z, in the X-Y plane).
    """
    airframe = occurrence_of(root, components["Airframe"])
    airframe.isGrounded = True

    # Everything except the gimbal parts moves as one rigid structure.
    structure = adsk.core.ObjectCollection.create()
    for name in ("Airframe", "NoseCone", "PropellantTank", "Bulkheads", "LandingLegs"):
        structure.add(occurrence_of(root, components[name]))
    group = root.rigidGroups.add(structure, True)
    group.name = "Structure"

    # A sketch point on the rocket axis at the gimbal pivot locates both hinges.
    sketch = root.sketches.add(root.xYConstructionPlane)
    sketch.name = "GimbalPivot"
    pivot = sketch.sketchPoints.add(point(0, p["gimbal_pivot_y"]))

    ring = occurrence_of(root, components["GimbalRing"])
    engine = occurrence_of(root, components["Engine"])
    limit = p["gimbal_max_deg"]
    add_gimbal_hinge(root, ring, airframe, pivot,
                     adsk.fusion.JointDirections.XAxisJointDirection, limit, "GimbalYaw_X")
    add_gimbal_hinge(root, engine, ring, pivot,
                     adsk.fusion.JointDirections.ZAxisJointDirection, limit, "GimbalPitch_Z")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(context):
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        p = PARAMS
        os.makedirs(EXPORT_DIR, exist_ok=True)

        # Fresh parametric design document, displayed in millimetres.
        app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        design = adsk.fusion.Design.cast(app.activeProduct)
        design.designType = adsk.fusion.DesignTypes.ParametricDesignType
        design.fusionUnitsManager.distanceDisplayUnits = adsk.fusion.DistanceUnits.MillimeterDistanceUnits
        # The root component takes the document name (set when you save),
        # so it cannot be renamed from a script.
        root = design.rootComponent

        components = {
            "Airframe": build_airframe(root, p),
            "NoseCone": build_nose(root, p),
            "PropellantTank": build_tank(root, p),
            "Bulkheads": build_bulkheads(root, p),
            "Engine": build_engine(root, p),
            "GimbalRing": build_gimbal_ring(root, p),
        }
        components["LandingLegs"], leg_length_mm = build_legs(root, p)

        # Assign materials (mass properties depend on this).
        warnings = []
        materials_used = {}
        cache = {}
        for name, comp in components.items():
            key = COMPONENT_MATERIAL[name]
            if key not in cache:
                cache[key] = find_material(app, MATERIAL_KEYWORDS[key])
            mat = cache[key]
            if mat is None:
                warnings.append("No '%s' material found for %s; Fusion default used." % (key, name))
                continue
            for i in range(comp.bRepBodies.count):
                comp.bRepBodies.item(i).material = mat
            materials_used[name] = mat.name

        # Gimbal joints. If Fusion rejects them, still export everything else.
        gimbal_ok = True
        try:
            build_assembly(root, components, p)
        except Exception:
            gimbal_ok = False
            warnings.append("Gimbal joints were not created:\n" + traceback.format_exc(limit=2))

        # ---- Mass properties -------------------------------------------------
        accuracy = adsk.fusion.CalculationAccuracy.HighCalculationAccuracy
        props = root.getPhysicalProperties(accuracy)
        mass = props.mass                                   # kg
        com = props.centerOfMass                            # cm
        cx, cy, cz = com.x / 100.0, com.y / 100.0, com.z / 100.0  # -> m
        # Moments about the WORLD origin, in kg*cm^2.
        _, ixx, iyy, izz, ixy, iyz, ixz = props.getXYZMomentsOfInertia()
        # Pitch axis for the 2D sim is Z; the 3D sim also needs X (yaw) and
        # Y (roll, about the rocket's long axis). Shift each to the centre of
        # mass (parallel-axis theorem) and convert kg*cm^2 -> kg*m^2.
        izz_com = izz / 1e4 - mass * (cx ** 2 + cy ** 2)
        ixx_com = ixx / 1e4 - mass * (cy ** 2 + cz ** 2)
        iyy_com = iyy / 1e4 - mass * (cx ** 2 + cz ** 2)

        per_component = {}
        for name, comp in components.items():
            cp = comp.getPhysicalProperties(accuracy)
            per_component[name] = {
                "mass_kg": round(cp.mass, 4),
                "material": materials_used.get(name, "Fusion default"),
            }

        bbox = root.boundingBox
        overall_length_m = (bbox.maxPoint.y - bbox.minPoint.y) / 100.0

        vehicle = {
            "_note": (
                "Generated by cad/fusion/BuildRocket/BuildRocket.py. Do not edit by hand. "
                "Dry structure only: propellant mass is a simulation parameter. "
                "Coordinates: rocket axis +Y, nozzle exit plane at y=0, units SI."
            ),
            "dry_mass_kg": round(mass, 4),
            "center_of_mass_m": [round(cx, 5), round(cy, 5), round(cz, 5)],
            "pitch_inertia_about_com_kgm2": round(izz_com, 6),
            "pitch_inertia_about_com_x_kgm2": round(ixx_com, 6),
            "roll_inertia_about_com_kgm2": round(iyy_com, 6),
            "gimbal_pivot_y_m": p["gimbal_pivot_y"] / 1000.0,
            "pivot_to_com_m": round(cy - p["gimbal_pivot_y"] / 1000.0, 5),
            "gimbal_max_deg": p["gimbal_max_deg"],
            "gimbal_axes": "2-axis: yaw about X (ring), pitch about Z (engine); 2D sim uses pitch, 3D sim uses both",
            "gimbal_joints_created": gimbal_ok,
            "overall_height_incl_legs_m": round(overall_length_m, 4),
            "vehicle_length_m": round((p["tube_bottom_y"] + p["tube_length"] + p["nose_length"]) / 1000.0, 4),
            "body_diameter_m": p["body_outer_dia"] / 1000.0,
            "leg_footprint_radius_m": (p["leg_foot_radius"] + p["leg_section"]) / 1000.0,
            "leg_length_m": round(leg_length_mm / 1000.0, 4),
            "ground_clearance_m": -p["leg_foot_y"] / 1000.0,
            "components": per_component,
            "params_mm": p,
            "warnings": warnings,
        }
        with open(os.path.join(EXPORT_DIR, "vehicle_params.json"), "w") as f:
            json.dump(vehicle, f, indent=2)

        # ---- Exports ---------------------------------------------------------
        exporter = design.exportManager
        exporter.execute(exporter.createSTEPExportOptions(os.path.join(EXPORT_DIR, "rocket.step"), root))
        stl = exporter.createSTLExportOptions(root, os.path.join(EXPORT_DIR, "rocket.stl"))
        stl.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementMedium
        exporter.execute(stl)

        # Hide construction helpers (joint glyphs, pivot sketch) for a clean render.
        root.isJointsFolderLightBulbOn = False
        root.isSketchFolderLightBulbOn = False

        viewport = app.activeViewport
        camera = viewport.camera
        camera.viewOrientation = adsk.core.ViewOrientations.IsoTopRightViewOrientation
        camera.isFitView = True
        viewport.camera = camera
        viewport.refresh()
        viewport.saveAsImageFile(os.path.join(EXPORT_DIR, "rocket_iso.png"), 1600, 1600)

        msg = (
            "Rocket built and exported to:\n%s\n\n"
            "Dry mass: %.3f kg\nCentre of mass height: %.3f m\n"
            "Pitch inertia (about CoM): %.4f kg*m^2\nRoll inertia (about CoM): %.4f kg*m^2\n"
            "Gimbal pivot -> CoM: %.3f m"
            % (EXPORT_DIR, mass, cy, izz_com, iyy_com, vehicle["pivot_to_com_m"])
        )
        if gimbal_ok:
            msg += "\nGimbal: 2-axis, +/-%.0f deg (drag the engine to test it)" % p["gimbal_max_deg"]
        if warnings:
            msg += "\n\nWARNINGS:\n" + "\n".join(warnings)
        ui.messageBox(msg, "BuildRocket")

    except Exception:
        if ui:
            ui.messageBox("BuildRocket failed:\n{}".format(traceback.format_exc()))
