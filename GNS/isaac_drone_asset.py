"""Isaac Sim (USD) asset of our drone, built from the same DroneConfig as the
MuJoCo model: one rigid body with the visual parts (core box, arms, tilted prop
disks, rod, sensor, pad disk) and one small collision sphere per pad node.
Only the pad spheres collide, as in MuJoCo, where every other part touching
the wall ends the trajectory (the backend checks that geometrically).

Mass properties are NOT AM-Bench's. Its FAHexa base inertia (0.198, 0.198,
0.460) breaks the triangle inequality (Izz > Ixx + Iyy), which no real body
can have. The asset takes the mass, COM, and full inertia that MuJoCo computes
from the same parts (cfg_true from true_config_from_model), so both simulators
fly exactly the same rigid body. For the hexa + rod that is 5.884 kg, COM
2.7 cm ahead of the body origin, principal inertia (0.172, 0.318, 0.457) kg m^2.

The PhysX settings make it behave like the MuJoCo body: no damping, no
sleeping, gyroscopic forces on, contacts reported to the backend.

Run inside Isaac Sim's Python (pxr), or with `pip install usd-core` for a
quick look without the PhysX schemas:
    python isaac_drone_asset.py --drone fa_hexa --out hexa_rod.usda
"""

import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from drone_config import build_drone_graph

try:
    from pxr import PhysxSchema           # only inside Isaac Sim
except ImportError:
    PhysxSchema = None


def _quat_z_to(a):
    """Quaternion that turns +z onto the unit vector a."""
    a = np.asarray(a, dtype=float) / np.linalg.norm(a)
    c = a[2]
    if c > 1 - 1e-9:
        return Gf.Quatf(1.0, 0.0, 0.0, 0.0)
    if c < -1 + 1e-9:
        return Gf.Quatf(0.0, 1.0, 0.0, 0.0)
    axis = np.cross([0.0, 0.0, 1.0], a)
    axis /= np.linalg.norm(axis)
    h = 0.5 * np.arccos(c)
    return Gf.Quatf(float(np.cos(h)), *(float(x) for x in np.sin(h) * axis))


def _quat_from_matrix(Q):
    """Unit quaternion (Gf.Quatf) of a proper rotation matrix."""
    q = Gf.Matrix3d(*Q.T.flatten().tolist()).ExtractRotation().GetQuat()    # Gf is row-vector convention
    return Gf.Quatf(float(q.GetReal()), *(float(x) for x in q.GetImaginary()))


def _place(prim, pos, quat=None, scale=None):
    xf = UsdGeom.Xformable(prim)
    xf.AddTranslateOp().Set(Gf.Vec3d(*(float(x) for x in pos)))
    if quat is not None:
        xf.AddOrientOp().Set(quat)
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*(float(x) for x in scale)))


def _color(geom, rgb):
    geom.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])


def _segment(stage, path, kind, p0, p1, radius, rgb):
    """Capsule or cylinder (visual only) from p0 to p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    g = (UsdGeom.Capsule if kind == "capsule" else UsdGeom.Cylinder).Define(stage, path)
    g.CreateAxisAttr("Z")
    g.CreateRadiusAttr(float(radius))
    g.CreateHeightAttr(float(np.linalg.norm(p1 - p0)))
    _place(g.GetPrim(), 0.5 * (p0 + p1), _quat_z_to(p1 - p0))
    _color(g, rgb)


def _disk(stage, path, center, axis, radius, thickness, rgb):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    _segment(stage, path, "cylinder", center - 0.5 * thickness * a, center + 0.5 * thickness * a, radius, rgb)


def physics_material(stage, path, mu):
    """Rigid-body material: static = dynamic friction = mu, no bounce."""
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(mu))
    api.CreateDynamicFrictionAttr(float(mu))
    api.CreateRestitutionAttr(0.0)
    return mat


def bind_physics_material(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def set_mujoco_contact(prim, solref):
    """MuJoCo's contact stiffness (time constant, damping ratio) on a collider. Newton's MuJoCo Warp solver reads it;
    PhysX ignores it."""
    prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*(float(x) for x in solref)))


def set_collision_offsets(prim, contact_offset, rest_offset):
    if PhysxSchema is not None:
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateContactOffsetAttr(float(contact_offset))
        api.CreateRestOffsetAttr(float(rest_offset))


def define_drone(stage, path, cfg, mu, solref=None):
    """Writes the drone under `path` (body frame = the MuJoCo/mocap body frame). solref: the pad spheres' MuJoCo
    contact stiffness (Newton backend)."""
    root = UsdGeom.Xform.Define(stage, path).GetPrim()

    # ---- rigid body + the MuJoCo-computed mass properties ----
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    I = np.asarray(cfg.inertia, dtype=float)
    d, Q = np.linalg.eigh(0.5 * (I + I.T))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    mass.CreateMassAttr(float(cfg.mass))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*(float(x) for x in cfg.com_offset)))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(x) for x in d)))
    mass.CreatePrincipalAxesAttr(_quat_from_matrix(Q))
    if PhysxSchema is not None:
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
        rb.CreateLinearDampingAttr(0.0)
        rb.CreateAngularDampingAttr(0.0)
        rb.CreateMaxLinearVelocityAttr(1000.0)
        rb.CreateMaxAngularVelocityAttr(1.0e5)        # deg/s
        rb.CreateSleepThresholdAttr(0.0)
        rb.CreateStabilizationThresholdAttr(0.0)
        rb.CreateEnableGyroscopicForcesAttr(True)
        rb.CreateSolverPositionIterationCountAttr(8)
        rb.CreateSolverVelocityIterationCountAttr(1)
        cr = PhysxSchema.PhysxContactReportAPI.Apply(root)
        cr.CreateThresholdAttr(0.0)

    # ---- visual parts (no collision) ----
    vis = path + "/visuals"
    UsdGeom.Scope.Define(stage, vis)
    core = UsdGeom.Cube.Define(stage, vis + "/core")
    core.CreateSizeAttr(2.0)
    _place(core.GetPrim(), cfg.core_pos, scale=cfg.core_half_size)
    _color(core, (0.1, 0.1, 0.1))
    for i, (p, a) in enumerate(zip(cfg.rotor_pos, cfg.rotor_axis)):
        p = np.asarray(p, float)
        _segment(stage, f"{vis}/arm{i}", "capsule", np.zeros(3), p, 0.008, (0.3, 0.3, 0.3))
        _disk(stage, f"{vis}/prop{i}", p, a, cfg.prop_radius, 0.01, (0.2, 0.5, 0.9))
    base, tip = np.asarray(cfg.rod_base, float), np.asarray(cfg.rod_tip, float)
    axis = (tip - base) / np.linalg.norm(tip - base)
    _segment(stage, vis + "/rod", "capsule", base, tip - 0.012 * axis, 0.006, (0.6, 0.6, 0.6))
    _disk(stage, vis + "/sensor", base + 0.02 * axis, axis, 0.015, 0.024, (0.9, 0.7, 0.1))
    pad_r = max([r for r, _ in cfg.pad_rings], default=0.0) + cfg.pad_contact_radius
    _disk(stage, vis + "/pad_disk", tip - 0.002 * axis, axis, pad_r, 0.004, (0.9, 0.4, 0.4))

    # ---- pad spheres: the only colliders ----
    mat = physics_material(stage, path + "/materials/pad", mu)
    g = build_drone_graph(cfg, com_relative=False)
    pts = g["rest_nodes"].numpy()
    for k, j in enumerate(g["pad_indices"]):
        s = UsdGeom.Sphere.Define(stage, f"{path}/pad{k}")
        s.CreateRadiusAttr(float(cfg.pad_contact_radius))
        _place(s.GetPrim(), pts[j])
        _color(s, (0.9, 0.2, 0.2))
        UsdPhysics.CollisionAPI.Apply(s.GetPrim())
        set_collision_offsets(s.GetPrim(), 0.002, 0.0)
        bind_physics_material(s.GetPrim(), mat)
        if solref is not None:
            set_mujoco_contact(s.GetPrim(), solref)
    return root


def _new_stage(out_path):
    if os.path.exists(out_path):
        os.remove(out_path)
    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    return stage


def write_wall_usd(half_size, mu, solref, out_path):
    """Standalone .usda with a kinematic box wall (/Wall), half sizes half_size, its local x the wall normal."""
    stage = _new_stage(out_path)
    root = UsdGeom.Xform.Define(stage, "/Wall").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(True)
    box = UsdGeom.Cube.Define(stage, "/Wall/box")
    box.CreateSizeAttr(2.0)
    _place(box.GetPrim(), (0.0, 0.0, 0.0), scale=half_size)
    _color(box, (0.7, 0.6, 0.5))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    bind_physics_material(box.GetPrim(), physics_material(stage, "/Wall/materials/wall", mu))
    set_mujoco_contact(box.GetPrim(), solref)
    stage.SetDefaultPrim(root)
    stage.GetRootLayer().Save()
    return out_path


def write_drone_usd(cfg, mu, out_path, solref=None):
    """Standalone .usda with the drone as its default prim (/Drone)."""
    stage = _new_stage(out_path)
    root = define_drone(stage, "/Drone", cfg, mu, solref)
    stage.SetDefaultPrim(root)
    stage.GetRootLayer().Save()
    return out_path


if __name__ == "__main__":
    import argparse
    import dataclasses
    import mujoco
    from drone_config import PRESETS
    from mujoco_drone_backend import build_xml, true_config_from_model
    from mujoco_drone_generator import GenSettings, PRESET_GEN_SETTINGS

    ap = argparse.ArgumentParser()
    ap.add_argument("--drone", default="fa_hexa", choices=sorted(PRESETS))
    ap.add_argument("--out", default="hexa_rod.usda")
    a = ap.parse_args()
    gs = dataclasses.replace(GenSettings(), **PRESET_GEN_SETTINGS[a.drone])
    cfg = PRESETS[a.drone]()
    cfg_true = true_config_from_model(mujoco.MjModel.from_xml_string(build_xml(cfg, gs)), cfg, gs)
    print(f"mass {cfg_true.mass:.3f} kg, COM {np.round(cfg_true.com_offset, 4)}, "
          f"principal inertia {np.round(np.linalg.eigvalsh(np.asarray(cfg_true.inertia)), 4)}")
    print("wrote", write_drone_usd(cfg_true, gs.mu, a.out))
