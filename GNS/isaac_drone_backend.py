"""Isaac Sim (PhysX) backend for the data generator: the same plant calls as
MujocoDronePlant (reset / set_wall / set_command / command / pose / state /
finite / substep), so the scenarios, controller, logging, and file format are
unchanged. Bare Isaac Lab: one rigid-body drone, one kinematic wall, no
cameras and no renderer, physics on the CPU.

WHAT ACTS ON THE DRONE (the forces PhysX does not model are added by hand,
every physics substep, as one wrench at the COM)
  thrust + yaw reaction  per rotor, T_i along its tilted axis at its hub, plus
                         -spin_i (k_m/k_f) T_i about that axis
  ground + wall effect   AM-Bench's own models, called from its source
                         (ambench.disturbance.aerodynamic, not modified):
                         ground effect boosts each rotor's thrust when its
                         downwash axis is near a surface; the near-wall effect
                         pulls each rotor toward the nearest wall and scales its
                         vertical thrust, both decaying with clearance / prop
                         radius. AM-Bench finds the distances with PhysX ray
                         casts on its own scene layout; here the same rays (one
                         down each thrust axis; a fan of 10 horizontal rays,
                         +-45 deg around each rotor's radial direction) are
                         intersected analytically with the wall and the floor
                         (z = 0) and passed in. Coefficients: AerodynamicCfg
                         defaults, prop radius from DroneConfig.
  motor lag              first-order, T += h (T_cmd - T) / motor_tau, stepped
                         exactly like MuJoCo's Euler filter actuator
  body aero (the "wind") AM-Bench's own drag is linear in GROUND velocity and
                         its "wind" is a constant force, so wind as an air
                         velocity has no effect there (see AMBENCH_AERO_NOTE.md).
                         Instead, MuJoCo's ellipsoid fluid model on
                         the core box and the rod (air density 1.225 kg/m^3,
                         viscosity 1.8e-5 Pa s, the trajectory's wind vector)
                         is evaluated by MuJoCo itself on a copy of the MuJoCo
                         drone placed at the Isaac drone's pose and velocity,
                         and its force and torque are applied in Isaac. So the
                         aero law is identical to the MuJoCo datasets, not a
                         re-implementation of it.
  rotor drag             k_rotor * m * omega_i * u_perp_i at each hub, u_perp_i
                         = local airspeed at the hub (wind - hub velocity) with
                         the rotor-axis component removed. Same code as MuJoCo.
  gravity                PhysX
  wall contact           PhysX rigid contact between the 9 pad spheres
                         (r = 4 mm) and a kinematic box wall, mu = 0.4 static
                         and dynamic on both, no restitution

WHAT IS LOGGED per substep (same as MujocoDronePlant.substep)
  rotor thrusts, aero force (world: fluid + rotor drag + ground/wall effect),
  contact force on the pad (world), its torque about the COM, and the
  per-pad-sphere contact forces.
  Normal forces come from PhysX's contact report (oriented along the wall
  normal), friction from its friction report. The friction sign is checked
  against the drone's own momentum change (the contact force is exactly what
  is left after thrust, aero, and gravity), and contact_check() reports how
  well the two agree.

CRASHES
  Only the pad spheres collide. Any other part (core, arms, prop disks, rod)
  crossing the wall plane raises Crash, the same rule as MuJoCo's.

RUN (inside the Isaac Lab env: source ~/ws/IsaacLab/env_isaaclab/bin/activate)
  python isaac_drone_backend.py --out data/is_hexa_test --n 1 --drone fa_hexa --verify
  Same flags as mujoco_drone_generator.py. Isaac must start before torch and
  the generator are imported, which is why this file is the entry point.
"""

import math
<<<<<<< HEAD
import os
=======
>>>>>>> 990f14670a201c214a4f866ba5e767acf4b358ac
import sys

import numpy as np

_APP = None


def launch_app(headless=True):
    """Starts Isaac Sim (headless, CPU physics). Call before importing torch."""
    global _APP
    if _APP is None:
        from isaaclab.app import AppLauncher
        _APP = AppLauncher(headless=headless, device="cpu").app
    return _APP


class IsaacDronePlant:
    """The drone in Isaac Sim with every force MujocoDronePlant applies."""

    name = "isaac"
    aero_label_source = "MuJoCo ellipsoid fluid + rotor drag + AM-Bench ground/wall effect, in Isaac"
    WALL_HALF = (0.02, 2.0, 2.0)       # m, same box as the MuJoCo wall
    MAX_CONTACTS = 64
    WALL_RAYS = (10, math.radians(45.0))   # AM-Bench's _NUM_WALL_RAYS, _WALL_RAY_HALF_ANGLE

<<<<<<< HEAD
    def __init__(self, model, cfg_true, gs, asset_path=None):
=======
    def __init__(self, model, cfg_true, gs, asset_path="/tmp/isaac_drone.usda"):
>>>>>>> 990f14670a201c214a4f866ba5e767acf4b358ac
        import carb
        import mujoco
        import torch
        import isaaclab.sim as sim_utils
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Gf, UsdGeom, UsdPhysics

        from drone_config import build_drone_graph
        from isaac_drone_asset import bind_physics_material, physics_material, set_collision_offsets, write_drone_usd
        from mujoco_drone_backend import Crash, _mat2quat, _quat2mat

        self.torch, self.mujoco = torch, mujoco
        self.Crash, self._mat2quat, self._quat2mat = Crash, _mat2quat, _quat2mat
        self.cfg, self.gs = cfg_true, gs
        self.h = gs.timestep

        # ---- geometry, body frame ----
        self.c_off = np.asarray(cfg_true.com_offset, dtype=float)
        self.rotor_r = np.asarray(cfg_true.rotor_pos, dtype=float) - self.c_off
        a = np.asarray(cfg_true.rotor_axis, dtype=float)
        self.rotor_a = a / np.linalg.norm(a, axis=1, keepdims=True)
        g = build_drone_graph(cfg_true, com_relative=False)
        self.pad_pts = g["rest_nodes"].numpy()[g["pad_indices"]].astype(float)
        self.n_pad = len(self.pad_pts)
        self.pad_r = cfg_true.pad_contact_radius
        self._crash_points(cfg_true)

        # ---- MuJoCo copy of the drone, used only to evaluate its fluid model ----
        from ambench.disturbance.aerodynamic import apply_ground_effect, apply_near_wall_effect
        from ambench.robots.robot_cfg import AerodynamicCfg
        self._amb_ground, self._amb_wall = apply_ground_effect, apply_near_wall_effect
        self.amb_coeffs = AerodynamicCfg().as_dict(propeller_radius=cfg_true.prop_radius)
        self.spin_k = np.asarray(cfg_true.spin_dir, dtype=float) * cfg_true.k_m / cfg_true.k_f
        self.rotor_pos_b = np.asarray(cfg_true.rotor_pos, dtype=float)       # hubs, body origin

        self.mj_model = model
        self.mj_data = mujoco.MjData(model)
        self.qfrc_fluid = "qfrc_fluid" if hasattr(self.mj_data, "qfrc_fluid") else "qfrc_passive"

        # ---- Isaac scene: drone + kinematic wall ----
        sim_cfg = sim_utils.SimulationCfg(dt=self.h, device="cpu", gravity=(0.0, 0.0, -cfg_true.gravity),
                                          physx=sim_utils.PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2))
        self.sim = sim_utils.SimulationContext(sim_cfg)
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        stage = sim_utils.get_current_stage()

<<<<<<< HEAD
        asset_path = asset_path or f"/tmp/isaac_drone_{os.getpid()}.usda"     # one file per process
=======
>>>>>>> 990f14670a201c214a4f866ba5e767acf4b358ac
        write_drone_usd(cfg_true, gs.mu, asset_path)
        UsdGeom.Xform.Define(stage, "/World")
        drone = stage.DefinePrim("/World/Drone", "Xform")
        drone.GetReferences().AddReference(asset_path)
        UsdGeom.Xformable(drone).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))

        wall = UsdGeom.Cube.Define(stage, "/World/Wall")
        wall.CreateSizeAttr(2.0)
        wall_xf = UsdGeom.Xformable(wall.GetPrim())
        wall_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -10.0))
        wall_xf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        wall_xf.AddScaleOp().Set(Gf.Vec3f(*self.WALL_HALF))
        wall.CreateDisplayColorAttr([Gf.Vec3f(0.7, 0.6, 0.5)])
        UsdPhysics.RigidBodyAPI.Apply(wall.GetPrim()).CreateKinematicEnabledAttr(True)
        UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
        set_collision_offsets(wall.GetPrim(), 0.002, 0.0)
        bind_physics_material(wall.GetPrim(), physics_material(stage, "/World/Materials/wall", gs.mu))

        self.sim.reset()
        psv = SimulationManager.get_physics_sim_view()
        self.view = psv.create_rigid_body_view("/World/Drone")
        self.wall_view = psv.create_rigid_body_view("/World/Wall")
        self.contact_view = psv.create_rigid_contact_view(
            "/World/Drone", filter_patterns=["/World/Wall"], max_contact_data_count=self.MAX_CONTACTS)
        self._idx = torch.arange(1)

        self.act = np.zeros(len(self.rotor_r))
        self.ctrl = np.zeros(len(self.rotor_r))
        self.n, self.t1, self.t2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])
        self.wall_point = np.array([0.0, 0.0, -10.0])
        self.fric_sign, self._fric_votes, self._last_vote = None, 0, None
        self.check = dict(n=0, sum_sq=0.0, max=0.0)
        self._read_state()

    # Points (body frame) and radii of every non-pad part, for the crash check.
    def _crash_points(self, cfg):
        pts, rad = [], []
        hx, hy, hz = cfg.core_half_size
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(np.asarray(cfg.core_pos) + [sx * hx, sy * hy, sz * hz])
                    rad.append(0.0)
        for p, a in zip(np.asarray(cfg.rotor_pos, float), self.rotor_a):
            pts.append(p)
            rad.append(0.008)                                               # arm capsule end
            u = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
            u /= np.linalg.norm(u)
            v = np.cross(a, u)
            for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):    # prop disk rim
                pts.append(p + cfg.prop_radius * (np.cos(ang) * u + np.sin(ang) * v))
                rad.append(0.005)
        base, tip = np.asarray(cfg.rod_base, float), np.asarray(cfg.rod_tip, float)
        axis = (tip - base) / np.linalg.norm(tip - base)
        for s in np.linspace(0.0, 1.0, 12):                                # rod capsule
            pts.append(base + s * (tip - 0.012 * axis - base))
            rad.append(0.006)
        self.crash_pts, self.crash_rad = np.asarray(pts), np.asarray(rad)

    # ---- PhysX state <-> numpy ----
    def _read_state(self):
        tf = self.view.get_transforms()[0].numpy().astype(float)            # x y z qx qy qz qw
        vel = self.view.get_velocities()[0].numpy().astype(float)           # COM lin vel, ang vel (world)
        self.p_o = tf[0:3]
        self.q = np.r_[tf[6], tf[3:6]]                                      # wxyz
        self.R = self._quat2mat(self.q)
        self.v_com = vel[0:3]
        self.w_w = vel[3:6]
        self.com = self.p_o + self.R @ self.c_off

    def _write_pose(self, view, pos, quat_wxyz):
        t = self.torch.tensor([[*pos, *quat_wxyz[1:], quat_wxyz[0]]], dtype=self.torch.float32)
        view.set_transforms(t, indices=self._idx)

    # COM position, attitude, body angular velocity, COM velocity (world).
    def state(self):
        return self.com.copy(), self.R.copy(), self.R.T @ self.w_w, self.v_com.copy()

    # ---- forces PhysX does not model ----
    def _fluid(self, wind):
        """MuJoCo's fluid force on the drone at the current Isaac state: world
        force and world torque about the COM."""
        m, d = self.mj_model, self.mj_data
        d.qpos[0:3] = self.p_o
        d.qpos[3:7] = self.q
        d.qvel[0:3] = self.v_com + np.cross(self.w_w, self.p_o - self.com)  # velocity of the body origin
        d.qvel[3:6] = self.R.T @ self.w_w
        m.opt.wind[:] = wind
        self.mujoco.mj_fwdPosition(m, d)
        self.mujoco.mj_fwdVelocity(m, d)
        qf = getattr(d, self.qfrc_fluid)
        F = qf[0:3].copy()                                                  # free joint: world force,
        M_o = self.R @ qf[3:6]                                              # body-frame torque about the origin
        return F, M_o + np.cross(self.p_o - self.com, F)

    def _rotor_drag(self, wind):
        cfg, R = self.cfg, self.R
        omega = np.sqrt(np.maximum(self.act, 0.0) / cfg.k_f)
        r_hub = self.rotor_r @ R.T
        a_hub = self.rotor_a @ R.T
        u_hub = wind - (self.v_com + np.cross(self.w_w, r_hub))
        u_perp = u_hub - np.sum(u_hub * a_hub, axis=1, keepdims=True) * a_hub
        F_hub = cfg.mass * self.gs.k_rotor * omega[:, None] * u_perp
        return F_hub.sum(0), np.cross(r_hub, F_hub).sum(0)

    def _rotor_wrench(self, F_rotors_b):
        """Body force and moment about the COM of per-rotor force vectors at the
        hubs, with the yaw reaction along each vector (AM-Bench's inv_ctrl_alloc)."""
        M = np.cross(self.rotor_r, F_rotors_b) - self.spin_k[:, None] * F_rotors_b
        return F_rotors_b.sum(0), M.sum(0)

    def _ray_hit(self, origins, dirs):
        """Distance along each ray to the wall's front face or the floor (z = 0),
        capped at AM-Bench's max ray-cast distance."""
        d_max = self.amb_coeffs["max_raycast_distance"]
        dist = np.full(len(origins), d_max)
        n, t1, t2 = self.n, self.t1, self.t2
        rel = origins - self.wall_point
        dn = dirs @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -(rel @ n) / dn
            hit = rel + s[:, None] * dirs
            ok = (dn < -1e-9) & (s > 0) & (np.abs(hit @ t1) < self.WALL_HALF[1]) & (np.abs(hit @ t2) < self.WALL_HALF[2])
            dist = np.where(ok, np.minimum(dist, s), dist)
            s_floor = -origins[:, 2] / dirs[:, 2]
            ok = (dirs[:, 2] < -1e-9) & (s_floor > 0)
            dist = np.where(ok, np.minimum(dist, s_floor), dist)
        return dist

    def _ambench_rotor_effects(self, T_vec):
        """AM-Bench's ground effect, then its near-wall effect, on the rotor thrust
        vectors (body). Distances from the same rays AM-Bench casts."""
        if not (self.gs.ambench_ground_effect or self.gs.ambench_wall_effect):
            return T_vec
        torch, R, coeffs = self.torch, self.R, self.amb_coeffs
        f64 = lambda x: torch.tensor(np.asarray(x)[None], dtype=torch.float64)
        motors_w = self.p_o + self.rotor_pos_b @ R.T
        axes_w = self.rotor_a @ R.T
        T = f64(T_vec)
        if self.gs.ambench_ground_effect:
            d_ground = self._ray_hit(motors_w, -axes_w)
            T, _, _ = self._amb_ground(T, f64(motors_w), f64(axes_w), coeffs, d_ground=f64(d_ground))
        if self.gs.ambench_wall_effect:
            n_rays, half = self.WALL_RAYS
            R_prop, d_max = coeffs["propeller_radius"], coeffs["max_raycast_distance"]
            radial = motors_w[:, :2] - self.p_o[:2]
            base = np.arctan2(radial[:, 1], radial[:, 0])
            ang = base[:, None] - half + np.arange(n_rays)[None] * (2 * half / (n_rays - 1))   # (M, rays)
            dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], -1)
            dist = self._ray_hit(np.repeat(motors_w, n_rays, 0), dirs.reshape(-1, 3)).reshape(ang.shape)
            k = np.argmin(dist, axis=1)
            nearest = dist[np.arange(len(k)), k]
            direction = np.where((nearest < d_max)[:, None], dirs[np.arange(len(k)), k], 0.0)
            d_norm = np.maximum(nearest - R_prop, 0.0) / R_prop
            T, _, _ = self._amb_wall(T, f64(motors_w), f64(self.p_o), f64(R), coeffs,
                                     d_wall_norm=f64(d_norm), wall_direction=f64(direction))
        return T[0].numpy()

    # ---- contact readout ----
    def _contact(self, F_resid):
        n = self.n
        forces, points, normals, _, counts, starts = self.contact_view.get_contact_data(dt=self.h)
        c, s = int(counts.view(-1)[0]), int(starts.view(-1)[0])
        pad = np.zeros((self.n_pad, 3))
        centers = self.p_o + self.pad_pts @ self.R.T
        if c > 0:
            f = forces[s:s + c].view(-1).numpy().astype(float)
            nrm = normals[s:s + c].numpy().astype(float)
            pts = points[s:s + c].numpy().astype(float)
            F_n = f[:, None] * nrm
            F_n *= np.where(F_n @ n < 0.0, -1.0, 1.0)[:, None]               # normal force pushes the pad off the wall
            k = np.argmin(np.linalg.norm(pts[:, None] - centers[None], axis=-1), axis=1)
            np.add.at(pad, k, F_n)

        fr, _, fcounts, fstarts = self.contact_view.get_friction_data(dt=self.h)
        fc, fs = int(fcounts.view(-1)[0]), int(fstarts.view(-1)[0])
        F_f = fr[fs:fs + fc].numpy().astype(float).sum(0) if fc > 0 else np.zeros(3)
        F_f -= (F_f @ n) * n
        F_N = pad.sum(0)

        # Friction sign: whichever matches the momentum residual, locked once clear.
        if self.fric_sign is None and np.linalg.norm(F_f) > 0.05:
            err = [np.linalg.norm(F_resid - (F_N + s_ * F_f)) for s_ in (1.0, -1.0)]
            s_now = 1.0 if err[0] < err[1] else -1.0
            self._fric_votes = self._fric_votes + 1 if self._last_vote == s_now else 1
            self._last_vote = s_now
            if self._fric_votes >= 20:
                self.fric_sign = s_now
        sign = self.fric_sign or self._last_vote or 1.0
        F_f = sign * F_f

        # Friction shared by the pad spheres in proportion to their normal force.
        fn = pad @ n
        if fn.sum() > 1e-9:
            pad += np.outer(fn / fn.sum(), F_f)
        Fc = pad.sum(0)
        arms = centers - self.pad_r * n - self.com
        tc = np.cross(arms, pad).sum(0)

        e = float(np.linalg.norm(F_resid - Fc))
        if np.linalg.norm(F_resid) > 0.05 or c > 0:
            self.check["n"] += 1
            self.check["sum_sq"] += e * e
            self.check["max"] = max(self.check["max"], e)
        return Fc, tc, pad

    def contact_check(self):
        """RMS and max difference (N) between the reported contact force and the
        momentum residual, over substeps with contact; plus the friction sign."""
        k = max(self.check["n"], 1)
        return dict(contact_rms_N=math.sqrt(self.check["sum_sq"] / k), contact_max_N=self.check["max"],
                    contact_substeps=self.check["n"], friction_sign=self.fric_sign)

    def _check_crash(self, t):
        pts = self.p_o + self.crash_pts @ self.R.T
        rel = pts - self.wall_point
        d = rel @ self.n
        inside = (np.abs(rel @ self.t1) < self.WALL_HALF[1]) & (np.abs(rel @ self.t2) < self.WALL_HALF[2])
        hit = (d < self.crash_rad) & (d > -2 * self.WALL_HALF[0] - self.crash_rad) & inside
        if hit.any():
            raise self.Crash(f"a non-pad part hit the wall at t={t:.2f}s")

    # ---- one physics substep ----
    def substep(self, wind, t):
        torch, cfg, R = self.torch, self.cfg, self.R
        wind = np.asarray(wind, dtype=float)
        thrust = self.act.copy()

        F_fl, M_fl = self._fluid(wind)
        F_rd, M_rd = self._rotor_drag(wind)
        T_vec = thrust[:, None] * self.rotor_a                             # (M,3) body, nominal k_f w^2
        dT = self._ambench_rotor_effects(T_vec) - T_vec                    # ground + wall effect change
        F_rot_b, M_rot_b = self._rotor_wrench(T_vec)
        F_eff_b, M_eff_b = self._rotor_wrench(dT)
        F_aero = F_fl + F_rd + R @ F_eff_b
        F = R @ F_rot_b + F_aero                                           # world, at the COM
        M = R @ (M_rot_b + M_eff_b) + M_fl + M_rd                          # world, about the COM
        self.view.apply_forces_and_torques_at_position(
            force_data=torch.tensor(F[None], dtype=torch.float32),
            torque_data=torch.tensor(M[None], dtype=torch.float32),
            position_data=None, indices=self._idx, is_global=True)

        v_before = self.v_com.copy()
        self.sim.step(render=False)
        self._read_state()

        # Contact force = what is left of the COM momentum change.
        F_resid = cfg.mass * (self.v_com - v_before) / self.h - F - cfg.mass * np.array([0, 0, -cfg.gravity])
        Fc, tc, pad = self._contact(F_resid)
<<<<<<< HEAD

        self.act += self.h * (self.ctrl - self.act) / self.gs.motor_tau     # motor lag (MuJoCo's Euler filter)
        self._check_crash(t)                                                # after the step is complete
=======
        self._check_crash(t)

        self.act += self.h * (self.ctrl - self.act) / self.gs.motor_tau     # motor lag (MuJoCo's Euler filter)
>>>>>>> 990f14670a201c214a4f866ba5e767acf4b358ac
        return thrust, F_aero, Fc, tc, pad

    # ---- the calls the generator makes ----
    def set_wall(self, n, wall_point):
        self.n = np.asarray(n, dtype=float)
        self.wall_point = np.asarray(wall_point, dtype=float)
        self.t1 = np.cross(self.n, [0.0, 0.0, 1.0])
        self.t1 /= np.linalg.norm(self.t1)
        self.t2 = np.cross(self.n, self.t1)
        q = self._mat2quat(np.column_stack([self.n, self.t1, self.t2]))     # box local x = n
        self._write_pose(self.wall_view, self.wall_point - self.WALL_HALF[0] * self.n, q)

    # Starts the drone at rest with its COM at com, attitude R, and the motors
    # already producing `thrust` (N per rotor).
    def reset(self, com, R, thrust):
        self._write_pose(self.view, np.asarray(com) - R @ self.c_off, self._mat2quat(R))
        self.view.set_velocities(self.torch.zeros((1, 6)), indices=self._idx)
        self.act = np.array(thrust, dtype=float)
        self.ctrl = np.array(thrust, dtype=float)
        self.check = dict(n=0, sum_sq=0.0, max=0.0)
        self._read_state()

    def set_command(self, thrust):
        self.ctrl = np.clip(np.asarray(thrust, dtype=float), 0.0, 100.0)

    def command(self):
        return self.ctrl.copy()

    # Body-origin position and wxyz quaternion: what gets recorded.
    def pose(self):
        return self.p_o.copy(), self.q.copy()

    def finite(self):
        return bool(np.all(np.isfinite(self.p_o)) and np.all(np.isfinite(self.q)))


if __name__ == "__main__":
<<<<<<< HEAD
=======
    import os
>>>>>>> 990f14670a201c214a4f866ba5e767acf4b358ac
    import traceback
    app = launch_app()
    code = 0
    try:
        import mujoco_drone_generator as G
        G.main(backend="isaac")
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)           # Isaac Sim can hang on shutdown; the data is already saved
