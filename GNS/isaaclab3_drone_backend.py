"""Isaac Lab 3 backend for the data generator: Newton physics with the MuJoCo Warp solver, kitless (no Isaac Sim).
The same plant calls as MujocoDronePlant and IsaacDronePlant (reset / set_wall / set_command / command / pose /
state / finite / substep), so the scenarios, controller, logging, and file format are unchanged.

Everything that isn't the physics engine is inherited from IsaacDronePlant (isaac_drone_backend.py): thrust and yaw
reaction per rotor, the motor lag, MuJoCo's ellipsoid fluid model with the wind, rotor drag, AM-Bench's ground and
near-wall rotor effects, and the crash check. All of it is applied as one wrench at the COM every physics substep,
as there. Only the scene, the state readout, the wrench, the step, and the contact readout are here.

DIFFERENCES FROM THE ISAAC LAB 2.3 (PhysX) BACKEND
  physics      Newton with MuJoCo Warp: MuJoCo's soft contact, elliptic friction cone, Euler integrator, and the
               MuJoCo generator's contact stiffness (pad_solref, wall_solref) on the pad spheres and the wall. Newton's
               own defaults (pyramidal cone, solref 0.02) are 5x softer than the MuJoCo datasets.
  contact      Newton's contact sensor, one per pad sphere, against the wall: the normal force and the friction on
               each sphere directly, so there is no friction sign to infer. contact_check() still compares their sum
               with the drone's momentum change.
  aero         MuJoCo Warp can run MuJoCo's ellipsoid fluid model, but Newton doesn't pass the per-geom setting that
               turns it on, so the fluid force is still evaluated on the MuJoCo copy of the drone (same law as every
               other dataset).
  quaternions  Isaac Lab 3's poses are (x, y, z, qx, qy, qz, qw); the plant converts to wxyz as before.

SETUP (versions of the lab's working Isaac Lab 3 install: Isaac Lab 41.1.0, Newton 71eeba16, MuJoCo Warp 3.15)
  AM-Bench's aero code imports fine here: pip install --no-deps -e <AM-Bench>/source/ambench

RUN (from the GNS folder, in the Isaac Lab 3 environment)
  python isaaclab3_drone_backend.py --out data/il3_hexa_test --n 1 --drone fa_hexa --verify
  Same flags as mujoco_drone_generator.py.
"""

import atexit
import contextlib
import os

import numpy as np

from isaac_drone_backend import IsaacDronePlant

#Device for the physics: "cuda:0" (MuJoCo Warp on the GPU), or "cpu" (MuJoCo Warp on the CPU: works, but slow)
DEVICE = "cuda:0"


class IsaacLab3DronePlant(IsaacDronePlant):
    """The drone in Isaac Lab 3 (Newton / MuJoCo Warp) with every force MujocoDronePlant applies."""

    name = "isaaclab3"
    aero_label_source = "MuJoCo ellipsoid fluid + rotor drag + AM-Bench ground/wall effect, in Isaac Lab 3 (Newton)"

    def __init__(self, model, cfg_true, gs, device=None):
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.app import launch_simulation
        from isaaclab.assets import RigidObjectCfg
        from isaaclab.cloner import CloneCfg, clone_plan_from_env_0, replicate
        from isaaclab_newton.assets import RigidObject
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
        from isaaclab_newton.sensors import ContactSensor, ContactSensorCfg

        from isaac_drone_asset import write_drone_usd, write_wall_usd

        self._setup_common(model, cfg_true, gs)
        device = device or DEVICE
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device

        # ---- simulation: one physics step per generator substep ----
        solver = MJWarpSolverCfg(cone="elliptic", integrator="euler", njmax=64, nconmax=16)
        sim_cfg = sim_utils.SimulationCfg(dt=self.h, device=device, gravity=(0.0, 0.0, -cfg_true.gravity),
                                          physics=NewtonCfg(solver_cfg=solver, num_substeps=1,
                                                            use_cuda_graph=device.startswith("cuda")))
        self._runtime = contextlib.ExitStack()                  # Isaac Lab's runtime stays up for the whole run,
        self._runtime.enter_context(launch_simulation(sim_cfg, {"device": device}))
        atexit.register(self._runtime.close)                    # and closes before Python starts shutting down
        self.sim = sim_utils.SimulationContext(sim_cfg)

        # ---- scene: drone + kinematic wall (one file each per process) ----
        drone_usd = write_drone_usd(cfg_true, gs.mu, f"/tmp/il3_drone_{os.getpid()}.usda", solref=gs.pad_solref)
        wall_usd = write_wall_usd(self.WALL_HALF, gs.mu, gs.wall_solref, f"/tmp/il3_wall_{os.getpid()}.usda")
        drone_cfg = RigidObjectCfg(prim_path="/World/Env_[^/]*/Drone", spawn=sim_utils.UsdFileCfg(usd_path=drone_usd),
                                   init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)))
        wall_cfg = RigidObjectCfg(prim_path="/World/Env_[^/]*/Wall", spawn=sim_utils.UsdFileCfg(usd_path=wall_usd),
                                  init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)))
        sim_utils.create_prim("/World/Env_0", "Xform")
        clone_plan_from_env_0(CloneCfg(clone_template="/World/Env_{}"), [drone_cfg, wall_cfg], 1, 4.0,
                              positions=np.zeros((1, 3)))
        self.drone, self.wall = RigidObject(drone_cfg), RigidObject(wall_cfg)
        self.wall_view = self.wall                              # what IsaacDronePlant.set_wall moves
        self.sensor = ContactSensor(ContactSensorCfg(
            prim_path="/World/Env_.*/Drone", sensor_shape_prim_expr=["/World/Env_.*/Drone/pad.*"],
            filter_prim_paths_expr=["/World/Env_.*/Wall"], track_friction_forces=True))
        replicate(sim_utils.SimulationContext.instance().get_clone_plan())
        self.sim.reset()

        #Sensor order -> pad index (the spheres are /Drone/pad0, pad1, ...)
        self._pad_order = np.argsort([int(name.rsplit("pad", 1)[1]) for name in self.sensor.sensor_names])
        self._read_state()

    # ---- Newton state <-> numpy ----
    def _read_state(self):
        data = self.drone.data
        pose = data.root_link_pose_w.torch[0].double().cpu().numpy()        # x y z qx qy qz qw (body origin)
        self.p_o = pose[0:3]
        self.q = np.r_[pose[6], pose[3:6]]                                  # wxyz
        self.R = self._quat2mat(self.q)
        self.v_com = data.root_com_lin_vel_w.torch[0].double().cpu().numpy()
        self.w_w = data.root_com_ang_vel_w.torch[0].double().cpu().numpy()
        self.com = self.p_o + self.R @ self.c_off

    def _write_pose(self, body, pos, quat_wxyz):
        pose = [*pos, *quat_wxyz[1:], quat_wxyz[0]]
        body.write_root_link_pose_to_sim_index(root_pose=self.torch.tensor([pose], dtype=self.torch.float32,
                                                                           device=self.device))

    # ---- the engine calls: one wrench at the COM (world), one physics step ----
    def _apply_wrench(self, F, M):
        torch = self.torch
        self.drone.permanent_wrench_composer.set_forces_and_torques_index(
            forces=torch.tensor(F[None, None], dtype=torch.float32, device=self.device),
            torques=torch.tensor(M[None, None], dtype=torch.float32, device=self.device),
            body_ids=[0], is_global=True)
        self.drone.write_data_to_sim()

    def _step(self):
        self.sim.step(render=False)
        self.drone.update(self.h)
        self.sensor.update(self.h)
        self._read_state()

    # ---- contact readout: per pad sphere, normal force + friction from the wall ----
    def _contact(self, F_resid):
        data = self.sensor.data
        normal = data.normal_force_matrix_w.torch[0, :, 0].double().cpu().numpy()
        friction = data.friction_force_matrix_w.torch[0, :, 0].double().cpu().numpy()
        pad = (normal + friction)[self._pad_order]
        Fc = pad.sum(0)
        centers = self.p_o + self.pad_pts @ self.R.T
        arms = centers - self.pad_r * self.n - self.com
        tc = np.cross(arms, pad).sum(0)

        e = float(np.linalg.norm(F_resid - Fc))
        if np.linalg.norm(F_resid) > 0.05 or np.abs(pad).sum() > 0.0:
            self.check["n"] += 1
            self.check["sum_sq"] += e * e
            self.check["max"] = max(self.check["max"], e)
        return Fc, tc, pad

    # Starts the drone at rest with its COM at com, attitude R, and the motors already producing `thrust` (N per rotor).
    def reset(self, com, R, thrust):
        self._write_pose(self.drone, np.asarray(com) - R @ self.c_off, self._mat2quat(R))
        self.drone.write_root_com_velocity_to_sim_index(
            root_velocity=self.torch.zeros((1, 6), dtype=self.torch.float32, device=self.device))
        self.drone.update(0.0)
        self.act = np.array(thrust, dtype=float)
        self.ctrl = np.array(thrust, dtype=float)
        self.check = dict(n=0, sum_sq=0.0, max=0.0)
        self._read_state()


if __name__ == "__main__":
    import mujoco_drone_generator as G
    G.main(backend="isaaclab3")
