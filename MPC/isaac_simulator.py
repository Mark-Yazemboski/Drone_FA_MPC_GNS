#Isaac Sim (PhysX) version of mujoco_simulator.py: the same calls (reset, step with the inner loop, get_state,
#get_normal_force, get_friction_force, rotor_thrust, mean_rotor_thrust, crash_message), so the MPC loop doesn't change.
#The physics are the Isaac data generator's plant (GNS/isaac_drone_backend.py), so the MPC flies the same simulator its
#model was trained on: PhysX contact, MuJoCo's fluid model and rotor drag applied by hand, AM-Bench's ground and wall
#effects, motor lag. The inner loop runs every 2 ms physics step.
#Isaac Sim has to be started before torch is imported (see the top of MPC_Aerial_Manipulator.py).

import dataclasses
from collections import deque

import mujoco
import numpy as np

from mujoco_simulator import MujocoDroneSim
from utilities import quat_to_rot_matrix_np
from isaac_drone_backend import IsaacDronePlant
from mujoco_drone_backend import Crash, build_xml
from mujoco_drone_generator import GenSettings


class IsaacDroneSim(MujocoDroneSim):
    #Reuses MujocoDroneSim's get_state / get_normal_force / get_friction_force; only the physics differ
    plant_class = IsaacDronePlant           # the physics (isaaclab3_simulator.py swaps in the Isaac Lab 3 plant)

    def __init__(self, drone_cfg, wall_normal_vector, wall_center_point, wind_vector,
                 physics_dt=0.002, motor_tau=0.025, friction=0.4, rotor_drag_coeff=5e-5,
                 ground_effect=True, wall_effect=True, show_viewer=False):
        #drone_cfg: the DroneConfig saved in the trained model's checkpoint (model.cfg)
        #physics_dt 0.002 s is what the Isaac training data was generated with
        if show_viewer:
            print("WARNING: no live viewer for the Isaac simulator (it runs headless)")

        self.cfg = drone_cfg
        self.physics_dt = physics_dt
        self.wall_normal_vector = np.asarray(wall_normal_vector, dtype=float)
        self.wall_center_point = np.asarray(wall_center_point, dtype=float)
        self.wind_vector = np.asarray(wind_vector, dtype=float)
        self.max_thrust = float(drone_cfg.rotor_thrust_max or 100.0)
        self.frame_dt = drone_cfg.dt
        self.substeps_per_frame = round(self.frame_dt / physics_dt)
        self.viewer = None

        #The plant takes the data generator's settings; only the physics ones matter here
        settings = dataclasses.replace(GenSettings(), timestep=physics_dt, motor_tau=motor_tau, mu=friction,
                                       k_rotor=rotor_drag_coeff, ambench_ground_effect=ground_effect,
                                       ambench_wall_effect=wall_effect)
        fluid_model = mujoco.MjModel.from_xml_string(build_xml(drone_cfg, settings))     # only for MuJoCo's fluid force
        self.plant = self.plant_class(fluid_model, drone_cfg, settings)
        self.mass = drone_cfg.mass
        self.com_offset = np.asarray(drone_cfg.com_offset, dtype=float)
        if abs(float(fluid_model.body_mass[fluid_model.body("drone").id]) - drone_cfg.mass) > 1e-6:
            print("WARNING: sim drone mass differs from the model's config, check the drone config")


    def reset(self, initial_state, initial_rotor_speeds):
        #Puts the drone at the initial state (19-vector), at rest, with the motors already spinning at
        #initial_rotor_speeds (usually hover)
        self.plant.set_wall(self.wall_normal_vector, self.wall_center_point)
        R = quat_to_rot_matrix_np(np.asarray(initial_state[6:10], dtype=float))
        initial_thrust = self.cfg.k_f * np.asarray(initial_rotor_speeds, dtype=float) ** 2
        self.plant.reset(np.asarray(initial_state[0:3], dtype=float), R, initial_thrust)

        self.time = 0.0
        self.substep_count = 0
        self.crash_message = ""
        self.contact_force = np.zeros(3)
        self.mean_rotor_thrust = initial_thrust

        com_position, R, _, _ = self.plant.state()
        self.pose_buffer = deque([(com_position.copy(), R.copy())] * 3, maxlen=3)
        return self.get_state()


    def step(self, command, duration, inner_loop=None):
        #Holds the command for `duration` seconds of sim time and returns the new state (see MujocoDroneSim.step).
        #inner_loop=None: command is the rotor speeds (rad/s); otherwise the inner loop's command, turned into rotor
        #thrusts every inner_loop.config.loop_dt from the measured body rates
        if inner_loop is None:
            thrust_command = self.cfg.k_f * np.asarray(command, dtype=float) ** 2
            self.plant.set_command(np.clip(thrust_command, 0.0, self.max_thrust))
        else:
            loop_substeps = max(round(inner_loop.config.loop_dt / self.physics_dt), 1)

        num_substeps = round(duration / self.physics_dt)
        contact_force_sum = np.zeros(3)
        rotor_thrust_sum = np.zeros(len(self.cfg.rotor_pos))
        for substep in range(num_substeps):
            if inner_loop is not None and substep % loop_substeps == 0:
                _, _, body_rates, _ = self.plant.state()                     # the gyro
                self.plant.set_command(np.clip(inner_loop(command, body_rates), 0.0, self.max_thrust))

            try:
                _, _, contact_force, _, _ = self.plant.substep(self.wind_vector, self.time)
                contact_force_sum += contact_force
            except Crash as crash:
                #Another part of the drone touched the wall: the substep still ran, keep going like MuJoCo does
                if not self.crash_message:
                    self.crash_message = f"part of the drone other than the pad hit the wall at t={self.time:.2f}s"
                    print("WARNING:", self.crash_message, f"({crash})")
            rotor_thrust_sum += self.rotor_thrust
            self.time += self.physics_dt
            self.substep_count += 1

            if self.substep_count % self.substeps_per_frame == 0:
                com_position, R, _, _ = self.plant.state()
                self.pose_buffer.append((com_position.copy(), R.copy()))

        #Averages over the step, like the MuJoCo sim: the contact force on the pad, and each rotor's thrust
        self.contact_force = contact_force_sum / max(num_substeps, 1)
        self.mean_rotor_thrust = rotor_thrust_sum / max(num_substeps, 1)
        return self.get_state()


    @property
    def rotor_thrust(self):
        #Each rotor's thrust right now (after the motor lag), N
        return np.maximum(self.plant.act, 0.0)
