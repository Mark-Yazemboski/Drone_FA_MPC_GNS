"""
Flies the aerial manipulator with the GNN-based MPC in MuJoCo or Isaac Sim, on one reference trajectory against a wall.

The MPC commands collective thrust + body rates (quad) or a body force vector + body rates (FA hexa); a PX4-style inner
loop (inner_loop.py) turns them into rotor thrusts at 500 Hz in the sim, and the MPC predicts through the same loop. The
drone comes from the model's checkpoint: MPC_controller.use_drone sizes the QP and applies its DRONE_SETTINGS. Its tuning lives in MPC_controller.py, inner_loop.py,
friction_estimator.py and yaw_force_limit.py; this file only holds the experiment.

Results go to MPC_runs/<RUN_NAME>: <RUN_NAME>.npz, settings.json, <RUN_NAME>_events.csv, the tracking plots, and a flight GIF.

Run (from the MPC folder; HPIPM's and BLASFEO's lib folders on LD_LIBRARY_PATH):
    python MPC_Aerial_Manipulator.py
With SIMULATOR = "isaac", run it inside the Isaac Lab env; with "isaaclab3", inside the Isaac Lab 3 env (with HPIPM
installed there).
"""

#Simulator the MPC flies: "mujoco"; "isaac" (Isaac Sim / PhysX, the same physics as the Isaac training data; run inside
#the Isaac Lab env); or "isaaclab3" (Isaac Lab 3: Newton / MuJoCo Warp, the physics of the Isaac Lab 3 training data;
#run inside the Isaac Lab 3 env, and fly it with the Isaac Lab 3 model in MODEL_PATH). Isaac Sim has to start before
#torch is imported, hence this block first; Isaac Lab 3 runs kitless, with nothing to start.
SIMULATOR = "mujoco"
if SIMULATOR == "isaac":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "GNS"))
    from isaac_drone_backend import launch_app
    launch_app()

import gc
import json
import os
import shutil
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import MPC_controller
from MPC_controller import mpc_control_batched, open_event_log, set_log_step, log_event, motor_lag_factors, STATE_SIZE
from model import Drone_Dynamics
from inner_loop import InnerLoop, InnerLoopConfig
from friction_estimator import FrictionScaleEstimator
from yaw_force_limit import YawForceLimit
from mujoco_simulator import MujocoDroneSim
from scenario_generator import Trajectory_Generator
from utilities import to_np, timer, quat_to_rot_matrix_np
from visualize import animate_flight, plot_tracking

warnings.filterwarnings("ignore", message=".*np.chararray.*")


#==================================== SETTINGS ====================================

RUN_NAME = "Baseline"

#None = a random seed (printed and saved, so the run can be repeated)
SEED = 1234

#Reference trajectory: "push", "line_horizontal", "line_vertical", "circle", or "drawn" (the path in DRAWN_PATH)
SCENARIO = "line_vertical"

#For "drawn": the .json saved by draw_trajectory.html (relative to this folder, or a full path)
DRAWN_PATH = "drawn_path.json"

#N, reference normal force while in contact (the FA hexa runs used 3.0)
PUSH_FORCE = 3.0

#Environment (drawn from these ranges with the seed)
WIND_RANGE = (0.0, 0.0)             #m/s, constant horizontal wind in a random direction (the model was trained on 0-5)
WALL_YAW_RANGE = (-np.pi / 6, np.pi / 6)    #rad, the wall's rotation about the vertical
#MuJoCo's friction coefficient (pad and wall). The model was trained at 0.4; change it only to test the controller on a
#wall the model doesn't know (e.g. 0.25 / 0.6)
WALL_FRICTION = 0.4
PHYSICS_DT = None               # s, the simulator's physics step; None = its default (MuJoCo / Isaac Lab 3 0.0005, Isaac 0.002)

#MPC horizon (steps of the model's 20 ms)
HORIZON_LENGTH = 20

#Trained GNN (contact + aero). The drone (quad or FA hexa) comes from its checkpoint.
MODEL_PATH = Path(__file__).resolve().parent / "MPC_Model" / "hexa_20ms_final.pt"

#Friction: the MPC plans with the model's friction (contact forces along the wall) times a scale.
#   ESTIMATE_FRICTION: True = the scale is estimated online while the pad slides (friction_estimator.py), starting from
#                      FRICTION_SCALE; False = FRICTION_SCALE, fixed
#Horizontal seeds 7 / 42 / 1234, pad RMS: on the trained wall (0.4) fixed 1.0 2-4 mm, estimated 2-6 mm (settles at
#0.96-1.04); on a 0.25 wall fixed 1.0 19-21 mm, estimated 6-8 mm.
ESTIMATE_FRICTION = True
FRICTION_SCALE = 1.0

#Yaw-limited normal force (yaw_force_limit.py): the reference F_n is lowered while the pad slides sideways, so the
#friction's yaw torque takes at most this share of the most yaw the rotors can make (None = off). Without it a 1 N
#sideways slide needs ~94% of it, and 3 of 6 horizontal / circle runs lost yaw control. 0.7 leaves room for the actual
#normal force running 30-40% above the reference step to step: at 0.8 those spikes ran yaw out on wind circle 42, at
#0.7 it was clean (yaw use 95th percentile 0.86).
YAW_FORCE_LIMIT = 0.7

#An MPC update slower than this (s) is thrown away, as on hardware its command would arrive too late: the drone flies
#the previous plan's next command instead, and it's logged as a late_update event. None = always use the new plan.
UPDATE_DEADLINE = 0.020

#Push swing row's tolerance (N at the pad; 0 = off). FA hexa: the rod's angular acceleration about the swing axis,
#as the moment it takes over the pad lever; quad: the moment about the pad. None = the controller's setting for this
#drone (FA hexa off, quad 0.1 N).
SWING_TOLERANCE = None

#Controller terms below: None = the controller's setting for this drone (MPC_controller.DRONE_SETTINGS; the FA hexa's
#defaults are FA_tight's), a value overrides it, 0 turns a cost off.

#Into-wall force command change cost (N/s): damps the step-to-step alternation of the into-wall force command that grew
#into bouncing at high slide speed (MPC_controller.FORCE_INTO_WALL_CHANGE_TOLERANCE; FA hexa 50, quad off)
FORCE_INTO_WALL_CHANGE_TOLERANCE = None

#Re-touch: after the pad has touched in a contact phase, if it gets more than RETOUCH_GAP off the wall while the
#reference still wants contact (a bounce), the force reference restarts from 0 and ramps back up over RETOUCH_RAMP_TIME
#(min-jerk, like the first touch's push ramp), and the approach speed limit holds wherever the plan has the pad off the
#wall by more than RETOUCH_GAP. The first touch is left alone (applied there, it delayed contact 0.20 -> 0.37 s)
RETOUCH = False
RETOUCH_GAP = 0.0002            # m
RETOUCH_RAMP_TIME = 0.3         # s

#Friction estimator: how long the pad must be in contact before its sliding counts (s). The first touch's bounce and
#skid read as low friction: with 0.06 s the scale fell ~1.0 -> 0.8 in the first 0.2 s of every run (sweeps 5 and 6)
FRICTION_SETTLE_TIME = None    # None = the drone's setting (FA hexa 0.5, quad 0.06)

#Rotor command change cost (rad/s per s): smooths the rotor speeds the commands ask for
#(MPC_controller.ROTOR_CHANGE_TOLERANCE; FA hexa 1000, quad off)
ROTOR_CHANGE_TOLERANCE = None

#Start heading blend (s; None = off, BODY_TRACKING only): the COM reference starts at the drone's actual heading and
#blends (min-jerk) to the rod pointing into the wall over this long. A run starts 1-3 deg off facing the wall, which
#put the COM 2-6 cm off its reference with the pad on its own, and the MPC slid the drone over with up to 17 N sideways
#(the rod tip dipped up to 0.75 deg)
HEADING_BLEND_TIME = None

#Level attitude: tighter roll/pitch and rod-pitch tolerances, and a looser cost on the sideways body force (Fx, Fy), so
#the plan makes sideways force with the rotors instead of tilting (it tilted up to 1.5 deg, the tip 34 mm up, to borrow
#thrust for the retreat at release). The effort cost stays on the body force: one on the rotor speeds would make
#tilting cheaper still (tilting keeps the rotors near hover). None = the drone's setting (the FA hexa's is level, with
#these tolerances); True = these tolerances
LEVEL_ATTITUDE = None
LEVEL_ATTITUDE_TOLERANCE = 0.01     # rad, roll/pitch and rod pitch
LEVEL_FORCE_TOLERANCE = 60.0        # N, Fx and Fy away from hover
LEVEL_YAW = False                   # also the rod yaw at LEVEL_ATTITUDE_TOLERANCE (FA hexa default 0.0167 rad), so the rod
                                    # can't pivot about a stuck pad in yaw either (FA_all parked with 3 deg of yaw)

#One-sided push (FA drones): the push as a soft floor at PUSH_ONE_SIDED_MARGIN x mu x F_n instead of a quadratic pull
#toward PUSH_MARGIN x mu x F_n (MPC_controller.PUSH_ONE_SIDED)
PUSH_ONE_SIDED = False
PUSH_ONE_SIDED_MARGIN = 1.3

#Friction saturation cost (FA drones; N): asks for force until the model's friction reaches its limit against the
#wanted motion, i.e. until the pad would break free (MPC_controller.FRICTION_SATURATION_TOLERANCE; FA hexa 0.1).
#PUSH_TERM: the push term on FA drones (True/False; None = the drone's setting: FA hexa off, the friction cost replaces
#it; the push version tracks ~1 mm better with twice the rotor activity)
FRICTION_SATURATION_TOLERANCE = None
PUSH_TERM = None

#Pad tracking in contact (BODY_TRACKING drones; m, None = off): the pad's in-plane position as well as the COM's, at the
#contact steps. With the COM alone, friction rotated the rod ~0.18 deg back: the pad 3.5-4 mm behind, COM on target
#(MPC_controller.PAD_CONTACT_WEIGHT; FA hexa 0.005)
PAD_CONTACT_TOLERANCE = None

#Slide integrator (s, None = off): while the pad slides, the in-plane pad error integrates into a shift of the pad
#reference (shift += error x dt / SLIDE_INTEGRAL_TIME, at most SLIDE_INTEGRAL_LIMIT), so a steady lag (the model's
#friction 5-6% low, cost balance) gets taken out. It decays the same way when the reference isn't sliding, and resets
#when the contact phase ends.
SLIDE_INTEGRAL_TIME = None     # None = the drone's setting (FA hexa 0.5, quad off); 0 = off
SLIDE_INTEGRAL_LIMIT = 0.015    # m

#One-sided pull-off at release (FA drones; True/False, None = the drone's setting: FA hexa on): the pull-off as a floor
#(force away from the wall >= 0.2 N) instead of a quadratic toward 0.2 N, which also held back a strong retreat
#(MPC_controller.PULL_OFF_ONE_SIDED)
PULL_OFF_ONE_SIDED = None

#==================================================================================


#How many GPU replays of the MPC's CUDA graph to run during the first update, so the GPU is up to speed after it
#(after the CPU-only startup its first replays ran ~60% slower for ~7 updates)
GRAPH_WARMUP_REPLAYS = 30

if SEED is None:
    SEED = int(np.random.SeedSequence().entropy % 2**32)
np.random.seed(SEED)

RUN_FOLDER = Path(__file__).resolve().parent / "MPC_runs" / RUN_NAME
RUN_FOLDER.mkdir(parents=True, exist_ok=True)
print("Run name:", RUN_NAME, "| seed:", SEED, "| scenario:", SCENARIO)
print("Saving results to:", RUN_FOLDER)
open_event_log(RUN_FOLDER / f"{RUN_NAME}_events.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#CPU threads for torch. With a GPU the CPU only does batch-of-1 model steps (the friction estimator and the plots'
#force prediction), which run fastest on one thread; without one it runs everything.
NUM_CORES = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
torch.set_num_threads(1 if device.type == "cuda" else min(NUM_CORES, 4))


#-------------------- Wall, wind and model ---------------------------------------------

trajectory_generator = Trajectory_Generator(WIND_RANGE, WALL_YAW_RANGE, 0.1)
wind_vector, wall_normal_vector, wall_center_point = trajectory_generator.generate_wall_and_wind()
print("Wind:", wind_vector, f"({np.linalg.norm(wind_vector):.2f} m/s)")

#The model, on the GPU if there is one. contact_cutoff_gap: the contact force is cut off for pad nodes more than 1 mm
#from the wall, which removes the small phantom force the model predicts while hovering just off it.
model_setup = dict(wall_normal_vector=wall_normal_vector, wall_center_point=wall_center_point, wind_vector=wind_vector,
                   contact_cutoff_gap=0.001)
model = Drone_Dynamics(device, MODEL_PATH, **model_setup)

#A CPU copy for the batch-of-1 work (the friction estimator, the plots' force prediction): the GPU is slow at batch
#size 1, since every call waits on launch overhead
model_cpu = Drone_Dynamics(torch.device("cpu"), MODEL_PATH, **model_setup) if device.type == "cuda" else model
model.set_friction_scale(FRICTION_SCALE)
model_cpu.set_friction_scale(FRICTION_SCALE)
if device.type == "cuda":
    model.enable_cuda_graphs()

#The controller's settings and QP sizes for this drone (quad, or FA hexa: tilted rotors, force + rate commands)
drone_name = MPC_controller.use_drone(model)
if SWING_TOLERANCE is not None:
    MPC_controller.SWING_WEIGHT = 1 / SWING_TOLERANCE**2 if SWING_TOLERANCE > 0 else 0.0
for name, value in [("FORCE_INTO_WALL_CHANGE_TOLERANCE", FORCE_INTO_WALL_CHANGE_TOLERANCE),
                    ("ROTOR_CHANGE_TOLERANCE", ROTOR_CHANGE_TOLERANCE),
                    ("FRICTION_SATURATION_TOLERANCE", FRICTION_SATURATION_TOLERANCE)]:
    if value is not None:
        setattr(MPC_controller, name, value if value > 0 else None)
if PUSH_TERM is not None:
    MPC_controller.PUSH_TERM = PUSH_TERM
if SLIDE_INTEGRAL_TIME is None:
    SLIDE_INTEGRAL_TIME = MPC_controller.SLIDE_INTEGRAL_TIME
if FRICTION_SETTLE_TIME is None:
    FRICTION_SETTLE_TIME = MPC_controller.FRICTION_SETTLE_TIME
if PULL_OFF_ONE_SIDED is not None:
    MPC_controller.PULL_OFF_ONE_SIDED = PULL_OFF_ONE_SIDED
if PAD_CONTACT_TOLERANCE is not None:
    MPC_controller.PAD_CONTACT_WEIGHT = 1 / PAD_CONTACT_TOLERANCE**2 if PAD_CONTACT_TOLERANCE > 0 else None
MPC_controller.PUSH_ONE_SIDED, MPC_controller.PUSH_ONE_SIDED_MARGIN = PUSH_ONE_SIDED, PUSH_ONE_SIDED_MARGIN
if LEVEL_ATTITUDE:
    MPC_controller.COMMAND_TOLERANCE = MPC_controller.COMMAND_TOLERANCE.copy()
    MPC_controller.COMMAND_TOLERANCE[0:2] = LEVEL_FORCE_TOLERANCE
    MPC_controller.ATTITUDE_WEIGHT = MPC_controller.ROD_PITCH_WEIGHT = 1 / LEVEL_ATTITUDE_TOLERANCE**2
    if LEVEL_YAW:
        MPC_controller.ROD_YAW_WEIGHT = 1 / LEVEL_ATTITUDE_TOLERANCE**2
MOTOR_MIN, MOTOR_MAX, INPUT_SIZE = MPC_controller.MOTOR_MIN, MPC_controller.MOTOR_MAX, MPC_controller.INPUT_SIZE
print(f"drone: {drone_name} ({model.num_rotors} rotors, {INPUT_SIZE} commands, rotor speed limit {MOTOR_MAX:.0f} rad/s)")
print(f"friction mu: {model.friction_mu:.3f} (the network's sliding Ft/Fn; learned mu {model.friction_mu_learned:.3f}), "
      f"push margin {MPC_controller.PUSH_MARGIN} (push term {'on' if MPC_controller.PUSH_TERM else 'off'}), "
      f"friction saturation {MPC_controller.FRICTION_SATURATION_TOLERANCE}, rotor change {MPC_controller.ROTOR_CHANGE_TOLERANCE}")

#The MPC runs once per model step, and the sim steps once per MPC step (the sim records the pose for its
#finite-difference velocities once per model step, so a shorter sim step would hand the MPC a stale state)
MPC_dt = model.dt
simulation_dt = MPC_dt
pad_offset = model.pad_offset.cpu().numpy()
gate_center = model.cfg.pad_contact_radius + MPC_controller.CONTACT_GATE_MARGIN


#-------------------- Reference trajectory and simulator ---------------------------------------------

trajectory_generator.set_pad_offset(pad_offset)
drawn_path = None
if SCENARIO == "drawn":
    #A copy goes with the results, so the run can be repeated after the drawing changes
    drawn_path = Path(__file__).resolve().parent / DRAWN_PATH
    shutil.copy(drawn_path, RUN_FOLDER / "drawn_path.json")
trajectory_time_length, reference_trajectory = trajectory_generator.generate_trajectory(
    SCENARIO, force_range=(PUSH_FORCE, PUSH_FORCE), drawn_path=drawn_path)

hover_input = model.calculate_hover_inputs().cpu().numpy()
hover_command = model.hover_command(hover_input)

if SIMULATOR == "isaac":
    from isaac_simulator import IsaacDroneSim as DroneSim
elif SIMULATOR == "isaaclab3":
    from isaaclab3_simulator import IsaacLab3DroneSim as DroneSim
else:
    DroneSim = MujocoDroneSim
physics_dt = {} if PHYSICS_DT is None else {"physics_dt": PHYSICS_DT}
sim = DroneSim(model.cfg, wall_normal_vector, wall_center_point, wind_vector, motor_tau=MPC_controller.MOTOR_TAU,
               friction=WALL_FRICTION, show_viewer=False, **physics_dt)
state_vector_current = sim.reset(trajectory_generator.initial_state, hover_input)

#The inner loop the sim runs and the one the MPC predicts through (same math and gains), and the motor lag over one
#MPC step for the prediction
inner_loop_config = InnerLoopConfig(rate_gain=MPC_controller.INNER_LOOP_RATE_GAIN,
                                    min_thrust=model.cfg.k_f * MOTOR_MIN ** 2, max_thrust=model.cfg.k_f * MOTOR_MAX ** 2)
sim_inner_loop = InnerLoop(model.cfg, inner_loop_config)
model.inner_loop = InnerLoop(model.cfg, inner_loop_config, device=model.device)
model.motor_lag = motor_lag_factors(MPC_dt)

#The friction estimator (on the CPU model) and the yaw limit on the reference normal force
friction_estimator = FrictionScaleEstimator(model_cpu, (MOTOR_MIN, MOTOR_MAX), initial=FRICTION_SCALE,
                                           settle_steps=round(FRICTION_SETTLE_TIME / MPC_dt)) \
    if ESTIMATE_FRICTION else None
yaw_force_limit = None
if YAW_FORCE_LIMIT is not None:
    yaw_force_limit = YawForceLimit(model.cfg, pad_offset, wall_normal_vector, (MOTOR_MIN, MOTOR_MAX),
                                    fraction=YAW_FORCE_LIMIT)
    print(f"yaw limit: max yaw torque at hover {yaw_force_limit.max_yaw_torque:.3f} N m, "
          f"pad lever {yaw_force_limit.lever:.3f} m")

#Model values the controller needs (the push, the approach speed, the contact gate, the motor lag)
model_params = dict(k_f=model.motor_kf, mass=model.mass, gravity=float(model.cfg.gravity),
                    mu=model.friction_mu * FRICTION_SCALE, contact_radius=float(model.cfg.pad_contact_radius),
                    dt=MPC_dt, mixer=model.thrust_mixer() if model.planar else None, allocation=model.allocation,
                    planar=model.planar, pad_offset=pad_offset, inertia=np.asarray(model.cfg.inertia, dtype=float))

#Everything this run used, so the results can be matched to them later (the controller's tuning included)
controller_settings = {name: (value.tolist() if isinstance(value, np.ndarray) else value)
                       for name, value in vars(MPC_controller).items()
                       if name.isupper() and isinstance(value, (int, float, str, bool, np.ndarray))}
settings = dict(name=RUN_NAME, seed=SEED, scenario=SCENARIO, drawn_path=str(drawn_path) if drawn_path else None,
                simulator=SIMULATOR, drone=drone_name, push_force=PUSH_FORCE, wind_range=list(WIND_RANGE),
                wall_yaw_range=list(WALL_YAW_RANGE), wall_friction=WALL_FRICTION, horizon_length=HORIZON_LENGTH,
                model_path=str(MODEL_PATH), estimate_friction=ESTIMATE_FRICTION, friction_scale=FRICTION_SCALE,
                yaw_force_limit=YAW_FORCE_LIMIT, update_deadline=UPDATE_DEADLINE, mpc_dt=MPC_dt, inner_loop=asdict(inner_loop_config),
                retouch=RETOUCH, retouch_gap=RETOUCH_GAP, retouch_ramp_time=RETOUCH_RAMP_TIME,
                rotor_change_tolerance=MPC_controller.ROTOR_CHANGE_TOLERANCE, heading_blend_time=HEADING_BLEND_TIME,
                level_attitude=LEVEL_ATTITUDE, level_attitude_tolerance=LEVEL_ATTITUDE_TOLERANCE,
                level_force_tolerance=LEVEL_FORCE_TOLERANCE, level_yaw=LEVEL_YAW,
                push_one_sided=PUSH_ONE_SIDED, push_one_sided_margin=PUSH_ONE_SIDED_MARGIN,
                pad_contact_tolerance=PAD_CONTACT_TOLERANCE, slide_integral_time=SLIDE_INTEGRAL_TIME,
                slide_integral_limit=SLIDE_INTEGRAL_LIMIT, pull_off_one_sided=MPC_controller.PULL_OFF_ONE_SIDED,
                friction_saturation_tolerance=MPC_controller.FRICTION_SATURATION_TOLERANCE, push_term=MPC_controller.PUSH_TERM,
                friction_settle_time=FRICTION_SETTLE_TIME,
                controller=controller_settings, wind_vector=wind_vector.tolist(),
                wall_normal_vector=wall_normal_vector.tolist(), wall_center_point=wall_center_point.tolist())
with open(RUN_FOLDER / "settings.json", "w") as file:
    json.dump(settings, file, indent=2)


#-------------------- Histories ---------------------------------------------

t = np.arange(0, trajectory_time_length, simulation_dt)
steps = len(t)

state_vector = np.zeros((steps + 1, STATE_SIZE))
state_vector[0] = state_vector_current

#Start heading blend: the COM -> pad vector at the drone's actual heading, minus the one the COM reference uses
heading_offset = None
if HEADING_BLEND_TIME and MPC_controller.BODY_TRACKING:
    heading_offset = (quat_to_rot_matrix_np(state_vector_current[6:10]) @ pad_offset
                      - MPC_controller.body_reference(wall_normal_vector, pad_offset))

#input_vector[i] is the command applied between states[i] and states[i+1]
input_vector = np.full((steps + 1, INPUT_SIZE), np.nan)
command = hover_command
input_sequence = np.tile(hover_command, (HORIZON_LENGTH, 1))

normal_force_history = np.zeros(steps + 1)
predicted_force_history = np.full(steps + 1, np.nan)
model_pad_distance_history = np.full(steps + 1, np.nan)
mujoco_friction_history = np.full((steps + 1, 3), np.nan)
predicted_friction_history = np.full((steps + 1, 3), np.nan)
rotor_speed_history = np.full((steps + 1, model.num_rotors), np.nan)    #the sim's rotor speeds (thrust / k_f, after the motor lag)
rotor_speed_history[0] = hover_input
friction_scale_history = np.full(steps + 1, float(FRICTION_SCALE))     #the friction scale each step planned with
friction_estimate_updated = np.zeros(steps + 1, dtype=bool)            #whether the estimator updated (pad sliding)
late_update = np.zeros(steps + 1, dtype=bool)                          #whether the update was late (previous plan flown)
used_reference_force_history = np.full(steps + 1, np.nan)              #the reference F_n tracked, after the yaw limit
slide_shift_history = np.zeros(steps + 1)                             #the slide integrator's shift (m)
planned_output_history = np.full((steps + 1, HORIZON_LENGTH + 1, model.output_size), np.nan, dtype=np.float32)

#Time spent in each part of each simulation step (s), saved as timing_<name>. mpc_total is the controller's own time
#(what has to fit in one MPC step for real time); force_prediction and mujoco_step are the simulation and plots.
#The first MPC update includes torch.compile and recording the CUDA graph.
#   reference:    the reference window and the yaw limit
#   rollout:      the nominal rollout, its Jacobians and the inner loop's (one CUDA graph on the GPU), with the
#                 friction estimator running on the CPU meanwhile
#   outputs_copy: copying everything to numpy
#   qp_rows, qp_setup, qp_solve, qp_iterations, qp_total: inside mpc_control_batched (see MPC_controller.last_timing)
TIMING_NAMES = ["force_prediction", "mujoco_step", "reference", "rollout", "outputs_copy", "qp_rows", "qp_setup",
                "qp_solve", "qp_iterations", "qp_total", "mpc_total", "step_total"]
timing_history = {name: np.full(steps + 1, np.nan) for name in TIMING_NAMES}

#The motors' squared speeds right now (thrust / k_f); the sim starts with the motors at hover
motor_speed_squared = hover_input ** 2


def save_run_data(steps_done):
    #Everything needed to look at or replay this run
    np.savez(RUN_FOLDER / f"{RUN_NAME}.npz",
             times=np.arange(steps_done + 1) * simulation_dt,
             states=state_vector[:steps_done + 1],
             inputs=input_vector[:steps_done],
             rotor_speeds=rotor_speed_history[:steps_done + 1],
             normal_force=normal_force_history[:steps_done + 1],
             predicted_force=predicted_force_history[:steps_done + 1],
             mujoco_friction=mujoco_friction_history[:steps_done + 1],
             predicted_friction=predicted_friction_history[:steps_done + 1],
             model_pad_distance=model_pad_distance_history[:steps_done + 1],
             friction_scale=friction_scale_history[:steps_done + 1],
             friction_estimate_updated=friction_estimate_updated[:steps_done + 1],
             used_reference_force=used_reference_force_history[:steps_done + 1],
             slide_shift=slide_shift_history[:steps_done + 1],
             late_update=late_update[:steps_done + 1],
             planned_outputs=planned_output_history[:steps_done + 1],
             initial_state=trajectory_generator.initial_state,
             hover_input=hover_input,
             wind_vector=wind_vector,
             wall_normal_vector=wall_normal_vector,
             wall_center_point=wall_center_point,
             simulation_dt=simulation_dt,
             mpc_dt=MPC_dt,
             mpc_gate_d0=gate_center,
             seed=SEED,
             reference_time=trajectory_generator.reference_time,
             **{"reference_" + key: value for key, value in reference_trajectory.items()},
             **{"timing_" + name: values[:steps_done] for name, values in timing_history.items()})
    print(f"Saved run data ({steps_done} steps) to {RUN_FOLDER / f'{RUN_NAME}.npz'}")


#-------------------- Simulation loop ---------------------------------------------

crash_logged = False
retouch_time = None          #time since the pad got back to the wall, while a re-touch ramp runs (RETOUCH)
touched = False              #whether the pad has touched in this contact phase (RETOUCH)
slide_shift = np.zeros(3)    #the slide integrator's pad reference shift (SLIDE_INTEGRAL_TIME)
print("Starting simulation:", steps, "steps")
for step, time_now in enumerate(t):
    print("Time step:", step)
    if step == 1:
        #Everything set up so far (step 0 compiles and captures the graphs) lives for the whole run: take it out of
        #Python's garbage collector's scans, so a collection can't stall an MPC update scanning torch's and MuJoCo's
        #objects (suspected cause of the ~30 ms stalls once or twice a run; the slow_update events say)
        gc.collect()
        gc.freeze()
    step_start = timer(device)

    #What the model predicts the contact force will be over this step, at the rotors' speeds now (for the plots)
    predicted_force_history[step + 1], predicted_friction_history[step + 1] = model_cpu.predict_contact_force(
        torch.as_tensor(state_vector_current, dtype=torch.float32),
        torch.as_tensor(np.sqrt(motor_speed_squared), dtype=torch.float32))
    timing_history["force_prediction"][step] = timer(device) - step_start

    #One MPC step of the sim, with the inner loop turning the command into rotor thrusts every 2 ms
    section_start = timer(device)
    input_vector[step] = command
    state_vector_current = sim.step(command, simulation_dt, inner_loop=sim_inner_loop)
    state_vector[step + 1] = state_vector_current
    normal_force_history[step + 1] = sim.get_normal_force()
    mujoco_friction_history[step + 1] = sim.get_friction_force()
    motor_speed_squared = sim.rotor_thrust / model.cfg.k_f
    rotor_speed_history[step + 1] = np.sqrt(motor_speed_squared)

    #The friction estimator's data for this step: the state before it, the rotor speeds the motors actually ran at
    #(their mean thrust over the step / k_f; on hardware, the ESCs' rpm telemetry), and the state now. It runs during
    #the MPC update, while the CPU waits on the GPU.
    if friction_estimator is not None:
        friction_estimator.start(state_vector[step], np.sqrt(np.maximum(sim.mean_rotor_thrust, 0.0) / model.cfg.k_f),
                                 state_vector_current)
    timing_history["mujoco_step"][step] = timer(device) - section_start

    #Sim events: something other than the pad hit the wall, or the drone tilted past 60 deg
    set_log_step(step, time_now)
    if sim.crash_message and not crash_logged:
        log_event("crash", sim.crash_message)
        crash_logged = True
    tilt = np.degrees(np.arccos(np.clip(quat_to_rot_matrix_np(state_vector_current[6:10])[2, 2], -1, 1)))
    if tilt > 60:
        log_event("large_tilt", f"{tilt:.0f} deg")

    # ---------------- MPC update ----------------
    mpc_start = timer(device)
    gc_before = [stats["collections"] for stats in gc.get_stats()]

    #The reference over the horizon, with the normal force lowered where a sideways slide would need too much yaw
    reference_window = trajectory_generator.get_reference_window(time_now, MPC_dt, HORIZON_LENGTH)
    if yaw_force_limit is not None:
        yaw_force_limit.apply(reference_window, friction_estimator.friction_coefficient if friction_estimator
                              else model.friction_mu * FRICTION_SCALE)
    used_reference_force_history[step] = reference_window["normal_force"][0]

    #Start heading blend: the pad reference shifted so the COM reference starts where the COM is (see HEADING_BLEND_TIME)
    if heading_offset is not None and time_now < HEADING_BLEND_TIME:
        s_blend = np.clip((time_now + MPC_dt * np.arange(HORIZON_LENGTH + 1)) / HEADING_BLEND_TIME, 0.0, 1.0)
        fade = 1 - s_blend**3 * (10 - 15 * s_blend + 6 * s_blend**2)
        fade_rate = -30 * s_blend**2 * (1 - s_blend)**2 / HEADING_BLEND_TIME
        reference_window["pad_position"] = reference_window["pad_position"] - fade[:, None] * heading_offset
        reference_window["pad_velocity"] = reference_window["pad_velocity"] - fade_rate[:, None] * heading_offset

    #The previous plan moved by one step, with its last command repeated
    rollout_input_sequence = np.vstack([input_sequence[1:], input_sequence[-1:]])

    #Nominal rollout of that plan through the inner loop and the motor lag, the Jacobians along it, and the inner loop's
    #own Jacobians (one CUDA graph on the GPU; its first call records it, and the extra replays bring the GPU up to
    #speed). The friction estimator runs on the CPU while the GPU works.
    section_start = timer(device)
    timing_history["reference"][step] = section_start - mpc_start
    rate_arguments = (torch.as_tensor(state_vector_current, dtype=torch.float32, device=model.device),
                      torch.as_tensor(rollout_input_sequence, dtype=torch.float32, device=model.device),
                      torch.as_tensor(motor_speed_squared, dtype=torch.float32, device=model.device),
                      1)
    (nominal_states, nominal_outputs, A_all, B_all, C_all, D_all, _, rotor_commands,
     rotor_from_dx, rotor_from_du, unclipped_rotor_commands) = model.rollout_and_linearize_rates(
        *rate_arguments, while_waiting=friction_estimator.update if friction_estimator else None)
    if step == 0:
        for _ in range(GRAPH_WARMUP_REPLAYS):
            model.rollout_and_linearize_rates(*rate_arguments)
    timing_history["rollout"][step] = timer(device) - section_start

    #The friction estimator's new scale goes to the GPU model and the push's mu for the next update (this update
    #planned with the one before)
    if friction_estimator is not None:
        friction_scale = friction_estimator.update()
        model.set_friction_scale(friction_scale)
        model_params["mu"] = friction_scale * friction_estimator.model_mu     #the push: theta x the model's own Ft/Fn
        friction_scale_history[step + 1] = friction_scale
        friction_estimate_updated[step + 1] = friction_estimator.updated
        print(f"  friction scale: {friction_scale:.3f}" + (" (sliding, updated)" if friction_estimator.updated else ""))

    section_start = timer(device)
    A_list, B_list, C_list, D_list = (list(to_np(M)) for M in (A_all, B_all, C_all, D_all))
    nom_states, nom_outputs = list(to_np(nominal_states)), list(to_np(nominal_outputs))
    model_pad_distance_history[step + 1] = nom_outputs[0][12]
    timing_history["outputs_copy"][step] = timer(device) - section_start

    #Re-touch: the pad off the wall while the reference wants contact restarts the force ramp (see RETOUCH)
    if RETOUCH:
        pad_gap = nom_outputs[0][12] - model_params["contact_radius"]
        in_contact_phase = reference_window["contact_flag"][0] > 0.5
        touched = touched or (in_contact_phase and pad_gap <= RETOUCH_GAP)
        if not in_contact_phase:
            touched, retouch_time = False, None
        MPC_controller.RETOUCH_APPROACH_GAP = RETOUCH_GAP if touched else None
        if touched and pad_gap > RETOUCH_GAP:
            if retouch_time is None or retouch_time > 0:
                log_event("retouch", f"pad {1000 * pad_gap:.2f} mm off the wall - force ramp restarted")
            retouch_time = 0.0
        elif retouch_time is not None:
            retouch_time += MPC_dt
        if retouch_time is not None:
            s_ramp = np.clip((retouch_time + MPC_dt * np.arange(HORIZON_LENGTH + 1)) / RETOUCH_RAMP_TIME, 0.0, 1.0)
            reference_window["normal_force"] = reference_window["normal_force"] * s_ramp**3 * (10 - 15 * s_ramp + 6 * s_ramp**2)
            used_reference_force_history[step] = reference_window["normal_force"][0]
            if retouch_time >= RETOUCH_RAMP_TIME:
                retouch_time = None

    #Slide integrator: the in-plane pad error while sliding shifts the pad reference (see SLIDE_INTEGRAL_TIME)
    if SLIDE_INTEGRAL_TIME:
        in_plane = np.eye(3) - np.outer(wall_normal_vector, wall_normal_vector)
        reference_speed = np.linalg.norm(in_plane @ reference_window["pad_velocity"][0])
        if reference_window["contact_flag"][0] <= 0.5:
            slide_shift[:] = 0.0
        elif reference_speed > 0.02:
            slide_shift += in_plane @ (reference_window["pad_position"][0] - nom_outputs[0][3:6]) * MPC_dt / SLIDE_INTEGRAL_TIME
            slide_shift *= min(1.0, SLIDE_INTEGRAL_LIMIT / max(np.linalg.norm(slide_shift), 1e-12))
        else:
            slide_shift *= np.exp(-MPC_dt / SLIDE_INTEGRAL_TIME)
        in_contact = (reference_window["contact_flag"] > 0.5)[:, None]
        reference_window["pad_position"] = reference_window["pad_position"] + in_contact * slide_shift
        slide_shift_history[step] = np.linalg.norm(slide_shift)

    #The QP about that plan, solved: the new command sequence and the outputs it planned on
    input_sequence, planned_outputs = mpc_control_batched(
        A_list, B_list, C_list, D_list, nom_states, rollout_input_sequence, nom_outputs, command, reference_window,
        hover_input, hover_command, wall_normal_vector, model_params, motor_speed_squared,
        rotor_commands, (rotor_from_dx, rotor_from_du, unclipped_rotor_commands))
    planned_output_history[step + 1] = planned_outputs
    for name, value in MPC_controller.last_timing.items():
        timing_history[name][step] = value

    command = input_sequence[0]
    timing_history["mpc_total"][step] = timer(device) - mpc_start

    #Too late (step 0 doesn't count: it compiles and records the CUDA graph): fly the previous plan's next command, and
    #start the next update from the previous plan
    if step > 0 and UPDATE_DEADLINE is not None and timing_history["mpc_total"][step] > UPDATE_DEADLINE:
        input_sequence = rollout_input_sequence
        command = input_sequence[0]
        late_update[step] = True
        gc_runs = [stats["collections"] - before for stats, before in zip(gc.get_stats(), gc_before)]
        log_event("late_update", f"{1000 * timing_history['mpc_total'][step]:.0f} ms, flew the previous plan; "
                                 f"garbage collections during it (generation 0/1/2): {gc_runs}")
    timing_history["step_total"][step] = timer(device) - step_start
    print(f"  command: {np.round(command, 3)} | MPC update: {timing_history['mpc_total'][step]:.3f} s")


#-------------------- Save and plot ---------------------------------------------

save_run_data(steps)
times = np.arange(steps + 1) * simulation_dt

plot_tracking(times, state_vector, trajectory_generator.sample(times), pad_offset, wall_normal_vector, wall_center_point,
              normal_force_history=normal_force_history,
              predicted_force_history=predicted_force_history,
              used_reference_force_history=used_reference_force_history,
              mujoco_friction_history=mujoco_friction_history,
              predicted_friction_history=predicted_friction_history,
              model_pad_distance_history=model_pad_distance_history, contact_d0=gate_center,
              input_history=rotor_speed_history, hover_input=hover_input,
              planned_outputs=planned_output_history, mpc_dt=MPC_dt,
              save_path=RUN_FOLDER / "tracking.png")

animate_flight(model.cfg, wall_normal_vector, wall_center_point, state_vector, dt=simulation_dt,
               reference_positions=reference_trajectory["pad_position"], pad_offset=pad_offset,
               save_path=RUN_FOLDER / "flight.gif")

if SIMULATOR == "isaac":
    os._exit(0)     # Isaac Sim's shutdown can hang; everything is saved by now
