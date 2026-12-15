#The MPC controller: its weights and limits, and the QP that picks the thrust + body rate commands.
#
#The QP's inputs are the inner loop's commands (inner_loop.py), which it turns into rotor speed commands:
#   quad (rotors all along body z):  [collective thrust (N), p, q, r (body rates, rad/s)]
#   FA hexa (tilted rotors):          [Fx, Fy, Fz (body-frame force, N), p, q, r]
#mpc_control_batched writes the QP for the whole horizon as rows on each step's variables and solves it with HPIPM
#(the QP solver inside acados, a Riccati-based solver made for MPC).
#
#Everything in this file is tuned and shouldn't need changing between runs; the run file holds the experiment settings.
#The values below are the quad's; DRONE_SETTINGS (at the end of the settings) holds what's different for other drones,
#and use_drone(model) applies them and sizes the QP for the drone's rotors and commands.

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.special import expit
from ctypes import CDLL, byref, c_char_p, c_double, c_int, c_size_t, c_void_p, cast, create_string_buffer
try:
    #HPIPM's Python wrapper; its libraries load when it's first used
    from hpipm_python import hpipm_ocp_qp_dim, hpipm_ocp_qp, hpipm_ocp_qp_sol
except ImportError:
    hpipm_ocp_qp_dim = None

from utilities import to_np, timer, quat_to_rot_matrix_np


#State: [position(3), velocity(3), quaternion(4), angular_velocity(3), velocity_km1(3), angular_velocity_km1(3)]
STATE_SIZE = 19
#Input: the inner loop's command, [thrust, p, q, r] (4) or [Fx, Fy, Fz, p, q, r] (6); and the number of rotors.
#Set by use_drone.
INPUT_SIZE = 4
NUM_ROTORS = 4


#---------------------------------- Limits ----------------------------------------

MOTOR_MIN = 0.0                 # rad/s
MOTOR_MAX = 1000.0              # rad/s
CONTACT_MAX_DIST = 0.005        # m, pad from the wall while in contact (soft)
ROTOR_MIN_DIST = 0.05           # m, rotors from the wall (hard)
ROLL_LIM = np.pi / 4            # rad
PITCH_LIM = np.pi / 4           # rad

#Motor lag: each rotor's thrust follows its command through a first-order lag with this time constant (as in MuJoCo;
#the run file gives the simulator this value). 0 turns the lag off.
MOTOR_TAU = 0.025               # s


#---------------------------------- Tracking costs ----------------------------------------
#Each weight is 1 / tolerance^2

POSITION_WEIGHT  = 1 / 0.02**2  # 2 cm
VELOCITY_WEIGHT  = 1 / 0.1**2   # 0.1 m/s
#Rod orientation, split along the wall's axes: yaw = the rod tilting sideways (along the wall), pitch = tilting up or
#down the wall. Separate because pitch has to stay free (the rod is mounted ~8 deg tip-up, and the approach and the push
#both need body pitch), while yaw only swings the pad around on the wall.
ROD_YAW_WEIGHT   = 1 / 0.05**2  # rad sideways off the wall normal
ROD_PITCH_WEIGHT = 1 / 0.1**2   # rad up or down off the wall normal
ANG_VEL_WEIGHT   = 1 / 0.5**2   # 0.5 rad/s
#Roll and pitch (outputs 1 and 2) against level. 0 = off (the quad has to tilt to move); the FA hexa keeps level.
ATTITUDE_WEIGHT  = 0.0
#What the position and velocity costs track. False: the pad (the quad, which moves by tilting). True: the body (COM),
#against the COM reference body_reference puts the pad on its reference with the drone level and facing the wall.
#For a fully actuated drone: rotating then doesn't move what's tracked, so tilting or yawing the long rod to swing
#the pad isn't a cheap way to cut the position error, and the attitude costs don't have to fight it.
BODY_TRACKING    = False
#Normal force: 0.3 N. Tighter (0.15 N) held the force better in the old rotor-speed controller, but with thrust + rate
#commands 0.3 N is better: vertical 1234 went 2.8 -> 1.5 mm, 0.15 -> 0.10 N, and the MPC can give up some force when
#yaw runs out in a sideways slide.
NORMAL_FORCE_WEIGHT = 1 / 0.3**2
#Velocity into or out of the wall while the reference is in contact (the position and velocity costs above drop it
#then), wherever the plan has the pad: damps the motion against the wall, which otherwise only the stiff contact force
#acts on. 0 = off (the quad: its push on the wall comes through its attitude, which slows it down already).
CONTACT_NORMAL_VELOCITY_WEIGHT = 0.0

#Contact gate: the costs and constraints that apply in contact are weighted by a sigmoid of the planned pad distance,
#centered CONTACT_GATE_MARGIN outside the pad's contact spheres (so it's ~1 when touching), CONTACT_GATE_TAU wide
CONTACT_GATE_MARGIN = 0.002     # m
CONTACT_GATE_TAU = 0.0005       # m

#Terminal cost: an LQR cost-to-go on the error at the end of the horizon, standing in for everything after step N,
#so a short horizon still sees where its last state is heading. P solves the discrete algebraic Riccati equation for
#the last step's linearization with the inner loop's feedback in it (see terminal_cost_factor and terminal_error).
#0 turns it off.
TERMINAL_WEIGHT = 1.0


#---------------------------------- Commands ----------------------------------------
#Tolerances and limits per input, in the order [thrust, p, q, r]:
#   COMMAND_TOLERANCE: input cost, thrust from hover and rates from 0
#   COMMAND_CHANGE_TOLERANCE, COMMAND_CHANGE_LIMIT: per second (cost, hard limit)
#   COMMAND_TRUST_REGION: per MPC step away from the nominal plan
#   RATE_LIMIT: body rate commands, rad/s; the thrust's limits come from the rotors' (MOTOR_MIN, MOTOR_MAX)
#The rotors' speed limits become constraints on the rotor commands the inner loop will give (linearized, soft with
#SLACK_WEIGHT_ROTOR per rad/s over).
COMMAND_TOLERANCE        = np.array([5.0, 1.0, 1.0, 1.0])
COMMAND_CHANGE_TOLERANCE = np.array([100.0, 30.0, 30.0, 30.0])
COMMAND_CHANGE_LIMIT     = np.array([500.0, 300.0, 300.0, 300.0])
COMMAND_TRUST_REGION     = np.array([5.0, 2.0, 2.0, 2.0])
RATE_LIMIT               = 6.0
SLACK_WEIGHT_ROTOR       = 100.0
#The inner loop's rate gains (roll, pitch, yaw), 1/s, for InnerLoopConfig (the run file passes them)
INNER_LOOP_RATE_GAIN     = (20.0, 20.0, 8.0)

#Proximal term: penalizes du, the change from the nominal (shifted) plan, not the input itself, with a tolerance of
#PROXIMAL_FRACTION of the trust region. It adds curvature in input directions the other costs barely see (stuck
#contact, where the stiff force rows dominate everything else), without pulling the inputs anywhere; it costs nothing
#once a plan stops changing. 0 turns it off.
PROXIMAL_FRACTION = 0.2


#---------------------------------- Soft constraints ----------------------------------------
#L1 (exact penalty) slacks: cost = weight * violation. Above a threshold weight the constraint holds exactly whenever
#it can, so these only need to be "big enough": 100 / tolerance makes one tolerance of violation cost as much as
#100 steps of being one tolerance off in a tracking cost. Contact distance is kept weak on purpose: enforced
#exactly, it makes the MPC tilt the pad so the closest node satisfies it (it limits the closest node, not the center).
SLACK_WEIGHT_CONTACT_DISTANCE = 1 / 0.1      # per m too far off the wall (weak on purpose)
SLACK_WEIGHT_APPROACH = 100 / 0.02           # per m/s over the approach speed limit

#Approach speed limit: the pad's speed into the wall must stay under gap / APPROACH_TIME + TOUCH_SPEED,
#so it slows down as it closes in and touches at about TOUCH_SPEED. Far from the wall the limit is loose.
#It applies only at steps where the planned pad isn't touching (contact gate < 0.5, from the pad distance, not the
#contact flag): once touching, the wall stops the motion and the force cost takes over.
APPROACH_TIME = 0.2             # s, about the time to close the remaining gap at the allowed speed
TOUCH_SPEED   = 0.02            # m/s, allowed speed into the wall at contact


#---------------------------------- Push and pull-off ----------------------------------------
#Breaking the pad loose: in contact, where the pad should move in-plane faster than the plan has it moving,
#the force the drone delivers AT THE PAD along that direction is pushed toward PUSH_MARGIN * mu * F_n
#(mu is the friction the MPC plans with). The push fades out as the planned speed reaches the wanted speed.
#"At the pad" means the sideways force comes with the torque that keeps the body from swinging around the pad,
#so the push and the rod orientation cost ask for the same thing instead of fighting (see stuck_push_arrays).
PUSH_WEIGHT     = 1 / 0.1**2    # 0.1 N, for the push force
SWING_WEIGHT    = 1 / 0.1**2    # 0.1 N, for the swing (as a force at the pad)
PUSH_MARGIN     = 2.0           # over the friction limit: the push is one cost among several, so the drone delivers
                                # less than the target. Tuned with the learned mu: with the implied mu (model.friction_mu
                                # now) it needs scaling by learned / implied for the same push (TODO quad)
SLIDE_MIN_SPEED = 0.01          # m/s, wanted in-plane speed above this counts as a slide
#The push is sized from the larger of the plan's and the reference's normal force: from the plan's alone, a sagging
#normal force shrank the push with it (stuck in the vertical slide, F_n drifted from 1.0 to ~0.45 N and the pad stayed
#stuck and fell behind)
PUSH_FORCE_FROM_REFERENCE = True
#The push is sized from the reference's normal force alone: a contact force spike (the pad hitting the wall) then can't
#make a big push right as the pad bounces off and friction vanishes
PUSH_FORCE_REFERENCE_ONLY = False
CATCH_UP_TIME   = 0.5           # s, the wanted speed includes closing the in-plane position error over this time

#Pulling the pad off: where the reference releases (no contact, moving away from the wall) but the plan still has
#the pad touching, the force the drone applies away from the wall is pushed toward PULL_OFF_FORCE (weighted like the
#push). Only during a release: pulling off during the approach would delay the first touch. Linearized about a touching
#pad, the model can't predict leaving (easing off just lowers the contact force), so without this the pad can sit on
#the wall pressing lightly after a release. It fades out with the contact gate once the plan has the pad off the wall.
PULL_OFF_FORCE  = 0.2           # N, away from the wall


#---------------------------------- Other drones ----------------------------------------
#What's different from the quad values above, per drone (use_drone picks the entry from the model's config):
#   fa_hexa: AM-Bench's fully actuated hexa (tilted rotors, 23 N each) with the 1.2 m rod. It tracks the body, not the
#     pad (BODY_TRACKING: tracking the pad, the plans pitched and then yawed the 1.2 m rod to swing a stuck pad, and
#     the tight attitude weights that stopped that made contact chatter). Rod/attitude tolerances a third of the quad's,
#     position 1 cm, push margin 3 (with the implied mu), roll and pitch held level, and its command is the body force
#     vector (forces scaled by its ~4x weight) plus rates. Its yaw comes from the tilted rotors, so the yaw rate gain
#     is back up to 20. Neither sizing its push from the reference force alone (PUSH_FORCE_REFERENCE_ONLY) nor damping
#     its velocity into the wall in contact (CONTACT_NORMAL_VELOCITY_WEIGHT 1/0.01^2) fixed the bouncing on a 0.25 m/s
#     drawing: that comes from the model, which above ~0.15 m/s predicts ~3 N with the pad skimming just off the wall.
#     The damping made it worse (pad off the wall 42% vs 30%); the reference-only push left the pad stuck for 25% of
#     vertical 1234's slide (9.1 mm RMS, vs 4.4 without), as the normal force ran above the reference.
#     Its rate commands' change tolerance: the quad's 30 let the plan undo the friction's twist on the 1.2 m rod in full
#     every step and flip back. At 10 (12-run sweep) the rotors were ~30% calmer and the circles tracked as well, but holds
#     tracked worse (push pad RMS 1.3-4.0 -> 3.1-5.3 mm, the rod's twist corrected slower) and horizontal 42 thrashed the
#     body forces at the first touch (Fz 42-78 N); 20 is in between (an Fx change tolerance of 50 didn't calm the rotors).
#     Push margin 3: at 1.5 the 0.08 m/s drawing's rotors were calmer (rotor jump 10.4 -> 6.0 rad/s per step), but in
#     the sweep the circles' pads stuck mid-circle (circle 7: stopped 0.3 s, 86 mm behind, then broke loose at 0.7 m/s).
#     Swing row: its push used to be the body-force row alone (both of the quad's rows, through the attitude, made its
#     plans jump when a slide began). The swing row is back on its own, with a looser tolerance (1 N at the pad) than
#     the force row's 0.1 N, so a sideways push comes with the yaw torque that keeps the rod from swinging (testing).
DRONE_SETTINGS = dict(
    quad=dict(),
    fa_hexa=dict(
        POSITION_WEIGHT=1 / 0.01**2,
        ROD_YAW_WEIGHT=1 / (0.05 / 3)**2,
        ROD_PITCH_WEIGHT=1 / (0.1 / 3)**2,
        ATTITUDE_WEIGHT=1 / 0.05**2,
        BODY_TRACKING=True,
        PUSH_MARGIN=3.0,
        SWING_WEIGHT=1 / 1.0**2,
        COMMAND_TOLERANCE=np.array([20.0, 20.0, 20.0, 1.0, 1.0, 1.0]),
        COMMAND_CHANGE_TOLERANCE=np.array([400.0, 400.0, 400.0, 20.0, 20.0, 20.0]),
        COMMAND_CHANGE_LIMIT=np.array([2000.0, 2000.0, 2000.0, 300.0, 300.0, 300.0]),
        COMMAND_TRUST_REGION=np.array([20.0, 20.0, 20.0, 2.0, 2.0, 2.0]),
        INNER_LOOP_RATE_GAIN=(20.0, 20.0, 20.0)),
)


def use_drone(model):
    #Sets this module up for the model's drone (model: Drone_Dynamics): its DRONE_SETTINGS entry, the QP's sizes for
    #its rotors and commands, and the rotor speed limit from its thrust limit. Call once, before the first MPC update.
    #Returns the DRONE_SETTINGS name it used.
    global MOTOR_MAX
    name = "quad" if model.planar else "fa_hexa"
    globals().update(DRONE_SETTINGS[name])
    set_sizes(model.num_rotors, model.command_size)
    if model.cfg.rotor_thrust_max:
        MOTOR_MAX = float(np.sqrt(model.cfg.rotor_thrust_max / model.cfg.k_f))
    return name


#Timing of the last mpc_control_batched call (s), for the run file to record:
#   qp_rows:  writing the costs and constraints (everything before the solver)
#   qp_setup: handing them to HPIPM
#   qp_solve: the solver itself (qp_iterations: its iterations)
#   qp_total: the whole call, including the checks before and the outputs after
last_timing = {}


#---------------------------------- Event log ----------------------------------------
#One line per thing that went wrong (failed or suboptimal solves, numerical trouble, slacks in use, rotors at their
#limits, the trust region hit), so a run can be reviewed from one dense file instead of the console.
#open_event_log(path) once per run, set_log_step(step, time) every step, log_event(...) anywhere.
_event_log = None
_log_step = (0, 0.0)

def open_event_log(path):
    global _event_log
    _event_log = open(path, "w", buffering=1)      #line buffered, so the file is complete even if the run crashes
    _event_log.write("step,time_s,event,details\n")

def set_log_step(step, time):
    global _log_step
    _log_step = (step, time)

def log_event(event, details=""):
    details = str(details).replace(",", ";")      #keeps every line at four CSV fields
    print(f"  [{event}] {details}")
    if _event_log is not None:
        _event_log.write(f"{_log_step[0]},{_log_step[1]:.2f},{event},{details}\n")


def log_solution(slack_maxes, first_rotor_commands, first_du, trust_region):
    #Logs the slacks in use, rotors at their limits, and a first step that hits the trust region
    over = [f"{name} {scale * value:.2f} {unit}" for name, value, limit, scale, unit in [
        ("contact", slack_maxes[0], 0.001, 1000, "mm"),
        ("approach", slack_maxes[1], 0.01, 100, "cm/s")] if value > limit]
    if over:
        log_event("slack", "; ".join(over))
    saturated = np.flatnonzero((first_rotor_commands <= MOTOR_MIN + 1.0) | (first_rotor_commands >= MOTOR_MAX - 1.0))
    if len(saturated):
        log_event("rotor_saturated", " ".join(f"rotor{j + 1}={first_rotor_commands[j]:.0f}" for j in saturated))
    if np.any(np.abs(first_du) >= trust_region - 1e-3):
        log_event("trust_region_hit", "du = " + " ".join(f"{v:.3g}" for v in first_du))


#---------------------------------- Motor lag ----------------------------------------
#Over one step of length dt with the command held, the squared rotor speed (thrust / k_f) goes from s0 toward the
#squared command c: at the end it is (1 - end) c + end s0, and its average over the step is (1 - average) c + average s0.
def motor_lag_factors(dt):
    if MOTOR_TAU <= 0:
        return 0.0, 0.0
    end = np.exp(-dt / MOTOR_TAU)
    average = MOTOR_TAU / dt * (1.0 - end)
    return end, average


def motor_step(speed_squared, command, dt):
    #Runs the motors one step from their squared speeds now (4,), holding the command (4,).
    #Returns the effective rotor speed over the step (the model's input) and the squared speed at the end.
    end, average = motor_lag_factors(dt)
    command_squared = np.asarray(command, dtype=float) ** 2
    effective = np.sqrt((1.0 - average) * command_squared + average * speed_squared)
    return effective, (1.0 - end) * command_squared + end * speed_squared


def motor_effective_speeds(commands, speed_squared, dt):
    #The effective rotor speeds over a horizon of commands (N, 4), from the squared speeds now (4,): motor_step over
    #the whole horizon at once, with s_k = end^k s_0 + (1 - end) sum_{j<k} end^(k-1-j) u_j^2
    commands = np.asarray(commands, dtype=float)
    end, average = motor_lag_factors(dt)
    steps = np.arange(len(commands))
    age = steps[:, None] - 1 - steps[None, :]
    lag = np.where(age >= 0, end ** np.maximum(age, 0), 0.0)
    speeds_squared = (end ** steps)[:, None] * speed_squared + (1.0 - end) * lag @ commands ** 2
    return np.sqrt((1.0 - average) * commands ** 2 + average * speeds_squared)


def motor_lag_rows(commands, speed_squared, dt, scale):
    #The motor lag as a recursion for the QP, linearized about these commands (N, 4), from the squared speeds now (4,).
    #z_k is the deviation of the lag state (the squared speed at the start of step k), divided by scale (4,) so it's
    #in rad/s like the commands and the QP coefficients stay near 1:
    #   z_0 = 0,   z_{k+1} = end z_k + z_from_u_k du_k,   d_omega_k = omega_from_u_k du_k + omega_from_z_k z_k
    #Each step only involves its own du_k and z_k, which keeps the QP's stages separate.
    #Returns the effective speeds (N, 4) and the per-step, per-rotor coefficients (each (N, 4)).
    commands = np.asarray(commands, dtype=float)
    end, average = motor_lag_factors(dt)
    effective = motor_effective_speeds(commands, speed_squared, dt)

    #omega^2 = (1 - average) u^2 + average s  ->  d_omega = (1 - average) u / omega du + average / (2 omega) ds
    #s_next = (1 - end) u^2 + end s           ->  ds_next = (1 - end) 2 u du + end ds,   with ds = scale z
    effective_safe = np.maximum(effective, 1.0)
    omega_from_u = (1.0 - average) * commands / effective_safe
    omega_from_z = average * scale / (2.0 * effective_safe)
    z_from_u = (1.0 - end) * 2.0 * commands / scale
    return effective, omega_from_u, omega_from_z, z_from_u


#Zeroes Jacobian entries that are float32 round-off: anything under JACOBIAN_ZERO times the largest entry in its row.
#The autograd Jacobians come out of float32 math, so entries around 1e-11 to 1e-13 are noise, but they stretch the
#QP's coefficient range across ~17 orders of magnitude, which the solver's tolerances can't resolve.
#Also zeroes anything under JACOBIAN_FLOOR outright: rows that should be exactly zero come out of autograd as pure
#round-off, and a row-relative test keeps those (the noise is its own row maximum). Nothing physical in these
#units is that small (the smallest real entries, position vs rotor speed over one step, are ~1e-6).
JACOBIAN_ZERO = 1e-6
JACOBIAN_FLOOR = 1e-9

def clean_jacobians(matrices):
    #All the horizon's matrices at once: (N, rows, columns)
    matrices = np.array(matrices, dtype=float)
    magnitude = np.abs(matrices)
    threshold = np.maximum(JACOBIAN_ZERO * magnitude.max(axis=-1, keepdims=True), JACOBIAN_FLOOR)
    matrices[magnitude < threshold] = 0.0
    return matrices


#Snaps gate values within GATE_SNAP of 0 or 1 to exactly 0 or 1. A sigmoid far from its center gives values like
#1e-20 or 1 - 1e-9; as cost weights (and through the tangent projection) those become tiny QP coefficients
#that only stretch the coefficient range, and change nothing a solver could resolve anyway.
GATE_SNAP = 1e-3

def snap_gate(values):
    values = np.asarray(values, dtype=float)
    return np.where(values < GATE_SNAP, 0.0, np.where(values > 1.0 - GATE_SNAP, 1.0, values))


#How unstable the linearized dynamics are over the horizon: the largest |eigenvalue| of any A_k (above 1 means a
#mode that grows every step), and how much the product A_{N-1} ... A_0 can amplify a deviation across the whole
#horizon (its largest singular value). A large horizon gain makes the QP badly conditioned whatever its scaling.
def horizon_growth(A, label="A"):
    radius = max(np.abs(np.linalg.eigvals(matrix)).max() for matrix in A)
    product = np.eye(A[0].shape[0])
    for matrix in A:
        product = matrix @ product
    return f"{label} eig max {radius:.3f} | horizon gain {np.linalg.norm(product, 2):.1e}"


#State and input weights for the terminal cost's Riccati equation: the tracking tolerances on the state (history states
#get a token weight), and the commands' change weights on the input
def riccati_weights(input_weights):
    state_weights = np.concatenate([np.full(3, POSITION_WEIGHT), np.full(3, VELOCITY_WEIGHT),
                                    np.full(3, ROD_PITCH_WEIGHT), np.full(3, ANG_VEL_WEIGHT),
                                    np.full(6, 1e-6)])
    return np.diag(state_weights), np.diag(input_weights)


#Terminal cost factor L, with L^T L = TERMINAL_WEIGHT * P, so the terminal cost is ||L e||^2 (keeps the objective's
#Q matrix the identity). P is the LQR cost-to-go for the last step's linearization. None if the Riccati equation has
#no usable solution (an unstable mode the inputs can't reach, which can happen in contact): the step then runs
#without a terminal cost, and the event log says so.
def riccati_doubling(A, B, Q, R, iterations=60, tolerance=1e-10):
    #The discrete Riccati equation's solution P by the doubling algorithm: each iteration doubles the horizon the
    #cost-to-go covers, so it converges in ~10 iterations (several times faster than solve_discrete_are's QZ
    #decomposition here, and as accurate). None if it doesn't converge.
    G = B @ np.linalg.solve(R, B.T)
    H = Q.copy()
    identity = np.eye(len(A))
    for _ in range(iterations):
        W = identity + G @ H
        solved = np.linalg.solve(W, np.hstack([A, G]))
        A_over_W, G_over_W = solved[:, :len(A)], solved[:, len(A):]
        G = G + A @ G_over_W @ A.T
        H_next = H + A_over_W.T @ H @ A
        A = A @ A_over_W
        if not np.all(np.isfinite(H_next)):
            return None
        if np.abs(H_next - H).max() <= tolerance * max(1.0, np.abs(H_next).max()):
            return 0.5 * (H_next + H_next.T)
        H = H_next
    return None


def terminal_cost_factor(A_last, B_last, input_weights):
    Q, R = riccati_weights(input_weights)
    P = riccati_doubling(A_last, B_last, Q, R)
    if P is None:
        try:
            P = solve_discrete_are(A_last, B_last, Q, R)
        except (np.linalg.LinAlgError, ValueError) as error:
            log_event("terminal_cost_skipped", f"no Riccati solution ({error})")
            return None
    if not np.all(np.isfinite(P)):
        log_event("terminal_cost_skipped", "Riccati solution is not finite")
        return None
    eigenvalues, vectors = np.linalg.eigh(0.5 * (P + P.T))
    keep = eigenvalues > 1e-12 * eigenvalues.max()
    return np.sqrt(TERMINAL_WEIGHT * eigenvalues[keep])[:, None] * vectors[:, keep].T


#The error at step N for the terminal cost, as e = c + S dx_N in the 18-number error state:
#   position: COM against the pad reference moved to the COM with the nominal attitude (p_ref - R pad_offset)
#   velocity: COM against the pad reference velocity
#   attitude: against the nominal plan's attitude (no attitude reference exists), so only changes to it cost
#   angular velocity: against zero;   history: changes only (their weight is a token)
#In contact (sigma), the wall-normal position and velocity are dropped, like in the tracking costs.
def body_reference(n, pad_offset):
    #The COM -> pad vector (world frame) with the drone level and its rod (body x) pointing into the wall: the COM
    #reference is the pad reference minus this (BODY_TRACKING)
    into_wall = -np.asarray(n, dtype=float)
    yaw = np.arctan2(into_wall[1], into_wall[0])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.asarray(pad_offset, dtype=float)


def terminal_error(nominal_state, reference_trajectory, sigma, n, pad_offset, N):
    x = nominal_state[N]
    projection = np.eye(3) - sigma * np.outer(n, n)
    if BODY_TRACKING:
        com_reference = reference_trajectory["pad_position"][N] - body_reference(n, pad_offset)
    else:
        com_reference = reference_trajectory["pad_position"][N] - quat_to_rot_matrix_np(x[6:10]) @ np.asarray(pad_offset, dtype=float)

    S = np.eye(STATE_SIZE - 1)
    S[0:3, 0:3] = projection
    S[3:6, 3:6] = projection
    c = np.zeros(STATE_SIZE - 1)
    c[0:3] = projection @ (x[0:3] - com_reference)
    c[3:6] = projection @ (x[3:6] - reference_trajectory["pad_velocity"][N])
    c[9:12] = x[10:13]
    return S, c


def cross3(a, b):
    #np.cross for two 3-vectors, without np.cross's overhead (which is most of its cost on vectors this small)
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def cross_rows(a, b):
    #np.cross along the last axis of (m, 3) arrays (either can be a single 3-vector), same overhead saving
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def quat_to_rot_matrix_batch(q):
    #(m, 4) [w, x, y, z] quaternions -> (m, 3, 3) rotation matrices (the same formula as quat_to_rot_matrix_np)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], axis=-1).reshape(-1, 3, 3)


#Push along the wanted slide direction at the steps where the pad should move faster than the nominal plan has it.
#Wanted in-plane velocity = reference velocity + in-plane position error / CATCH_UP_TIME, so a pad left behind
#(or stuck after the reference stops) still gets pushed. Each step's weight is scaled by how far the planned speed
#along that direction falls short of the wanted speed: 1 when stuck, 0 at the wanted speed (no on/off switching).
#
#Two rows per push step, both from the applied wrench (rotor thrust and moments + gravity; no contact or aero), so
#they're linear in the deviations without the model:
#   force:  direction . F - target,          F = T b3 + m g,  target = PUSH_MARGIN * mu * F_n
#   swing:  axis . M_pad / lever,             M_pad = R tau_rotors + (COM - pad) x F,  axis = n x direction
#M_pad is the moment of the applied wrench about the pad. A sideways force at the body with M_pad != 0 mostly swings
#the body around the stuck pad (the rod is long and the yaw/pitch inertia small) instead of loading the pad; with
#M_pad = 0 about the axis the push would swing it around, the whole force goes into the pad. For a sideways push that
#axis is vertical (yaw), for an up/down push it's along the wall (pitch). Dividing by the lever makes it a force at the pad.
#Derivatives: thrusts T_i = k_f omega_i^2, so dT_i = 2 k_f omega_i domega_i; the attitude error rotates R by dtheta x,
#so for any term a . (R v) the attitude gradient is (R v) x a.
#Tilted rotors (the FA hexa): each rotor's thrust acts along its own axis (allocation rows 0-2) instead of body z, so
#F = R (axes T) + m g and the force row's gradients follow from that; the swing row is the same with the allocation's
#moment rows.
#params: k_f, mass, gravity, mu, mixer (quad), allocation, planar, pad_offset from the model.
def push_steps_and_targets(nominal_output, reference_trajectory, contact_sigma, n, params, N):
    #The steps that push: in contact, the reference wants the pad moving, and the plan has it moving slower. Returns
    #those steps (m,), the wanted slide direction (m, 3), the push's scale (m,) and the target force PUSH_MARGIN mu F_n (m,)
    in_plane = np.eye(3) - np.outer(n, n)
    outputs = np.asarray(nominal_output[:N], dtype=float)
    position_error = reference_trajectory["pad_position"][:N] - outputs[:, 3:6]
    wanted_velocity = (reference_trajectory["pad_velocity"][:N] + position_error / CATCH_UP_TIME) @ in_plane.T
    wanted_speed = np.linalg.norm(wanted_velocity, axis=1)
    steps = np.flatnonzero((np.asarray(contact_sigma[:N]) >= 0.5) & (wanted_speed >= SLIDE_MIN_SPEED))
    direction = wanted_velocity[steps] / wanted_speed[steps, None]
    scale = np.clip(1.0 - np.einsum("mi,mi->m", direction, outputs[steps, 6:9]) / wanted_speed[steps], 0.0, 1.0)
    keep = scale > 0.0
    steps, direction, scale = steps[keep], direction[keep], scale[keep]
    reference_force = np.asarray(reference_trajectory["normal_force"][:N])[steps]
    if PUSH_FORCE_REFERENCE_ONLY:
        normal_force = reference_force
    else:
        normal_force = np.maximum(outputs[steps, 0], 0.0)
        if PUSH_FORCE_FROM_REFERENCE:
            normal_force = np.maximum(normal_force, reference_force)
    return steps, direction, scale, PUSH_MARGIN * params["mu"] * normal_force


def stuck_push_arrays(nominal_state, nominal_input, nominal_output, reference_trajectory, contact_sigma, n, params, N):
    #All horizon steps at once. Returns the push steps (m,), and for each one the force and swing rows' attitude
    #gradients (m, 2, 3), input gradients (m, 2, M) and constants (m, 2), and the push's scale (m,)
    weight = np.array([0.0, 0.0, -params["mass"] * params["gravity"]])
    k_f, mixer = params["k_f"], np.asarray(params["mixer"], dtype=float)
    pad_offset = np.asarray(params["pad_offset"], dtype=float)            # COM -> pad center, body frame
    lever = np.linalg.norm(pad_offset)
    e3 = np.array([0.0, 0.0, 1.0])

    #Body-frame moment about the pad per unit of each rotor's thrust: the rotor moments about the COM (mixer rows
    #1-3), plus the thrust (along body z at the COM) taken about the pad: (COM - pad) x e3 = -pad_offset x e3.
    #Tilted rotors: the allocation's moment rows, plus each rotor's thrust axis taken about the pad.
    if params["planar"]:
        moment_per_thrust = mixer[1:4] - np.outer(cross3(pad_offset, e3), np.ones(4))
    else:
        force_axes = np.asarray(params["allocation"], dtype=float)[0:3]                      # (3, M), body frame
        moment_per_thrust = np.asarray(params["allocation"], dtype=float)[3:6] - cross_rows(pad_offset, force_axes.T).T

    steps, direction, scale, target = push_steps_and_targets(nominal_output, reference_trajectory, contact_sigma, n,
                                                             params, N)
    if len(steps) == 0:
        return steps, np.zeros((0, 2, 3)), np.zeros((0, 2, NUM_ROTORS)), np.zeros((0, 2)), scale

    R = quat_to_rot_matrix_batch(np.asarray(nominal_state, dtype=float)[steps, 6:10])
    b3 = R[:, :, 2]
    omega = np.asarray(nominal_input, dtype=float)[steps]
    thrusts = k_f * omega ** 2
    thrust_per_speed = 2 * k_f * omega

    #Force row: the applied force (thrust + gravity) along the slide direction, minus the target, and its gradients
    #(see applied_force_row)
    if params["planar"]:
        thrust = thrusts.sum(axis=1)
        force_theta = thrust[:, None] * cross_rows(b3, direction)
        force_u = np.einsum("mi,mi->m", direction, b3)[:, None] * thrust_per_speed
        force_constant = np.einsum("mi,mi->m", direction, thrust[:, None] * b3 + weight) - target
    else:
        rotor_force = np.einsum("mij,mj->mi", R, thrusts @ force_axes.T)                     # world frame
        force_theta = cross_rows(rotor_force, direction)
        force_u = np.einsum("mi,mij,jk->mk", direction, R, force_axes) * thrust_per_speed
        force_constant = np.einsum("mi,mi->m", direction, rotor_force + weight) - target

    #Swing row: moment about the pad, about the axis the push would swing the body around, as a force at the pad
    axis = cross_rows(n, direction)
    world_moment = np.einsum("mij,mj->mi", R, thrusts @ moment_per_thrust.T)    # rotor part + thrust part
    com_from_pad = -R @ pad_offset                                              # world frame
    swing_constant = (np.einsum("mi,mi->m", axis, world_moment)
                      + np.einsum("mi,mi->m", axis, cross_rows(com_from_pad, weight)))
    #attitude: the body-frame part rotates with R; gravity's part through com_from_pad = -R pad_offset
    swing_theta = cross_rows(world_moment, axis) + cross_rows(com_from_pad, cross_rows(weight, axis))
    swing_u = np.einsum("mi,mij,jk->mk", axis, R, moment_per_thrust) * thrust_per_speed

    return (steps, np.stack([force_theta, swing_theta / lever], axis=1), np.stack([force_u, swing_u / lever], axis=1),
            np.stack([force_constant, swing_constant / lever], axis=1), scale)

#The wall's in-plane axes: horizontal along the wall, and up the wall (same as the scenario generator and plots)
def wall_axes(wall_normal_vector):
    n = np.asarray(wall_normal_vector, dtype=float)
    along_wall = cross3(n, [0.0, 0.0, 1.0])
    along_wall = along_wall / np.linalg.norm(along_wall)
    return along_wall, cross3(along_wall, n)


#The applied force (thrust + gravity, no contact or aero) along a direction, and its gradients:
#   value = direction . (T b3 + m g),   d/d(omega) = (direction . b3) 2 k_f omega,   d/d(dtheta) = T (b3 x direction)
def applied_force_row(b3, omega, direction, params):
    thrust = params["k_f"] * np.sum(omega ** 2)
    weight = np.array([0.0, 0.0, -params["mass"] * params["gravity"]])
    return (thrust * cross3(b3, direction), (direction @ b3) * 2 * params["k_f"] * omega,
            direction @ (thrust * b3 + weight))


#Pull-off rows at the steps where the reference says no contact, the reference pad is moving away from the wall
#(a release, not an approach: during the approach the reference moves toward the wall or holds at the standoff, and
#pulling off there would delay the first touch), and the plan has the pad touching (gate >= 0.5):
#the applied force away from the wall, minus PULL_OFF_FORCE, scaled by the gate (so it fades as the pad leaves).
#Returns (k, g_theta (3,), g_u (M,), constant, scale) per step.
def release_steps(reference_trajectory, contact_gate, n, N):
    return [k for k in range(N) if reference_trajectory["contact_flag"][k] < 0.5
            and n @ reference_trajectory["pad_velocity"][k] > 0.0 and contact_gate[k] >= 0.5]


def pull_off_rows(nominal_state, nominal_input, reference_trajectory, contact_gate, n, params, N):
    rows = []
    for k in release_steps(reference_trajectory, contact_gate, n, N):
        R = quat_to_rot_matrix_np(nominal_state[k][6:10])
        g_theta, g_u, value = applied_force_row(R[:, 2], nominal_input[k], n, params)
        rows.append((k, g_theta, g_u, value - PULL_OFF_FORCE, contact_gate[k]))
    return rows


#---------------------------------- The QP ----------------------------------------
#The MPC problem for the whole horizon at once, written with arrays.
#
#Every cost and constraint row belongs to one horizon step k = 0..N and acts on that step's
#   xi_k = [dx_k (18), z_k (M), du_{k-1} (nu), du_k (nu)]      (quad: M = nu = 4; FA hexa: M = nu = 6)
#z is the motor lag state (motor_lag_rows), z_0 = 0; du_{k-1} is only there for the input change from one step to
#the next. The model's input is the effective rotor speed, whose change is d_omega_k = omega_u d_rotor_k + omega_z z_k,
#and the rotor commands' change comes from the inner loop: d_rotor_k = rotor_from_dx_k dx_k + rotor_from_du_k du_k.
#The outputs are y_k = y_nominal_k + C_k dx_k + D_k d_omega_k, so each step's outputs are a (13+M, STAGE_WIDTH) matrix
#acting on xi_k.
#
#The QP is written down once as these rows (StageRows), then handed to HPIPM, which solves it with a Riccati recursion
#one step at a time (its cost grows linearly with N, and unstable A_k don't hurt its conditioning). Its problem has
#the same size every MPC step (constraints that don't apply at a step are switched off, not removed), so it's set up
#once and each step only passes in the new numbers.

#Where each part of xi_k sits (set_sizes; these are the quad's)
DX, Z, PREVIOUS_DU, DU = slice(0, 18), slice(18, 22), slice(22, 26), slice(26, 30)
STAGE_WIDTH = 30
HPIPM_STATE_SIZE = 26


def set_sizes(num_rotors, command_size):
    #The QP's layout for a drone with num_rotors rotors and command_size commands (see xi_k above)
    global INPUT_SIZE, NUM_ROTORS, DX, Z, PREVIOUS_DU, DU, STAGE_WIDTH, HPIPM_STATE_SIZE
    M, nu = num_rotors, command_size
    INPUT_SIZE, NUM_ROTORS = nu, M
    DX, Z = slice(0, 18), slice(18, 18 + M)
    PREVIOUS_DU, DU = slice(18 + M, 18 + M + nu), slice(18 + M + nu, 18 + M + 2 * nu)
    STAGE_WIDTH = 18 + M + 2 * nu
    HPIPM_STATE_SIZE = 18 + M + nu


#The QP's rows. Every cost is sum(weight * (row @ xi_k + c)^2), and every constraint is lower <= row @ xi_k <= upper
#(+-inf for a side that doesn't apply). A constraint row that's inactive at this MPC step stays in (so the problem keeps
#the same size) but is ignored. A soft constraint (slack_weight > 0) gets one slack per row with an L1 cost of
#slack_weight per unit of violation.
class StageRows:
    def __init__(self):
        self.costs, self.constraints = [], {}

    def cost(self, steps, rows, c, weights):
        c = np.asarray(c, dtype=float).ravel()
        self.costs.append((np.asarray(steps).ravel(), rows.reshape(len(c), STAGE_WIDTH), c,
                           np.broadcast_to(weights, c.shape).astype(float)))

    def constraint(self, name, steps, rows, lower, upper, active=True, slack_weight=0.0):
        steps = np.asarray(steps).ravel()
        count = len(steps)
        self.constraints[name] = (steps, rows.reshape(count, STAGE_WIDTH),
                                  np.broadcast_to(lower, count).astype(float),
                                  np.broadcast_to(upper, count).astype(float),
                                  np.broadcast_to(active, count).astype(bool), slack_weight)

    def violation(self, name, xi):
        #Largest violation of an active constraint at a solution (the slack it needed), 0 if it holds
        steps, rows, lower, upper, active, _ = self.constraints[name]
        value = np.einsum("rc,rc->r", rows, xi[steps])
        return max(0.0, np.max(np.where(active, np.maximum(value - upper, lower - value), 0.0)))


def mpc_control_batched(A, B, C, D, nominal_state, nominal_input, nominal_output, input_vector_current,
                        reference_trajectory, hover_speeds, hover_command, wall_normal_vector, model_params,
                        motor_speed_squared, rotor_commands, command_jacobians):
    #One MPC update: the QP about the nominal plan, solved, and the new command sequence.
    #A, B, C, D: the model's linearization over the horizon (N steps; C has N+1), at the effective (lagged) rotor speeds
    #nominal_state (N+1, 19), nominal_output (N+1, 13+M): the nominal rollout of the shifted previous plan
    #nominal_input (N, nu): that plan's commands ([thrust, p, q, r] or [Fx, Fy, Fz, p, q, r]);
    #input_vector_current (nu,): the command applied now
    #reference_trajectory: the reference window (N+1 points, trajectory_generator.get_reference_window)
    #hover_speeds (M,): hover rotor speeds (scales the motor lag state);  hover_command (nu,): the command at hover
    #wall_normal_vector (3,)
    #model_params: dict(k_f, mass, gravity, mu, contact_radius, dt, mixer, allocation, planar, pad_offset) from the
    #model, for the push and pull-off, the approach speed, the contact gate and the motor lag (dt is the MPC step;
    #mixer: quad rotor thrusts -> thrust and moments; allocation: rotor thrusts -> body wrench (6, M); planar: whether
    #the rotors all push along body z; pad_offset: COM -> pad center, body frame)
    #motor_speed_squared (M,): the rotors' squared speeds right now
    #rotor_commands (N, M): the rotor speed commands the inner loop gives along the nominal rollout
    #command_jacobians: (from_state (N, M, 18), from_command (N, M, nu), unclipped (N, M)), the rotor commands'
    #derivatives (InnerLoop.speed_command_jacobians) and their values before the rotor limits. Linearized, the rotor
    #commands change by from_state dx + from_command du.
    #Returns the command sequence (N, nu) and the outputs the QP planned on, y_nom + C dx + D d_omega (N+1, 13+M); the
    #shifted previous plan and its nominal outputs if the solve fails.
    call_start = timer()
    last_timing.clear()

    #Converts any torch tensors to numpy
    nominal_state = [to_np(x) for x in nominal_state]
    nominal_output = [to_np(y) for y in nominal_output]
    nominal_input = to_np(nominal_input)
    hover_speeds = to_np(hover_speeds)
    input_vector_current = to_np(input_vector_current)
    N = len(nominal_input)

    #What to return when the solve doesn't work: the shifted previous plan, and its nominal outputs
    def fallback():
        last_timing["qp_total"] = timer() - call_start
        return nominal_input, np.array(nominal_output[:N + 1])

    #If the linearization produced NaN/inf anywhere, don't build the QP, fall back to the shifted plan
    arrays = dict(A=A, B=B, C=C, D=D, output=nominal_output, state=nominal_state)
    for name, matrices in arrays.items():
        arrays[name] = matrices = np.asarray(matrices, dtype=float)
        finite = np.isfinite(matrices).reshape(len(matrices), -1).all(axis=1)
        if not finite.all():
            log_event("nan_linearization", f"{name}[{int(np.argmin(finite))}] - using the shifted previous plan")
            return fallback()

    A, B, C, D = (clean_jacobians(arrays[name]) for name in "ABCD")

    build_start = timer()
    nu, ny = INPUT_SIZE, len(nominal_output[0])     # quad 4, 17; FA hexa 6, 19
    n = np.asarray(wall_normal_vector, dtype=float)
    dt = model_params["dt"]
    qp = StageRows()
    input_steps = np.arange(N)            # steps with an input
    later_steps = np.arange(1, N + 1)     # steps with a state that can change (dx_0 = 0)

    def one_hot_rows(part, values):
        #Rows with the given values in one part of xi and zeros elsewhere
        rows = np.zeros(values.shape[:-1] + (STAGE_WIDTH,))
        rows[..., part] = values
        return rows


    # ---------------- Linear model ----------------

    #Motor lag: the model's input is the effective rotor speed, d_omega = omega_u d_rotor + omega_z z (motor_lag_rows).
    #Every place the model's input enters (B, D, and the push) acts on d_omega. lag_scale (2 x hover speed) keeps z in
    #rad/s.
    lag_scale = 2.0 * np.maximum(hover_speeds, 1.0)
    nominal_rotor = np.asarray(rotor_commands, dtype=float)[:N]
    effective_input, omega_from_u, omega_from_z, z_from_u = motor_lag_rows(nominal_rotor, motor_speed_squared, dt, lag_scale)
    lag_end, _ = motor_lag_factors(dt)

    #The rotor commands' change through the inner loop: d_rotor = rotor_from_dx dx + rotor_from_du du
    rotor_from_dx, rotor_from_du, unclipped_rotor = (np.asarray(M, dtype=float)[:N] for M in command_jacobians)

    def through_rotors(steps, g):
        #Rows on xi_k for g (m, M) d_omega_k: the effective speeds' change, d_omega = omega_u d_rotor + omega_z z
        g_rotor = g * omega_from_u[steps]
        rows = np.zeros(g.shape[:-1] + (STAGE_WIDTH,))
        rows[..., Z] = g * omega_from_z[steps]
        rows[..., DX] = np.einsum("...r,...rx->...x", g_rotor, rotor_from_dx[steps])
        rows[..., DU] = np.einsum("...r,...ru->...u", g_rotor, rotor_from_du[steps])
        return rows

    #Outputs at every step as rows on xi_k (the last step has no input, so no D part)
    outputs = np.zeros((N + 1, ny, STAGE_WIDTH))
    outputs[:N] = through_rotors(input_steps[:, None], np.array(D[:N]))
    outputs[:, :, DX] += np.array(C[:N + 1])
    y_nominal = np.array(nominal_output[:N + 1])                                  # (N+1, 13+M)

    #Contact gate at every step, from the nominal pad distance (output 12), times the contact flag
    gate_center = model_params["contact_radius"] + CONTACT_GATE_MARGIN
    contact_gate = snap_gate(expit((gate_center - y_nominal[:, 12]) / CONTACT_GATE_TAU))    #expit: 1/(1+exp(-x))
    contact_sigma = reference_trajectory["contact_flag"][:N + 1] * contact_gate

    #Input bounds: the thrust the rotors can make, the rate limit, and the trust region (the rotors' own limits are
    #constraints below). Tilted rotors: a loose box of all the rotors' thrust on each force axis; what the rotors can
    #really make is the rotor constraint's job.
    k_f = model_params["k_f"]
    rates = np.full(3, RATE_LIMIT)
    if nu == 4:
        command_min = np.concatenate([[NUM_ROTORS * k_f * MOTOR_MIN ** 2], -rates])
        command_max = np.concatenate([[NUM_ROTORS * k_f * MOTOR_MAX ** 2], rates])
    else:
        force_box = np.full(3, NUM_ROTORS * k_f * MOTOR_MAX ** 2)
        command_min, command_max = np.concatenate([-force_box, -rates]), np.concatenate([force_box, rates])
    du_lower = np.maximum(command_min - nominal_input[:N], -COMMAND_TRUST_REGION)      # (N, nu)
    du_upper = np.minimum(command_max - nominal_input[:N], COMMAND_TRUST_REGION)


    # ---------------- Input costs and constraints (k = 0..N-1) ----------------

    #Input cost: the commands away from hover, per input
    identity_rows = one_hot_rows(DU, np.tile(np.eye(nu), (N, 1)))
    qp.cost(np.repeat(input_steps, nu), identity_rows, (nominal_input[:N] - hover_command).ravel(),
            np.tile(1.0 / COMMAND_TOLERANCE ** 2, N))

    #Proximal cost: change from the nominal plan (du itself)
    if PROXIMAL_FRACTION > 0:
        qp.cost(np.repeat(input_steps, nu), identity_rows, np.zeros(N * nu),
                np.tile(1.0 / (PROXIMAL_FRACTION * COMMAND_TRUST_REGION) ** 2, N))

    #Input change from one step to the next (step 0 is compared with the input applied right now), as a cost and,
    #within the change limit, a hard constraint
    change_rows = identity_rows.copy()
    change_rows[nu:, PREVIOUS_DU] = -np.tile(np.eye(nu), (N - 1, 1))
    previous_nominal_input = np.vstack([input_vector_current, nominal_input[:N - 1]])
    nominal_change = (nominal_input[:N] - previous_nominal_input).ravel()
    change_weight, change_limit = 1.0 / (COMMAND_CHANGE_TOLERANCE * dt) ** 2, COMMAND_CHANGE_LIMIT * dt
    qp.cost(np.repeat(input_steps, nu), change_rows, nominal_change, np.tile(change_weight, N))
    change_limit = np.tile(change_limit, N)
    qp.constraint("input_change", np.repeat(input_steps, nu), change_rows,
                  -change_limit - nominal_change, change_limit - nominal_change)

    #The rotor commands the inner loop will give stay within the rotors' limits (soft). On the commands before the
    #limits, so a plan that would saturate a rotor is seen as one (the inner loop's limiting is a backstop)
    rotor_rows = np.zeros((N, NUM_ROTORS, STAGE_WIDTH))
    rotor_rows[:, :, DX] = rotor_from_dx
    rotor_rows[:, :, DU] = rotor_from_du
    qp.constraint("rotor_commands", np.repeat(input_steps, NUM_ROTORS), rotor_rows.reshape(N * NUM_ROTORS, STAGE_WIDTH),
                  (MOTOR_MIN - unclipped_rotor).ravel(), (MOTOR_MAX - unclipped_rotor).ravel(),
                  slack_weight=SLACK_WEIGHT_ROTOR)

    #Normal force error whenever the pad is at the wall, over the whole trajectory (the reference
    #force is 0 outside the contact phase, so touching the wall when it shouldn't costs the same everywhere)
    qp.cost(input_steps, outputs[:N, 0], y_nominal[:N, 0] - reference_trajectory["normal_force"][:N],
            NORMAL_FORCE_WEIGHT * contact_gate[:N])

    #Push to break the pad loose, at the steps where the pad should move faster than the plan has it moving,
    #and pull the pad off the wall where the reference releases but the plan has it touching. Both act on the
    #attitude (dx 6:9) and the effective rotor speeds.
    def wrench_rows(steps, g_theta, g_u):
        rows = through_rotors(steps, g_u)
        rows[:, 6:9] += g_theta
        return rows

    if not model_params["planar"]:
        #Fully actuated: the force row is on the commanded body force: its world-frame part along the slide direction,
        #plus gravity's, minus the target, with no attitude terms (the quad's force row, through the attitude, made the
        #hexa's plans jump when a slide began)
        push_steps, direction, push_scale, target = push_steps_and_targets(nominal_output, reference_trajectory,
                                                                           contact_sigma, n, model_params, N)
        if len(push_steps):
            R = quat_to_rot_matrix_batch(np.asarray(nominal_state, dtype=float)[push_steps, 6:10])
            along = np.einsum("mi,mij->mj", direction, R)                    # body-frame force -> along the slide
            gravity = -model_params["mass"] * model_params["gravity"] * direction[:, 2]
            rows = np.zeros((len(push_steps), STAGE_WIDTH))
            rows[:, DU.start:DU.start + 3] = along
            constants = np.einsum("mj,mj->m", along, nominal_input[push_steps, 0:3]) + gravity - target
            qp.cost(push_steps, rows, constants, PUSH_WEIGHT * push_scale)
            print(f"  push active at {len(push_steps)} of {N} steps (mean scale {push_scale.mean():.2f})")

            #Swing row, as the quad's: the applied wrench's moment about the pad, about the axis the push would swing
            #the body around, toward 0. It acts through the rotors and attitude, so a sideways push comes with the yaw
            #torque (an up/down push, the pitch torque) that sends the force into the pad instead of swinging the rod
            if SWING_WEIGHT > 0:
                swing_steps, swing_theta, swing_u, swing_constants, swing_scale = stuck_push_arrays(
                    nominal_state, effective_input, nominal_output, reference_trajectory, contact_sigma, n,
                    model_params, N)
                qp.cost(swing_steps, wrench_rows(swing_steps, swing_theta[:, 1], swing_u[:, 1]), swing_constants[:, 1],
                        SWING_WEIGHT * swing_scale)
        push_steps = []
    else:
        push_steps, push_theta, push_u, push_constants, push_scale = stuck_push_arrays(
            nominal_state, effective_input, nominal_output, reference_trajectory, contact_sigma, n, model_params, N)
    if len(push_steps):
        #Two rows per push step: force, swing
        steps = np.repeat(push_steps, 2)
        qp.cost(steps, wrench_rows(steps, push_theta.reshape(-1, 3), push_u.reshape(-1, NUM_ROTORS)), push_constants.ravel(),
                np.tile([PUSH_WEIGHT, SWING_WEIGHT], len(push_steps)) * np.repeat(push_scale, 2))
        print(f"  push active at {len(push_steps)} of {N} steps (mean scale {push_scale.mean():.2f})")

    if not model_params["planar"]:
        #Fully actuated: like the push, one row on the commanded body force, its part away from the wall (plus
        #gravity's) minus PULL_OFF_FORCE, with no attitude terms
        pull_steps = np.array(release_steps(reference_trajectory, contact_gate, n, N), dtype=int)
        if len(pull_steps):
            R = quat_to_rot_matrix_batch(np.asarray(nominal_state, dtype=float)[pull_steps, 6:10])
            away = np.einsum("i,mij->mj", n, R)                               # body-frame force -> away from the wall
            rows = np.zeros((len(pull_steps), STAGE_WIDTH))
            rows[:, DU.start:DU.start + 3] = away
            constants = (np.einsum("mj,mj->m", away, nominal_input[pull_steps, 0:3])
                         - model_params["mass"] * model_params["gravity"] * n[2] - PULL_OFF_FORCE)
            qp.cost(pull_steps, rows, constants, PUSH_WEIGHT * contact_gate[pull_steps])
            print(f"  pull-off active at {len(pull_steps)} of {N} steps")
        pull_rows = []
    else:
        pull_rows = pull_off_rows(nominal_state, effective_input, reference_trajectory, contact_gate, n, model_params, N)
    if pull_rows:
        steps = np.array([row[0] for row in pull_rows])
        qp.cost(steps, wrench_rows(steps, np.array([row[1] for row in pull_rows]), np.array([row[2] for row in pull_rows])),
                np.array([row[3] for row in pull_rows]), PUSH_WEIGHT * np.array([row[4] for row in pull_rows]))
        print(f"  pull-off active at {len(pull_rows)} of {N} steps")


    # ---------------- State and output costs (k = 1..N) ----------------

    #Position and velocity errors, projected into the wall plane during contact (removes the normal direction): of the
    #pad (outputs 3:9), or with BODY_TRACKING of the COM (states, dx 0:6) against the pad reference moved to the COM
    projection = np.eye(3) - contact_sigma[later_steps, None, None] * np.outer(n, n)          # (N, 3, 3)
    if BODY_TRACKING:
        rows = one_hot_rows(DX, np.tile(np.eye(18)[0:6], (N, 1, 1)))                           # (N, 6, stage)
        tracked = np.array([nominal_state[k][0:6] for k in later_steps])
        offsets = (body_reference(n, model_params["pad_offset"]), np.zeros(3))
    else:
        rows = outputs[later_steps, 3:9]
        tracked = y_nominal[later_steps, 3:9]
        offsets = (np.zeros(3), np.zeros(3))
    for part, reference_key, weight, offset in [(slice(0, 3), "pad_position", POSITION_WEIGHT, offsets[0]),
                                                (slice(3, 6), "pad_velocity", VELOCITY_WEIGHT, offsets[1])]:
        error = tracked[:, part] - (reference_trajectory[reference_key][1:N + 1] - offset)
        qp.cost(np.repeat(later_steps, 3), projection @ rows[:, part], np.einsum("kij,kj->ki", projection, error), weight)

    #Velocity into or out of the wall while the reference is in contact
    in_contact = np.asarray(reference_trajectory["contact_flag"][1:N + 1]) > 0.5
    if CONTACT_NORMAL_VELOCITY_WEIGHT > 0 and in_contact.any():
        normal_error = (tracked[in_contact, 3:6] - reference_trajectory["pad_velocity"][1:N + 1][in_contact]) @ n
        qp.cost(later_steps[in_contact], np.einsum("j,kjs->ks", n, rows[in_contact, 3:6]), normal_error,
                CONTACT_NORMAL_VELOCITY_WEIGHT)

    #Rod orientation error: the rod direction's components along the wall (yaw) and up the wall (pitch),
    #both zero when the rod points straight into the wall
    rod_axes = np.vstack(wall_axes(n))                                                            # (2, 3)
    qp.cost(np.repeat(later_steps, 2), rod_axes @ outputs[later_steps, 9:12], y_nominal[later_steps, 9:12] @ rod_axes.T,
            np.tile([ROD_YAW_WEIGHT, ROD_PITCH_WEIGHT], N))

    #Roll and pitch against level (FA drones; 0 = off)
    if ATTITUDE_WEIGHT > 0:
        qp.cost(np.repeat(later_steps, 2), outputs[later_steps, 1:3], y_nominal[later_steps, 1:3], ATTITUDE_WEIGHT)

    #Angular velocity (state entries 10:13, error-state entries 9:12)
    angular_velocity_rows = np.zeros((N, 3, STAGE_WIDTH))
    angular_velocity_rows[:, :, 9:12] = np.eye(3)
    qp.cost(np.repeat(later_steps, 3), angular_velocity_rows,
            np.array([nominal_state[k][10:13] for k in later_steps]), ANG_VEL_WEIGHT)

    #Terminal cost on the error at step N (see TERMINAL_WEIGHT), with the inner loop's feedback part of the last step's
    #dynamics (the motor lag left out: in steady state the rotors run at their commands)
    if TERMINAL_WEIGHT > 0:
        A_last = A[N - 1] + B[N - 1] @ rotor_from_dx[N - 1]
        B_last = B[N - 1] @ rotor_from_du[N - 1]
        L = terminal_cost_factor(A_last, B_last, change_weight)
        if L is not None:
            S, c = terminal_error(nominal_state, reference_trajectory, contact_sigma[N], n, model_params["pad_offset"], N)
            qp.cost(np.full(len(L), N), one_hot_rows(DX, L @ S), L @ c, 1.0)


    # ---------------- Output constraints (k = 1..N) ----------------

    #Pad within CONTACT_MAX_DIST of the wall, only at steps where the gate says contact (soft)
    qp.constraint("contact_distance", later_steps, outputs[later_steps, 12], -np.inf,
                  CONTACT_MAX_DIST - y_nominal[later_steps, 12], active=contact_sigma[later_steps] >= 0.5,
                  slack_weight=SLACK_WEIGHT_CONTACT_DISTANCE)

    #Rotors at least ROTOR_MIN_DIST from the wall (hard)
    qp.constraint("rotor_distance", np.repeat(later_steps, NUM_ROTORS), outputs[later_steps, 13:],
                  (ROTOR_MIN_DIST - y_nominal[later_steps, 13:]).ravel(), np.inf)

    #Approach speed limit: speed into the wall - gap / APPROACH_TIME <= TOUCH_SPEED, where
    #speed into the wall = -n . pad velocity (outputs 6:9) and gap = pad distance (output 12) - contact sphere radius
    #Only at steps where the planned pad isn't touching (contact gate < 0.5) (soft)
    approach_rows = -n @ outputs[later_steps, 6:9] - outputs[later_steps, 12] / APPROACH_TIME
    approach_nominal = (-y_nominal[later_steps, 6:9] @ n
                        - (y_nominal[later_steps, 12] - model_params["contact_radius"]) / APPROACH_TIME)
    qp.constraint("approach", later_steps, approach_rows, -np.inf, TOUCH_SPEED - approach_nominal,
                  active=contact_gate[later_steps] < 0.5, slack_weight=SLACK_WEIGHT_APPROACH)

    #Roll and pitch limits (hard)
    limits = np.array([ROLL_LIM, PITCH_LIM])
    qp.constraint("tilt", np.repeat(later_steps, 2), outputs[later_steps, 1:3],
                  (-limits - y_nominal[later_steps, 1:3]).ravel(), (limits - y_nominal[later_steps, 1:3]).ravel())


    # ---------------- Solve ----------------

    dynamics = (A[:N], B[:N], omega_from_u, omega_from_z, z_from_u, lag_end, rotor_from_dx, rotor_from_du)
    last_timing["qp_rows"] = timer() - build_start
    xi = solve_hpipm(qp, N, dynamics, du_lower, du_upper, COMMAND_TOLERANCE)
    print(f"  QP rows: {last_timing['qp_rows']:.3f} s | setup: {last_timing['qp_setup']:.3f} s | "
          f"solve: {last_timing['qp_solve']:.3f} s ({last_timing['qp_iterations']} iterations)")
    if xi is None:
        return fallback()

    slack_maxes = [qp.violation("contact_distance", xi), qp.violation("approach", xi)]
    print(f"  max slack: contact {1000 * slack_maxes[0]:.2f} mm, approach {100 * slack_maxes[1]:.1f} cm/s")

    #Optimized command sequence = nominal + deviation
    du = xi[:N, DU]
    input_sequence = du + nominal_input[:N]
    log_solution(slack_maxes, unclipped_rotor[0] + rotor_from_du[0] @ du[0], du[0], COMMAND_TRUST_REGION)
    #The outputs the QP planned on with those commands
    planned_outputs = y_nominal + np.einsum("kyc,kc->ky", outputs, xi)
    last_timing["qp_total"] = timer() - call_start
    return input_sequence, planned_outputs


#---------------------------------- HPIPM ----------------------------------------
#HPIPM's state at step k is the first HPIPM_STATE_SIZE entries of xi_k, [dx_k, z_k, du_{k-1}] (the last input is carried as a state
#so the input change only involves one step), and its input is du_k. Step 0's state is known (all zeros: no deviation
#yet, the motors' speeds now are known, the input now is known), so it's eliminated and step 0 only has the input.
#HPIPM's stopping tolerances are absolute, so the inputs (and previous inputs) are divided by COMMAND_TOLERANCE and the
#motor lag state (rad/s) by HPIPM_LAG_SCALE inside HPIPM, which keeps the curvatures it sees in a range it can resolve.
HPIPM_LAG_SCALE = 100.0

#HPIPM's problem, solution and solver objects, kept between MPC steps. They only depend on the problem's size (the
#horizon, and how many constraints and slacks each step has, which doesn't change from one MPC step to the next), so
#they're made on the first step and each step after only passes in the new numbers.
hpipm_objects = {}

#How HPIPM solves:
#   HPIPM_MODE: "robust", "balance", "speed" or "speed_abs", HPIPM's presets for its interior point method (robust is
#     the most careful about ill-conditioned steps; speed takes cheaper ones)
#   HPIPM_PARTIAL_CONDENSING: 0 for off, or the number of blocks to condense the horizon into (e.g. 5: 20 steps become
#     5 blocks of 4). Each block's inputs are stacked and its states eliminated, so the solver runs a shorter
#     recursion on bigger matrices, which suits the blocked linear algebra better. Same QP, same solution
#   HPIPM_WARM_START: start each solve from the last one's solution (inputs, states and multipliers). The QP is in
#     deviations from the shifted previous plan, so the last solution is close; mostly the multipliers carry over
#Whatever these are, a solve that fails is retried once from a cold start in robust mode before giving up.
HPIPM_MODE = "speed"
HPIPM_PARTIAL_CONDENSING = 5
HPIPM_WARM_START = True
HPIPM_MODES = dict(speed_abs=0, speed=1, balance=2, robust=3)


class HpipmCalls:
    #Passes numbers into an HPIPM problem, and reads its solution, through HPIPM's C functions directly (the Python
    #wrapper's set()/get() do several conversions and checks per call, and there would be ~400 calls per MPC step)
    def __init__(self, problem, solution):
        library = CDLL("libhpipm.so")
        self.get_functions = dict(x=library.d_ocp_qp_sol_get_x, u=library.d_ocp_qp_sol_get_u)
        for function in self.get_functions.values():
            function.argtypes = [c_int, c_void_p, c_void_p]
        self.set_all_function = library.d_ocp_qp_set_all_rowmaj
        self.set_all_function.argtypes = [c_void_p] * 27
        self.lg_mask_function, self.ug_mask_function = library.d_ocp_qp_set_lg_mask, library.d_ocp_qp_set_ug_mask
        for function in (self.lg_mask_function, self.ug_mask_function):
            function.argtypes = [c_int, c_void_p, c_void_p]
        self.problem, self.solution = problem.qp_struct, solution.qp_sol_struct

    def get(self, field, k, size):
        value = np.empty(size)
        self.get_functions[field](k, self.solution, value.ctypes.data)
        return value

    def set_all(self, A, B, lbu, ubu, Q, S, R, q, r, C, D, lg, ug, lg_mask, ug_mask, zl, constraint_counts,
                soft_counts):
        #Every step's numbers in one call (d_ocp_qp_set_all_rowmaj) instead of ~400 set() calls, plus the constraint
        #masks, which it doesn't cover. Each field is one array with the steps stacked (row-major), and HPIPM gets a
        #pointer to each step's part. A, B, lbu, ubu: steps 0..N-1; Q, S, R, q, r: steps 0..N; C, D, lg, ug and the
        #masks: all constraint rows in step order (constraint_counts per step); zl: the soft rows' weights
        #(soft_counts per step). Parts a step doesn't have (no state at step 0, no input at step N) aren't read
        N = len(A)
        steps = N + 1
        ns, nu = Q.shape[1], R.shape[1]
        rows, softs = np.asarray(constraint_counts), np.asarray(soft_counts)
        kept = []    #every array HPIPM reads from has to stay alive until the call

        def per_step(array, sizes):
            #Pointers to each step's part of a stacked array. sizes: each step's number of entries
            array = np.ascontiguousarray(array, dtype=np.float64)
            offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.uint64)
            pointers = np.uint64(array.ctypes.data) + np.uint64(8) * offsets
            kept.extend([array, pointers])
            return pointers

        def same(array):
            #A pointer to the same array for every step
            pointers = np.full(steps, array.ctypes.data, dtype=np.uint64)
            kept.extend([array, pointers])
            return pointers

        zeros = np.zeros(max(ns, softs.max(initial=0)))
        no_bounds = np.zeros(1, dtype=np.int32)
        inputs = np.arange(nu, dtype=np.int32)
        fields = [per_step(A, np.full(N, ns * ns)), per_step(B, np.full(N, ns * nu)), same(zeros),
                  per_step(Q, np.full(steps, ns * ns)), per_step(S, np.full(steps, nu * ns)),
                  per_step(R, np.full(steps, nu * nu)), per_step(q, np.full(steps, ns)), per_step(r, np.full(steps, nu)),
                  same(no_bounds), same(zeros), same(zeros),                     #no state bounds
                  same(inputs), per_step(lbu, np.full(N, nu)), per_step(ubu, np.full(N, nu)),
                  per_step(C, rows * ns), per_step(D, rows * nu), per_step(lg, rows), per_step(ug, rows),
                  same(zeros), same(zeros), per_step(zl, softs), per_step(zl, softs)]
        #idxs and idxs_rev: None keeps the soft rows set up in hpipm_setup; then the slacks' lower bounds (zero)
        self.set_all_function(*[pointers.ctypes.data for pointers in fields], None, None,
                              same(zeros).ctypes.data, same(zeros).ctypes.data, self.problem)

        lg_mask_pointers, ug_mask_pointers = per_step(lg_mask, rows), per_step(ug_mask, rows)
        for k in np.flatnonzero(rows):
            self.lg_mask_function(int(k), int(lg_mask_pointers[k]), self.problem)
            self.ug_mask_function(int(k), int(ug_mask_pointers[k]), self.problem)


class HpipmSolver:
    #HPIPM's interior point solver, called through its C functions so the mode, partial condensing and warm start
    #can be set (the Python wrapper has no partial condensing). problem/solution: the full horizon's QP and solution
    def __init__(self, dim, problem, solution, N):
        self.library = library = CDLL("libhpipm.so")
        for name in ["d_ocp_qp_dim_strsize", "d_ocp_qp_dim_memsize", "d_ocp_qp_strsize", "d_ocp_qp_memsize",
                     "d_ocp_qp_sol_strsize", "d_ocp_qp_sol_memsize", "d_ocp_qp_ipm_arg_strsize",
                     "d_ocp_qp_ipm_arg_memsize", "d_ocp_qp_ipm_ws_strsize", "d_ocp_qp_ipm_ws_memsize",
                     "d_part_cond_qp_arg_memsize", "d_part_cond_qp_ws_memsize"]:
            getattr(library, name).restype = c_size_t
        self.buffers = []    #keeps HPIPM's memory alive
        self.problem, self.solution = problem.qp_struct, solution.qp_sol_struct
        self.blocks = HPIPM_PARTIAL_CONDENSING if 0 < HPIPM_PARTIAL_CONDENSING < N else 0

        if self.blocks:
            blocks = self.blocks
            self.block_size = (c_int * (blocks + 1))()
            library.d_part_cond_qp_compute_block_size(N, blocks, self.block_size)
            solve_dim = self.allocate(library.d_ocp_qp_dim_strsize())
            library.d_ocp_qp_dim_create(blocks, solve_dim, self.allocate(library.d_ocp_qp_dim_memsize(blocks)))
            library.d_part_cond_qp_compute_dim(dim.dim_struct, self.block_size, solve_dim)
            self.condense_arg = self.allocate(64)
            library.d_part_cond_qp_arg_create(blocks, self.condense_arg,
                                              self.allocate(library.d_part_cond_qp_arg_memsize(blocks)))
            library.d_part_cond_qp_arg_set_default(self.condense_arg)
            self.condense_ws = self.allocate(64)
            size = library.d_part_cond_qp_ws_memsize(dim.dim_struct, self.block_size, solve_dim, self.condense_arg)
            library.d_part_cond_qp_ws_create(dim.dim_struct, self.block_size, solve_dim, self.condense_arg,
                                             self.condense_ws, self.allocate(size))
            self.solve_problem = self.allocate(library.d_ocp_qp_strsize())
            library.d_ocp_qp_create(solve_dim, self.solve_problem, self.allocate(library.d_ocp_qp_memsize(solve_dim)))
            self.solve_solution = self.allocate(library.d_ocp_qp_sol_strsize())
            library.d_ocp_qp_sol_create(solve_dim, self.solve_solution,
                                        self.allocate(library.d_ocp_qp_sol_memsize(solve_dim)))
        else:
            solve_dim, self.solve_problem, self.solve_solution = dim.dim_struct, self.problem, self.solution

        #The chosen settings, and the cold robust start the retry uses
        self.main = self.ipm(solve_dim, HPIPM_MODE, 2 if HPIPM_WARM_START else 0)
        self.fallback = self.ipm(solve_dim, "robust", 0)
        self.has_solution = False

    def allocate(self, size):
        buffer = create_string_buffer(size)
        self.buffers.append(buffer)
        return cast(buffer, c_void_p)

    def ipm(self, solve_dim, mode, warm_start):
        library = self.library
        arg = self.allocate(library.d_ocp_qp_ipm_arg_strsize())
        library.d_ocp_qp_ipm_arg_create(solve_dim, arg, self.allocate(library.d_ocp_qp_ipm_arg_memsize(solve_dim)))
        library.d_ocp_qp_ipm_arg_set_default(HPIPM_MODES[mode], arg)
        settings = dict(iter_max=c_int(100), warm_start=c_int(warm_start))
        settings.update({name: c_double(1e-6) for name in ["tol_stat", "tol_eq", "tol_ineq", "tol_comp"]})
        for name, value in settings.items():
            library.d_ocp_qp_ipm_arg_set(c_char_p(name.encode()), byref(value), arg)
        workspace = self.allocate(library.d_ocp_qp_ipm_ws_strsize())
        library.d_ocp_qp_ipm_ws_create(solve_dim, arg, workspace,
                                       self.allocate(library.d_ocp_qp_ipm_ws_memsize(solve_dim, arg)))
        return arg, workspace

    def run(self, arg, workspace):
        self.library.d_ocp_qp_ipm_solve(self.solve_problem, self.solve_solution, arg, workspace)
        status, iterations = c_int(), c_int()
        self.library.d_ocp_qp_ipm_get_status(workspace, byref(status))
        self.library.d_ocp_qp_ipm_get_iter(workspace, byref(iterations))
        return status.value, iterations.value

    def solve(self):
        #Returns HPIPM's status (0: solved, 1: hit the iteration limit, 2: step too small, 3: NaN) and its iterations
        #(both tries' if it retried)
        if self.blocks:
            self.library.d_part_cond_qp_cond(self.problem, self.solve_problem, self.condense_arg, self.condense_ws)
        #A warm start needs a previous solution: the first solve, and the one after a failure, start cold
        first_try = self.main if self.has_solution or not HPIPM_WARM_START else self.fallback
        status, iterations = self.run(*first_try)
        self.workspace = first_try[1]
        if status >= 2 and first_try is not self.fallback:
            log_event("solve_retry", f"hpipm status {status} ({HPIPM_MODE}, warm start {HPIPM_WARM_START}) - "
                                     f"retrying from a cold start in robust mode")
            status, retry_iterations = self.run(*self.fallback)
            iterations += retry_iterations
            self.workspace = self.fallback[1]
        self.has_solution = status < 2
        if self.blocks and status < 2:
            self.library.d_part_cond_qp_expand_sol(self.problem, self.solve_solution, self.solution,
                                                   self.condense_arg, self.condense_ws)
        return status, iterations

    def residual(self, name):
        value = c_double()
        getattr(self.library, f"d_ocp_qp_ipm_get_max_res_{name}")(self.workspace, byref(value))
        return value.value


def hpipm_setup(N, constraint_counts, soft_rows):
    key = (N, tuple(constraint_counts), tuple(tuple(rows) for rows in soft_rows), HPIPM_MODE, HPIPM_PARTIAL_CONDENSING,
           HPIPM_WARM_START)
    if key in hpipm_objects:
        return hpipm_objects[key]
    if hpipm_ocp_qp_dim is None:
        raise ImportError("the MPC needs hpipm_python (see install_hpipm.sh)")
    try:
        dim = hpipm_ocp_qp_dim(N)
    except OSError as error:
        raise OSError(f"{error} - HPIPM's and BLASFEO's lib folders have to be on LD_LIBRARY_PATH before Python "
                      "starts (the export line install_hpipm.sh printed)") from None

    #No state at step 0, no input at step N
    nu = INPUT_SIZE
    dim.set("nx", HPIPM_STATE_SIZE, 1, N)
    dim.set("nu", nu, 0, N - 1)
    dim.set("nbu", nu, 0, N - 1)
    for k in range(N + 1):
        dim.set("ng", constraint_counts[k], k)
        dim.set("ns", len(soft_rows[k]), k)
    problem = hpipm_ocp_qp(dim)

    #The parts that never change: which inputs are bounded (all), no constant term in the dynamics, and which
    #constraints are soft (slacks index the input bounds first, then the general constraints)
    for k in range(N):
        problem.set("idxbu", np.arange(nu), k)
        problem.set("b", np.zeros(HPIPM_STATE_SIZE), k)
    for k in range(N + 1):
        if len(soft_rows[k]):
            problem.set("idxs", (nu if k < N else 0) + np.asarray(soft_rows[k]), k)
            problem.set("Zl", np.zeros(len(soft_rows[k])), k)
            problem.set("Zu", np.zeros(len(soft_rows[k])), k)

    hpipm_objects.clear()
    solution = hpipm_ocp_qp_sol(dim)
    hpipm_objects[key] = (HpipmCalls(problem, solution), HpipmSolver(dim, problem, solution, N), problem, solution)
    return hpipm_objects[key]


def by_step(steps, N):
    #Row indices of each step 0..N, keeping the rows' order within a step
    order = np.argsort(steps, kind="stable")
    boundaries = np.searchsorted(steps[order], np.arange(N + 2))
    return [order[boundaries[k]:boundaries[k + 1]] for k in range(N + 1)]


#Returns each step's xi_k, or None if the solve failed
def solve_hpipm(qp, N, dynamics, du_lower, du_upper, input_scale):
    #dynamics: (A, B, omega_from_u, omega_from_z, z_from_u, lag_end, rotor_from_dx, rotor_from_du), see
    #mpc_control_batched; input_scale (nu,): what the inputs (and the previous inputs) are divided by inside HPIPM
    setup_start = timer()
    A, B, omega_from_u, omega_from_z, z_from_u, lag_end, rotor_from_dx, rotor_from_du = dynamics
    nu, ns = INPUT_SIZE, HPIPM_STATE_SIZE
    column_scale = np.concatenate([np.ones(18), np.full(NUM_ROTORS, HPIPM_LAG_SCALE), input_scale, input_scale])
    state_scale = column_scale[:ns]

    #All cost rows and all constraint rows, in HPIPM's scaled coordinates, grouped by step
    cost_steps = np.concatenate([group[0] for group in qp.costs])
    cost_rows = np.vstack([group[1] for group in qp.costs]) * column_scale
    cost_constants = np.concatenate([group[2] for group in qp.costs])
    weighted_rows = cost_rows * np.concatenate([group[3] for group in qp.costs])[:, None]
    cost_by_step = by_step(cost_steps, N)

    groups = list(qp.constraints.values())
    constraint_steps = np.concatenate([group[0] for group in groups])
    constraint_rows = np.vstack([group[1] for group in groups]) * column_scale
    lower = np.concatenate([group[2] for group in groups])
    upper = np.concatenate([group[3] for group in groups])
    active = np.concatenate([group[4] for group in groups])
    slack_weight = np.concatenate([np.full(len(group[0]), group[5]) for group in groups])
    constraint_by_step = by_step(constraint_steps, N)
    soft_rows = [np.flatnonzero(slack_weight[rows] > 0) for rows in constraint_by_step]

    calls, solver, problem, solution = hpipm_setup(N, [len(rows) for rows in constraint_by_step], soft_rows)

    #Dynamics, with the rotor commands' change d_rotor = rotor_from_dx dx + rotor_from_du du:
    #dx_{k+1} = A dx + B (omega_u d_rotor + omega_z z),  z_{k+1} = end z + z_from_u d_rotor,  previous input = du
    B_rotor = np.array(B) * omega_from_u[:, None, :]
    state_matrix = np.zeros((N, ns, ns))
    state_matrix[:, DX, DX] = A
    state_matrix[:, DX, Z] = np.array(B) * omega_from_z[:, None, :]
    state_matrix[:, Z, Z] = lag_end * np.eye(NUM_ROTORS)
    input_matrix = np.zeros((N, ns, nu))
    input_matrix[:, PREVIOUS_DU] = np.eye(nu)
    state_matrix[:, DX, DX] += B_rotor @ rotor_from_dx
    state_matrix[:, Z, DX] = z_from_u[:, :, None] * rotor_from_dx
    input_matrix[:, DX] = B_rotor @ rotor_from_du
    input_matrix[:, Z] = z_from_u[:, :, None] * rotor_from_du
    state_matrix *= state_scale / state_scale[:, None]
    input_matrix *= input_scale / state_scale[:, None]
    #Costs: sum w (row xi + c)^2 = xi^T (2 R^T W R) xi / 2 + (2 R^T W c)^T xi + const, per step
    hessian = np.empty((N + 1, STAGE_WIDTH, STAGE_WIDTH))
    gradient = np.empty((N + 1, STAGE_WIDTH))
    for k, rows in enumerate(cost_by_step):
        hessian[k] = 2.0 * cost_rows[rows].T @ weighted_rows[rows]
        gradient[k] = 2.0 * weighted_rows[rows].T @ cost_constants[rows]

    #Constraints: lower <= C state + D input <= upper, with a side switched off where it's +-inf or the row
    #doesn't apply at this MPC step. Rows in step order, so each step's rows sit together
    rows = np.concatenate(constraint_by_step)
    lower_on = np.isfinite(lower[rows]) & active[rows]
    upper_on = np.isfinite(upper[rows]) & active[rows]
    soft = slack_weight[rows] > 0

    calls.set_all(
        A=state_matrix, B=input_matrix, lbu=du_lower / input_scale, ubu=du_upper / input_scale,
        Q=hessian[:, :ns, :ns], S=hessian[:, DU, :ns], R=hessian[:, DU, DU], q=gradient[:, :ns], r=gradient[:, DU],
        C=constraint_rows[rows, :ns], D=constraint_rows[rows][:, DU],
        lg=np.where(lower_on, lower[rows], 0.0), ug=np.where(upper_on, upper[rows], 0.0),
        lg_mask=lower_on.astype(float), ug_mask=upper_on.astype(float), zl=slack_weight[rows][soft],
        constraint_counts=[len(rows) for rows in constraint_by_step], soft_counts=[len(rows) for rows in soft_rows])

    solve_start = timer()
    last_timing["qp_setup"] = solve_start - setup_start
    status, last_timing["qp_iterations"] = solver.solve()
    last_timing["qp_solve"] = timer() - solve_start

    #0: solved, 1: hit the iteration limit, 2: step too small, 3: NaN
    if status == 1:
        log_event("solve_suboptimal", f"iteration limit (residuals: stationarity {solver.residual('stat'):.1e}, "
                                      f"inequality {solver.residual('ineq'):.1e}) - using it anyway")
    elif status != 0:
        log_event("solve_failed", f"hpipm status {status} - {horizon_growth(A)} - using the shifted previous plan")
        return None

    xi = np.zeros((N + 1, STAGE_WIDTH))
    for k in range(N + 1):
        if k > 0:
            xi[k, :ns] = calls.get("x", k, ns) * state_scale
        if k < N:
            xi[k, DU] = calls.get("u", k, nu) * input_scale
    return xi
