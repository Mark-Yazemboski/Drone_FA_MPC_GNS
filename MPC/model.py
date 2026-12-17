#This file will act as a wrapper for the drone dynamics model. This will act
#as an interface between the model and the MPC controller.
#
#Every function works on a BATCH of states: state_vector (B, 19), rotor_speeds (B, M), M = number of rotors
#(4 on the quad, 6 on the FA hexa). The outputs are 16 + M numbers (see outputs()).
#That lets the MPC linearize every step of the horizon in one call (linearize_horizon),
#instead of one step at a time. For a single state, use a batch of 1 (state.unsqueeze(0)).

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "GNS"))
from train_drone_gns import load_checkpoint
import torch
import numpy as np
from utilities import so3_log, so3_exp, quat_to_rot_matrix, rot_matrix_to_quat
from inner_loop import allocation_matrix


#Matrix times vector for a batch: M (B, 3, 3), v (B, 3) -> (B, 3)
def matvec(M, v):
    return (M @ v.unsqueeze(-1)).squeeze(-1)


#Drone dynamics wrapper class for MPC controller.
#This will take in a trained drone dynamics model and provide an
#interface for the MPC controller to interact with it.
def skew(v):
    #(..., 3) -> (..., 3, 3) cross-product matrices: skew(a) @ b = a x b
    zero = torch.zeros_like(v[..., 0])
    return torch.stack([zero, -v[..., 2], v[..., 1],
                        v[..., 2], zero, -v[..., 0],
                        -v[..., 1], v[..., 0], zero], dim=-1).reshape(v.shape[:-1] + (3, 3))


def so3_left_jacobian(a):
    #Left Jacobian of SO(3): exp(a + da) = exp(J_l(a) da) exp(a) to first order
    #J_l = I + (1 - cos t)/t^2 [a]x + (t - sin t)/t^3 [a]x^2, with series below t = 0.1 (float32 cancellation)
    t = a.norm(dim=-1)[..., None, None]
    small = t < 0.1
    t_safe = torch.where(small, torch.ones_like(t), t)
    first = torch.where(small, 0.5 - t ** 2 / 24 + t ** 4 / 720, (1 - torch.cos(t_safe)) / t_safe ** 2)
    second = torch.where(small, 1 / 6 - t ** 2 / 120 + t ** 4 / 5040, (t_safe - torch.sin(t_safe)) / t_safe ** 3)
    K = skew(a)
    return torch.eye(3, device=a.device, dtype=a.dtype) + first * K + second * (K @ K)


def matches_reference(label, result, reference):
    #Checks a faster version (compiled, CUDA graph) against the normal one: the largest difference, relative to each
    #tensor's size. Each tensor's size is floored at 1e-3 of the largest one, so a tensor that is all zeros (D in free
    #flight, where nothing depends on the inputs through the contact force) is judged against the others, not against
    #its own round-off. Float reordering gives ~1e-5; anything over 1e-3 means the faster version is wrong.
    sizes = [b.abs().max().item() for b in reference]
    floor = 1e-3 * max(sizes)
    errors = [(a - b).abs().max().item() / max(size, floor) for a, b, size in zip(result, reference, sizes)]
    error = max(errors)
    if error > 1e-3:
        print(f"{label} differs from the normal version ({error:.1e}; per output: "
              + ", ".join(f"{e:.1e}" for e in errors) + ") - turning it off")
        return False
    print(f"{label} matches the normal version (max relative difference {error:.1e})")
    return True


def implied_friction_mu(checkpoint):
    #The network's sliding |Ft|/Fn (summed over the sliding pad nodes of the validation set) at the contact stage's last
    #validation, saved in the checkpoint's training history (final and best checkpoints both have it). None if missing.
    history = checkpoint.get("history", {})
    for stage in ("contact", "aero"):
        values = [entry["forces"]["slide_mu_implied"] for entry in history.get(stage, {}).get("val", [])
                  if "slide_mu_implied" in entry.get("forces", {})]
        if values:
            return float(values[-1])
    return None


class Drone_Dynamics:

    # Initialize the drone dynamics model with the given model path.
    #contact_cutoff_gap: if set (m), contact force is cut off for pad nodes farther than this from the wall
    #(an extra sharp gate on top of the trained one, ~1 in contact). None = the model as trained.
    def __init__(self, device, model_path, wall_normal_vector=None, wall_center_point=None, wind_vector=None,
                 contact_cutoff_gap=None):

        #Set up the device and load the model.
        self.device = device
        self.wall_normal_vector = torch.as_tensor(wall_normal_vector, dtype=torch.float32, device=self.device)
        self.wall_center_point  = torch.as_tensor(wall_center_point,  dtype=torch.float32, device=self.device)
        self.wind_vector = torch.as_tensor(wind_vector, dtype=torch.float32, device=self.device)
        self.model, self.cfg, self.settings, checkpoint = load_checkpoint(model_path, self.device)
        self.model.eval()
        self.contact_cutoff_gap = contact_cutoff_gap
        self.contact_cutoff_tau = 0.00015      #m, how sharply the cutoff closes (0.5 at the cutoff gap, ~0 at +1 mm)

        #The network weights are fixed. Only gradients with respect to the state
        #and the rotor speeds are needed (for the MPC Jacobians).
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dt = float(self.model.dt)
        self.mass = float(self.model.mass)
        self.g = torch.tensor([0.0, 0.0, -float(self.cfg.gravity)], device=self.device)
        print("Model loaded successfully.")

        #looks at the geometry of the drone to compute the pad offset and rod unit vector in the body frame.
        self.com_location   = torch.tensor(self.cfg.com_offset, dtype=torch.float32, device=self.device)
        self.tip_location  = torch.tensor(self.cfg.rod_tip,    dtype=torch.float32, device=self.device)
        self.rod_base_location = torch.tensor(self.cfg.rod_base,   dtype=torch.float32, device=self.device)
        self.rotor_locations   = torch.tensor(np.asarray(self.cfg.rotor_pos) - self.cfg.com_offset, dtype=torch.float32, device=self.device)
        self.spin_dirs   = np.asarray(self.cfg.spin_dir, float)
        self.num_rotors  = len(self.cfg.rotor_pos)
        self.output_size = 16 + self.num_rotors                  #see outputs()
        #Rotor thrusts -> body wrench [force, torque about the COM] (6, M), as in the inner loop. planar: every rotor
        #pushes along the same axis (the quad), so the commands are [T, p, q, r]; otherwise [Fx, Fy, Fz, p, q, r]
        self.allocation = allocation_matrix(self.cfg)
        axes = self.allocation[0:3].T
        self.planar = bool(np.allclose(axes, axes[0]))
        self.command_size = 4 if self.planar else 6
        self.motor_kf = float(self.model.params.k_f)
        self.motor_km = float(self.model.params.k_m)        
        #The friction coefficient the MPC plans with (the push, the yaw limit, the friction estimator's start): the
        #network's own |Ft|/Fn while sliding, from the last validation of training. The learned mu (log_mu) is only a
        #parameter of the Coulomb loss and can settle away from what the network predicts (0.19 vs 0.37 on the hexa).
        self.friction_mu_learned = float(torch.exp(checkpoint["phys"]["log_mu"]))
        self.friction_mu = implied_friction_mu(checkpoint)
        if self.friction_mu is None:
            print("WARNING: no implied mu in this checkpoint's training history, using the learned mu")
            self.friction_mu = self.friction_mu_learned
        #Scales the model's friction (the contact forces along the wall); 1 = as learned. Set by the run file (a fixed
        #margin, or the friction estimator's latest value) through set_friction_scale. A tensor, so the CUDA graphs
        #and compiled steps read its current value on every replay instead of keeping the one they were recorded with.
        self.friction_scale = torch.ones((), device=self.device)

        #Computes the pad offset and rod unit vector in the body frame.
        self.pad_offset = self.tip_location - self.com_location
        self.rod_unit   = (self.tip_location - self.rod_base_location) / (self.tip_location - self.rod_base_location).norm()

        self.u_hover = self.calculate_hover_inputs()

        #CUDA graphs (enable_cuda_graphs): which are on, and the recorded graphs (one per horizon length)
        self._graph_names = set()
        self._graphs = {}
        self._packed_shapes = {}

        #Thrust + body rate commands (set by the run file): the inner loop the commands go through (inner_loop.py)
        #and the motor lag's (end, average) factors over one MPC step (MPC_controller.motor_lag_factors)
        self.inner_loop = None
        self.motor_lag = None
        self._gpu_rates_step = None

        #Analytic derivatives for everything outside the networks (horizon_jacobians_analytic), checked against full
        #autograd on their first call and turned off if they differ
        self.analytic_jacobians = True
        self._analytic_checked = False

        #Body-frame inertia and its inverse (the world-frame inverse is R I^-1 R^T, so no solve is needed)
        self.I_body = self.model.J_body * self.mass
        self.I_body_inv = torch.linalg.inv(self.I_body)


    def enable_cuda_graphs(self, compile_step=True):
        #Runs the MPC's whole model work for one update (rollout_linearize_rates_packed) as a CUDA graph (GPU only). On
        #the GPU each of the thousands of small operations costs ~20 us to launch from Python, far more than its GPU
        #work. A CUDA graph records every kernel once (on the first call for a horizon length) and then replays them all
        #as a single launch, with the new inputs copied into the recorded ones. The first call is checked against the
        #normal version, and the graph is turned off if recording fails or the results differ.
        #compile_step=True: the rollout step is compiled for the GPU first (torch.compile: fewer, fused kernels per step),
        #and the compiled steps are what gets recorded. If that fails, the plain version is recorded instead.
        if self.device.type != "cuda":
            print("CUDA graphs need the GPU - running normally")
            return
        self._graph_names = {"rollout_linearize_rates"}
        if compile_step:
            self._gpu_rates_step = torch.compile(self.rates_rollout_step, dynamic=False)
            self._graph_names.add("rollout_linearize_rates_compiled")

    def run_graphed(self, name, function, tensors, constants, reference_function=None):
        #function(*tensors, *constants) through its CUDA graph; None if that graph is off (the caller runs it normally).
        #The first call checks it against reference_function (default: function itself, run normally).
        if name not in self._graph_names:
            return None
        key = (name, getattr(function, "__name__", ""), constants) + tuple(tuple(t.shape) for t in tensors)
        if key in self._graphs:
            return self.replay_graph(key, tensors)

        #First call for this shape: run it normally, record it, and check the replay against the normal result.
        #Recording needs a few warm-up runs on a side stream first (they also fill the model's edge cache, and
        #compile a compiled function).
        reference = (reference_function or function)(*tensors, *constants)
        try:
            static_inputs = [t.clone() for t in tensors]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    function(*static_inputs, *constants)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_outputs = function(*static_inputs, *constants)
            self._graphs[key] = (graph, static_inputs, static_outputs)
            replayed = self.replay_graph(key, tensors)
        except Exception as error:
            print(f"recording the {name} CUDA graph failed ({type(error).__name__}: {str(error).splitlines()[0]}) "
                  "- running it normally")
            self._graph_names.discard(name)
            return reference
        if not matches_reference(f"{name} CUDA graph", replayed, reference):
            self._graph_names.discard(name)
        return reference

    def replay_graph(self, key, tensors):
        #Copies the new inputs into the recorded ones, replays, and copies the outputs out (the next replay
        #overwrites them)
        graph, static_inputs, static_outputs = self._graphs[key]
        for static, new in zip(static_inputs, tensors):
            static.copy_(new)
        graph.replay()
        return tuple(t.clone() for t in static_outputs)

    def thrust_mixer(self):
        #Planar rotors only (the quad): rotor thrusts (4,) -> [total thrust, roll moment, pitch moment, yaw moment] about
        #the COM, body frame
        rotor_xs = self.rotor_locations[:, 0].cpu().numpy()
        rotor_ys = self.rotor_locations[:, 1].cpu().numpy()
        return np.vstack([np.ones(4), rotor_ys, -rotor_xs, -self.spin_dirs * self.motor_km / self.motor_kf])

    def calculate_hover_inputs(self):

        #Solves for the individual rotor thrusts required to achieve hover (level, no wind). Tilted rotors: the whole
        #6-D wrench (weight up, no sideways force, no torque), least effort if there are more rotors than wrench axes
        if self.planar:
            T = np.linalg.solve(self.thrust_mixer(), [self.mass * self.cfg.gravity, 0.0, 0.0, 0.0])
        else:
            hover_wrench = np.array([0.0, 0.0, self.mass * self.cfg.gravity, 0.0, 0.0, 0.0])
            T = np.linalg.lstsq(self.allocation, hover_wrench, rcond=None)[0]

        #Converts the thrusts to rotor speeds using the motor's thrust coefficient.
        return torch.tensor(np.sqrt(T / self.motor_kf), dtype=torch.float32, device=self.device)

    def hover_command(self, hover_speeds):
        #The inner loop's command at hover: [T, 0, 0, 0] (quad), or the body force vector and zero rates (FA).
        #hover_speeds: calculate_hover_inputs as numpy (float32; the quad's sum stays in float32, as before)
        if self.planar:
            return np.array([self.cfg.k_f * np.sum(hover_speeds ** 2), 0.0, 0.0, 0.0])
        thrusts = self.cfg.k_f * np.asarray(hover_speeds, dtype=float) ** 2
        return np.concatenate([self.allocation[0:3] @ thrusts, np.zeros(3)])

    #---------------------------------- Calculate Forces ----------------------------------------

    def get_propulsion_force(self, rotor_speeds, R_curr):
        #Takes in the rotor speeds and the current rotation matrix to compute the propulsion force in the world frame.
        #Uses learned k_f and k_m coefficients to compute the thrust and yaw moment generated by the rotors.
        #(known physics: T = k_f w^2, yaw moment k_m w^2)

        f_thr, tau_thr = self.model.thrust_wrench(rotor_speeds, R_curr)
        return f_thr, tau_thr

    def get_aero_force(self, com_history, R_history, rotor_speeds, wind_vector, wall_normal_vector, wall_center_point):
        #Takes in the center of mass position and rotation matrix history,
        #rotor speeds, wind vector, wall normal vector, and wall center point it will then use this information
        #to generate the features for each of the nodes in the GNN's graph representation of the drone:
        #For COM, arm, pad nodes [u, ||u||, node_type] for the rotor nodes [u, ||u||, rotor_speed, distance_to_wall, node_type]

        aero = self.model.aero_forces(com_history, R_history, rotor_speeds, wind_vector, wall_normal_vector, wall_center_point)
        return aero["F"], aero["tau"]

    def get_non_contact_accel(self, F_thr_N, tau_thr_N, F_aero_N, tau_aero_N, R, angular_velocity):
        # Acceleration the COM would have with no contact (thrust + aero + gravity), SI units, world frame.
        #   a_nc     = (F_thr + F_aero + m*g) / m
        #   alpha_nc = J_w^-1 (tau_thr + tau_aero - w x J_w w),   J_w = R I R^T
        #All inputs are batched: forces (B, 3), R (B, 3, 3), angular_velocity (B, 3)

        # World-frame inertia from body-frame inertia
        J_w = R @ self.I_body @ R.transpose(-1, -2)

        # Non-contact linear and angular accelerations in the world frame
        a_nc = (F_thr_N + F_aero_N) / self.mass + self.g
        net_torque = tau_thr_N + tau_aero_N - torch.linalg.cross(angular_velocity, matvec(J_w, angular_velocity), dim=-1)
        alpha_nc = matvec(R, matvec(self.I_body_inv.expand_as(R), matvec(R.transpose(-1, -2), net_torque)))

        return a_nc, alpha_nc

    def set_friction_scale(self, value):
        #In place, so the recorded CUDA graphs see it
        self.friction_scale.fill_(float(value))

    def predict_contact_force(self, state_vector, rotor_speeds):
        #Contact force the model predicts over the next step for ONE state (no gradients):
        #normal force (N, scalar) and friction (N, world-frame vector in the wall plane)
        #used for plotting the models predicted force line for debugging and analysis
        with torch.no_grad():
            _, _, info = self.propagate_state(state_vector.unsqueeze(0), rotor_speeds.unsqueeze(0))
        F_contact = info["F_contact"][0]
        normal_force = F_contact @ self.wall_normal_vector
        friction = F_contact - normal_force * self.wall_normal_vector
        return normal_force.item(), friction.cpu().numpy()


    def get_contact_forces(self, com_h, R_h, a_nc, alpha_nc, wall_normal_vector, wall_center_point):
        #Takes in the COM position and rotation history, the COM's non-contact linear and angular
        #acceleration, the wall normal vector, and the wall center point.
        #Inside, the model spreads the COM state to the contact nodes:)
        #node accelerations with no contact a_i = a_nc + alpha_nc x r_i + w x (w x r_i)
        #Per-node features [vel_t, vel_t-1, a_i, a_i . n, vel_t . n, dist_to_wall, wall_normal, node type]
        #The model will output a per-node contact force (normal + friction) and the net contact wrench about the COM.

        #Normalize the non-contact linear and angular accelerations by the time step squared for the model input.
        non_contact_accel_dt_normed = a_nc * self.dt ** 2
        non_contact_alpha_dt_normed = alpha_nc * self.dt ** 2

        #Call the model to compute contact forces based on the normalized non-contact accelerations.
        contact = self.model.contact_forces(com_h, R_h, non_contact_accel_dt_normed, non_contact_alpha_dt_normed, wall_normal_vector, wall_center_point)
        node_offsets = contact["r"]                                                          # (B, N, 3) from the COM

        #Optional contact cutoff: scales the whole pad's contact force by a sharp gate on the CLOSEST pad
        #node's gap to the wall (~1 in contact, 0 once that gap passes contact_cutoff_gap). It uses the closest
        #node for the whole pad because the model spreads real contact force over pad nodes that aren't touching.
        if self.contact_cutoff_gap is not None:
            pad_nodes = com_h[-1].unsqueeze(1) + torch.einsum('bij,nj->bni', R_h[-1], self.model.pad_rest)    # (B, 9, 3)
            closest_gap = ((pad_nodes - wall_center_point.unsqueeze(1)) * wall_normal_vector.unsqueeze(1)).sum(-1).min(1).values \
                - self.cfg.pad_contact_radius                                                                  # (B,)
            cutoff = torch.sigmoid((self.contact_cutoff_gap - closest_gap) / self.contact_cutoff_tau)
            contact = dict(phi=contact["phi"] * cutoff[:, None, None], F=contact["F"] * cutoff[:, None],
                           tau=contact["tau"] * cutoff[:, None], gate=contact["gate"] * cutoff[:, None, None])

        #Convert the model's contact force predictions to Newtons.
        F_nodes = self.model.to_newtons(contact["phi"])                                     # (B, N, 3)

        #Split each node's force into normal and friction components.
        n = self.wall_normal_vector
        F_normal = (F_nodes @ n).unsqueeze(-1) * n
        F_friction = F_nodes - F_normal

        #Net contact wrench about the COM, world frame
        F_contact = self.model.to_newtons(contact["F"])                                     # (B, 3)
        tau_contact = self.model.to_newtons(contact["tau"])                                 # (B, 3)

        #Friction scale: every node's friction scaled by friction_scale, and the net wrench with it. The friction as
        #learned (scale 1) is kept too: it's how the wrench changes per unit of scale (what the friction estimator uses).
        friction_learned = F_friction
        extra = (self.friction_scale - 1.0) * F_friction
        F_friction = F_friction + extra
        F_contact = F_contact + extra.sum(1)
        tau_contact = tau_contact + torch.cross(node_offsets, extra, dim=-1).sum(1)

        #Compute the normal component of the net contact force about the COM.
        F_Normal_total = F_contact @ n                                                      # (B,)

        #Return the computed contact forces and wrenches along with the gate values, and the per-node normal and friction forces.
        return dict(F_Normal_total=F_Normal_total, F_friction=F_friction, F_normal=F_normal,
                    F_contact=F_contact, tau_contact=tau_contact, gate=contact["gate"][..., 0],
                    friction_learned=friction_learned, node_offsets=node_offsets)

    def rigid_body_integrator_euler(self, F_total, tau_total, state_vector, R_cur):
        #Takes in the total force and torque acting on the rigid body, the current state vector,
        #to compute the next state using Euler integration.

        #Extracts the nessesary things from the state vector: COM position, COM velocity, and angular velocity.
        COM_position = state_vector[:, 0:3]
        COM_velocity = state_vector[:, 3:6]
        Angular_velocity = state_vector[:, 10:13]

        #Compute the new COM velocity and position using Euler integration.
        new_COM_velocity = COM_velocity + (F_total / self.mass) * self.dt
        new_COM_position = COM_position + self.dt * new_COM_velocity

        #Euler's rotation equation, with the world-frame inertia J_w = R I R^T
        #(its inverse is R I^-1 R^T, so no linear solve is needed)
        J_w = R_cur @ self.I_body @ R_cur.transpose(-1, -2)
        net_torque = tau_total - torch.linalg.cross(Angular_velocity, matvec(J_w, Angular_velocity), dim=-1)
        alpha = matvec(R_cur, matvec(self.I_body_inv.expand_as(R_cur), matvec(R_cur.transpose(-1, -2), net_torque)))

        #Updates the angular velocity using the computed angular acceleration.
        new_angular_velocity = Angular_velocity + alpha * self.dt

        #Compute the new rotation matrix using the updated angular velocity, and convert it to a quaternion.
        R_new = so3_exp(new_angular_velocity * self.dt) @ R_cur
        new_quaternion = rot_matrix_to_quat(R_new)

        #Construct the new state vector by concatenating the updated COM position,
        #COM velocity, quaternion, angular velocity, and the previous velocities.
        new_state_vector = torch.cat([new_COM_position, new_COM_velocity, new_quaternion, new_angular_velocity,
                                      COM_velocity, Angular_velocity], dim=-1)

        return new_state_vector, R_new


    def propagate_state(self, state_vector, rotor_speeds):
        #Propagates a batch of drone states one model time step.
        #state_vector (B, 19): [COM_position, COM_velocity, Quaternion, Angular_velocity, Previous_velocity, Previous_angular_velocity]
        #rotor_speeds (B, 4)
        #Returns the new state vectors (B, 19), the new rotation matrices (B, 3, 3), and force info.
        F_total, tau_total, R_curr, info = self.forces_and_torques(state_vector, rotor_speeds)

        #sends all of the total forces and moments to the rigid body integrator
        new_state_vector, R_new = self.rigid_body_integrator_euler(F_total, tau_total, state_vector, R_curr)
        return new_state_vector, R_new, info

    def forces_and_torques(self, state_vector, rotor_speeds):
        #Everything in one model step before the integrator: the total force and torque on the drone (B, 3) each,
        #world frame, the current rotation matrices (B, 3, 3), and force info
        B = state_vector.shape[0]

        #Extract the current COM position, velocity, quaternion, angular velocity, and previous velocities from the state vector.
        COM_position = state_vector[:, 0:3]
        COM_velocity = state_vector[:, 3:6]
        Quaternion = state_vector[:, 6:10]
        Angular_velocity = state_vector[:, 10:13]
        Previous_velocity = state_vector[:, 13:16]
        Previous_angular_velocity = state_vector[:, 16:19]

        #Compute the previous COM positions and rotation matrices based on the current and previous velocities and angular velocities.
        COM_Pos_km1 = COM_position - COM_velocity * self.dt
        COM_Pos_km2 = COM_Pos_km1 - Previous_velocity * self.dt
        R_curr = quat_to_rot_matrix(Quaternion)
        R_km1 = so3_exp(-Angular_velocity * self.dt) @ R_curr
        R_km2 = so3_exp(-Previous_angular_velocity * self.dt) @ R_km1

        #Takes the current COM position and recenters everything around it.
        #This is needed because the model was trained on relative positions rather than absolute positions.
        anchor = COM_position.detach()

        #History in the shape the model expects, oldest -> newest:
        #com_history (3, B, 3) and R_history (3, B, 3, 3)
        com_history = torch.stack([COM_Pos_km2, COM_Pos_km1, COM_position]) - anchor
        R_history = torch.stack([R_km2, R_km1, R_curr])

        #Wind, wall normal, and wall center point for every sample in the batch
        wind = self.wind_vector.expand(B, 3)
        n = self.wall_normal_vector.expand(B, 3)
        p_wall = self.wall_center_point - anchor


        #------------------- CALCULATE FORCES -----------------------------

        #Thrust and yaw moment from the rotors
        f_thr, tau_thr = self.get_propulsion_force(rotor_speeds, R_curr)

        #Uses the pretrained aero GNN to calculate aerodynamic forces and moments
        f_aero, tau_aero = self.get_aero_force(com_history, R_history, rotor_speeds, wind, n, p_wall)

        #Unscales the forces and moments from the model's internal units to Newtons and Newton-meters
        F_thr_N, tau_thr_N = self.model.to_newtons(f_thr), self.model.to_newtons(tau_thr)
        F_aero_N, tau_aero_N = self.model.to_newtons(f_aero), self.model.to_newtons(tau_aero)

        #This will calculate the acceleration and angular acceleration the COM would have if there were no contact forces
        acceleration_non_contact, Angular_acceleration_non_contact = self.get_non_contact_accel(F_thr_N, tau_thr_N, F_aero_N, tau_aero_N, R_curr, Angular_velocity)

        #uses the pretrained contact GNN to calculate contact forces and moments
        #takes in the COM history, rotation history, non-contact accelerations, wall normal, and wall center point
        #output is a dictionary containing the contact forces and moments aswell as any additional contact information
        #like the contact gate infromation of the nodes, and the normal and friction components of the contact forces
        #[ "F_contact", "tau_contact", "gate", "F_normal", "F_friction" ]
        contact = self.get_contact_forces(com_history, R_history, acceleration_non_contact, Angular_acceleration_non_contact, n, p_wall)


        #------------------- SUM FORCES AND MOMENTS -----------------------------

        #Sum all forces to get the total force acting on the drone
        F_total = F_thr_N + F_aero_N + contact["F_contact"] + self.mass * self.g

        #Sum all moments to get the total moment acting on the drone
        tau_total = tau_thr_N + tau_aero_N + contact["tau_contact"]

        #Collect contact and force information for output.
        n = self.wall_normal_vector
        info = dict(F_n=contact["F_Normal_total"],          # keep the gradient
            F_t=contact["F_contact"] - contact["F_Normal_total"].unsqueeze(-1) * n,     # friction, world frame (gradient kept)
            gate=contact["gate"].detach(),
            F_contact=contact["F_contact"].detach(),
            F_thrust=F_thr_N.detach(), F_aero=F_aero_N.detach(),
            friction_learned=contact["friction_learned"].detach(), node_offsets=contact["node_offsets"].detach())

        return F_total, tau_total, R_curr, info

    def propagate_multi(self, state_vector, rotor_speeds, M):
        #Runs the model M times with the same input (zero-order hold over one MPC step)
        F_n_sum, F_t_sum = 0, 0

        #Runs the propagation M times so the model can effectivly do one MPC step using its internal timestep
        for _ in range(M):
            state_vector, R, info = self.propagate_state(state_vector, rotor_speeds)
            F_n_sum = F_n_sum + info["F_n"]
            F_t_sum = F_t_sum + info["F_t"]

        #Computes the average normal force and friction over the M propagation steps
        return state_vector, R, dict(info, F_n=F_n_sum / M, F_t=F_t_sum / M)

    def get_pad_values(self, state_vector):
        #Function to compute the global positions and velocities of the drone's pads and the global direction of the rods.
        #This is used to get values for the cost function

        #Exttracts the necessary components from the state vector:
        #center of mass position, velocity, quaternion, and angular velocity.
        COM_position = state_vector[:, 0:3]
        COM_velocity = state_vector[:, 3:6]
        rotation_matrix = quat_to_rot_matrix(state_vector[:, 6:10])
        Angular_velocity = state_vector[:, 10:13]

        #Compute the global positions and velocities of the pads and the global direction of the rod.
        pad_lever_arm = rotation_matrix @ self.pad_offset                                   # (B, 3)
        pad_position_global = COM_position + pad_lever_arm
        pad_velocity_global = COM_velocity + torch.linalg.cross(Angular_velocity, pad_lever_arm, dim=-1)
        rod_unit_vector_global = rotation_matrix @ self.rod_unit

        return pad_position_global, pad_velocity_global, rod_unit_vector_global

    def get_wall_distances(self, state_vector):
        p = state_vector[:, 0:3]
        R = quat_to_rot_matrix(state_vector[:, 6:10])
        pad_pts   = p.unsqueeze(1) + torch.einsum('bij,nj->bni', R, self.model.pad_rest)     # (B, 9, 3)  pad nodes
        rotor_pts = p.unsqueeze(1) + torch.einsum('bij,nj->bni', R, self.model.rotor_pos)    # (B, M, 3)  rotor hubs
        d_pad = ((pad_pts - self.wall_center_point) @ self.wall_normal_vector).min(dim=1).values   # (B,)
        d_rotor = (rotor_pts - self.wall_center_point) @ self.wall_normal_vector                    # (B, M)
        return d_pad, d_rotor

    def get_tilt(self, state_vector):
        R = quat_to_rot_matrix(state_vector[:, 6:10])
        roll  = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        pitch = torch.asin(-R[:, 2, 0].clamp(-1, 1))
        return roll, pitch

    def outputs(self, state_vector, normal_force, friction=None):
        #Packs every output the MPC needs into one vector per sample (B, 16 + M):
        #[F_n(1), roll(1), pitch(1), pad_pos(3), pad_vel(3), rod_unit(3), min_pad_dist(1), rotor_dist(M), friction(3)]
        #friction: the in-plane part of the net contact force (world frame); None = zeros
        pad_position_global, pad_velocity_global, rod_unit_vector_global = self.get_pad_values(state_vector)
        roll, pitch = self.get_tilt(state_vector)
        pad_distance, rotor_distance = self.get_wall_distances(state_vector)

        #Scalars get a trailing dimension of 1 so torch.cat can join them with the vectors
        if friction is None:
            friction = torch.zeros_like(pad_position_global)
        return torch.cat([normal_force.unsqueeze(-1), roll.unsqueeze(-1), pitch.unsqueeze(-1),
                          pad_position_global, pad_velocity_global, rod_unit_vector_global,
                          pad_distance.unsqueeze(-1), rotor_distance, friction], dim=-1)



    def perturb(self, x, dx):
        #Function to perturb the state vectors (B, 19) by small deviations dx (B, 18).

        #Extract the rotation matrix from the quaternion part of the state vector.
        rotation_matrix = quat_to_rot_matrix(x[:, 6:10])

        #Compute the new rotation matrix after applying the small rotation perturbation.
        R = so3_exp(dx[:, 6:9]) @ rotation_matrix

        #Return the perturbed state vector, combining position, velocity, orientation, and other state components.
        return torch.cat([x[:, 0:3] + dx[:, 0:3], x[:, 3:6] + dx[:, 3:6], rot_matrix_to_quat(R),
                          x[:, 10:13] + dx[:, 9:12], x[:, 13:16] + dx[:, 12:15], x[:, 16:19] + dx[:, 15:18]], dim=-1)

    def state_error(self, x, x_nom, R, R_nom):
        #Function to compute the state error, including orientation error represented as a rotation vector.
        #The reason why we cant just subtract quaternions to get orientation error is that quaternions represent
        #rotations in a non-linear space. Instead, we use the rotation matrix and the logarithm map to get a rotation
        #vector representing the orientation error.

        # Orientation error
        dth = so3_log(R @ R_nom.transpose(-1, -2))

        # Concatenate all state errors into a single vector per sample (B, 18).
        return torch.cat([x[:, 0:3] - x_nom[:, 0:3], x[:, 3:6] - x_nom[:, 3:6], dth,
                          x[:, 10:13] - x_nom[:, 10:13], x[:, 13:16] - x_nom[:, 13:16], x[:, 16:19] - x_nom[:, 16:19]], dim=-1)


    def rollout_step(self, state, rotor_speeds, MPC_dt_multiple):
        #One step of the nominal rollout: the next state (B, 19) and the outputs at this state (B, 16 + M)
        next_state, _, info = self.propagate_multi(state, rotor_speeds, MPC_dt_multiple)
        return next_state, self.outputs(state, info["F_n"], info["F_t"])

    def rollout(self, state_vector, input_sequence, MPC_dt_multiple, with_outputs=False):
        #Nominal trajectory under a sequence of rotor speeds (no gradients): state_vector (19,), input_sequence (N, M)
        #-> nominal states (N + 1, 19), starting with state_vector, and with with_outputs=True the outputs (N, 16+M) at the
        #first N states
        with torch.no_grad():
            states, outputs = [state_vector], []
            for rotor_speeds in input_sequence:
                next_state, output = self.rollout_step(states[-1].unsqueeze(0), rotor_speeds.unsqueeze(0), MPC_dt_multiple)
                states.append(next_state[0])
                outputs.append(output[0])
        if with_outputs:
            return torch.stack(states), torch.stack(outputs)
        return torch.stack(states)

    def rates_rollout_step(self, state, command, speed_squared, MPC_dt_multiple):
        #One rollout step with thrust + body rate commands: the inner loop turns the command and the state's rates into
        #rotor speed commands, the motors lag behind them, and the model steps with the lagged (effective) speeds.
        #(B, 19), (B, 4 or 6) command, (B, M) squared rotor speeds now -> next state, outputs, effective speeds, rotor speed
        #commands, squared speeds at the end of the step
        rotor_commands = self.inner_loop.speed_commands(state, command)
        end, average = self.motor_lag
        effective = torch.sqrt((1.0 - average) * rotor_commands ** 2 + average * speed_squared)
        next_speed_squared = (1.0 - end) * rotor_commands ** 2 + end * speed_squared
        next_state, output = self.rollout_step(state, effective, MPC_dt_multiple)
        return next_state, output, effective, rotor_commands, next_speed_squared

    def rollout_rates(self, state_vector, commands, speed_squared, MPC_dt_multiple, step=None):
        #The nominal rollout with thrust + body rate commands (N, 4 or 6), from the motors' squared speeds now (M,).
        #Returns the states (N+1, 19), outputs (N, 16+M), effective rotor speeds (N, M) and rotor speed commands (N, M)
        step = step or self.rates_rollout_step
        with torch.no_grad():
            states, outputs, effective, rotor_commands = [state_vector], [], [], []
            speed_squared = speed_squared.unsqueeze(0)
            for command in commands:
                next_state, output, speeds, rotor, speed_squared = step(states[-1].unsqueeze(0), command.unsqueeze(0),
                                                                        speed_squared, MPC_dt_multiple)
                states.append(next_state[0])
                outputs.append(output[0])
                effective.append(speeds[0])
                rotor_commands.append(rotor[0])
        return torch.stack(states), torch.stack(outputs), torch.stack(effective), torch.stack(rotor_commands)

    def rollout_linearize_rates_packed(self, state_vector, commands, speed_squared, MPC_dt_multiple, compiled):
        #rollout_rates, the Jacobians at its states and effective speeds (with the final outputs), and the inner loop's
        #Jacobians at its states and commands, packed into one flat tensor (shapes in self._packed_shapes)
        step = self._gpu_rates_step if compiled else None
        states, outputs, effective, rotor_commands = self.rollout_rates(state_vector, commands, speed_squared,
                                                                        MPC_dt_multiple, step=step)
        A, B, C, D, _, jacobian_outputs = self.jacobian_function(MPC_dt_multiple)(states, effective, MPC_dt_multiple, True)
        from_state, from_command = self.inner_loop.speed_command_jacobians(states[:-1], commands)
        unclipped = self.inner_loop.unclipped_speed_commands(states[:-1], commands)
        parts = (states, torch.cat([outputs, jacobian_outputs[-1:]]), A, B, C, D, effective, rotor_commands,
                 from_state, from_command, unclipped)
        self._packed_shapes[("rates", len(commands))] = [tuple(part.shape) for part in parts]
        return (torch.cat([part.reshape(-1) for part in parts]),)

    def rollout_and_linearize_rates(self, state_vector, commands, speed_squared, MPC_dt_multiple, while_waiting=None):
        #Everything the MPC needs for one update with thrust + body rate commands, as numpy arrays: nominal states
        #(N+1, 19), outputs (N+1, 16+M), A, B, C, D (linearized at the effective rotor speeds), effective speeds (N, M),
        #rotor speed commands (N, M), the rotor commands' derivatives with respect to the error state (N, M, 18)
        #and the command (N, M, 4 or 6), and the rotor commands before the rotor limits (N, M, what the MPC keeps in them).
        #On the GPU as one CUDA graph (compiled step first, then the plain one), each checked on its first call;
        #otherwise run normally. while_waiting: called after the graph is launched and before its results are copied,
        #so CPU work (the friction estimator) runs while the GPU works.
        arguments = (state_vector, commands, speed_squared)
        if self.analytic_jacobians and MPC_dt_multiple == 1 and not self._analytic_checked:
            states, _, effective, _ = self.rollout_rates(*arguments, MPC_dt_multiple)
            self.check_analytic((states, effective, MPC_dt_multiple, True))
        packed = None
        for name, compiled in [("rollout_linearize_rates_compiled", True), ("rollout_linearize_rates", False)]:
            if compiled and self._gpu_rates_step is None:
                continue
            if {"rollout_linearize_rates", name} <= self._graph_names:
                packed = self.run_graphed(name, self.rollout_linearize_rates_packed, arguments,
                                          (MPC_dt_multiple, compiled))
                if packed is not None:
                    break
        if packed is None:
            packed = self.rollout_linearize_rates_packed(*arguments, MPC_dt_multiple, False)
        if while_waiting is not None:
            while_waiting()
        flat = packed[0].cpu().numpy()
        shapes = self._packed_shapes[("rates", len(commands))]
        sizes = [int(np.prod(shape)) for shape in shapes]
        return [part.reshape(shape) for part, shape in zip(np.split(flat, np.cumsum(sizes)[:-1]), shapes)]

    def check_analytic(self, arguments):
        #Once: the analytic Jacobians against the full autograd version; turned off if they differ
        self._analytic_checked = True
        if not matches_reference("analytic Jacobians", self.horizon_jacobians_analytic(*arguments),
                                 self.horizon_jacobians(*arguments)):
            self.analytic_jacobians = False

    def jacobian_function(self, MPC_dt_multiple):
        #The analytic version only covers one model step per MPC step
        if self.analytic_jacobians and MPC_dt_multiple == 1:
            return self.horizon_jacobians_analytic
        return self.horizon_jacobians

    def linearize_horizon(self, nominal_states, input_sequence, MPC_dt_multiple, with_final_outputs=False):
        #Linearizes the dynamics about every step of the horizon at once (for the analysis scripts; the MPC's own
        #linearization is inside rollout_and_linearize_rates). The analytic version only covers one model step per MPC
        #step; its first call is checked against the full autograd version, and it's turned off if they differ.
        arguments = (nominal_states, input_sequence, MPC_dt_multiple, with_final_outputs)
        if self.analytic_jacobians and MPC_dt_multiple == 1 and not self._analytic_checked:
            self.check_analytic(arguments)
        return self.jacobian_function(MPC_dt_multiple)(*arguments)

    def horizon_jacobians(self, nominal_states, input_sequence, MPC_dt_multiple, with_final_outputs=False):
        #Linearizes the dynamics about EVERY step of the horizon at once.
        #nominal_states (N, 19), input_sequence (N, M): the nominal state and rotor speeds at each step
        #Returns A (N, 18, 18), B (N, 18, M), C (N, 16+M, 18), D (N, 16+M, M),
        #the nominal next states (N, 19), and the nominal outputs (N, 16+M).
        #with_final_outputs=True: nominal_states also has the horizon's final state (N+1, 19). Its output rows come
        #back as one more entry of C and of the nominal outputs (N+1), with no normal force (there's no input there),
        #in the same batch.
        if with_final_outputs:
            input_sequence = torch.cat([input_sequence, input_sequence[-1:]])
        N = nominal_states.shape[0]

        def g(dx, du):
            #Deviation of the next state and the outputs, given small perturbations in the current state and input,
            #for every horizon step.

            #Perturb the state and input based on the provided deviations.
            perturbed_state = self.perturb(nominal_states, dx)
            perturbed_input = input_sequence + du

            #Propagate the perturbed state and input through the system dynamics.
            x_next, R_next, info = self.propagate_multi(perturbed_state, perturbed_input, MPC_dt_multiple)
            outputs = self.outputs(perturbed_state, info["F_n"], info["F_t"])

            #The nominal next state is this one with the gradient cut: at dx = 0 it's the same value, so the
            #derivatives are the same, without a separate nominal pass through the model (~20% of the work)
            state_diff = self.state_error(x_next, x_next.detach(), R_next, R_next.detach())

            #Each horizon step only depends on its own perturbation, so summing over the steps
            #keeps every step's derivatives separate: d(sum)/d(dx_k) = d(g_k)/d(dx_k).
            #One Jacobian of the sum then gives the Jacobians of all N steps at once.
            #The nominal next states and outputs come along as extra values (no derivatives).
            return torch.cat([state_diff, outputs], dim=-1).sum(0), (x_next.detach(), outputs.detach())

        #Compute the Jacobians of the function g with respect to the state and input deviations
        #(reverse mode, all 34 + M output rows at once; torch.func so it can be compiled as one graph).
        #Jx: (34+M, N, 18), Ju: (34+M, N, M) -> reordered so the horizon step comes first
        zeros_dx = torch.zeros(N, 18, device=self.device)
        zeros_du = torch.zeros(N, self.num_rotors, device=self.device)
        (Jx, Ju), (x_next_nom, nominal_output) = torch.func.jacrev(g, argnums=(0, 1), has_aux=True)(zeros_dx, zeros_du)
        Jx = Jx.permute(1, 0, 2)
        Ju = Ju.permute(1, 0, 2)

        #Convert the Jacobians into the standard state space form.
        A, B, C, D = Jx[:, :18], Ju[:, :18], Jx[:, 18:], Ju[:, 18:]

        #The final state only keeps its output rows, without the normal force (output 0) or friction (the last 3).
        #zero_() rather than "= 0.0": assigning a Python number copies it over from the CPU, which a CUDA graph can't
        #record.
        if with_final_outputs:
            A, B, D, x_next_nom = A[:-1], B[:-1], D[:-1], x_next_nom[:-1]
            C = C.clone()
            C[-1, 0].zero_()
            C[-1, -3:].zero_()
            nominal_output = nominal_output.clone()
            nominal_output[-1, 0].zero_()
            nominal_output[-1, -3:].zero_()

        #Return state space matrices, nominal next states, and nominal outputs.
        return A, B, C, D, x_next_nom, nominal_output

    def horizon_jacobians_analytic(self, nominal_states, input_sequence, MPC_dt_multiple=1, with_final_outputs=False):
        #The same Jacobians as horizon_jacobians (one model step per MPC step), with autograd only through the part
        #with the networks: the total force and torque, the normal force and the friction (10 rows), as functions of the state and
        #input deviations. The integrator, the state error and the outputs are differentiated by hand below, which
        #takes them (about a third of the GPU kernels, forward and backward) out of the autograd pass.
        #Error state dx: [position 0:3, velocity 3:6, attitude 6:9 (R = exp(dtheta) R_nom), angular velocity 9:12,
        #previous velocity 12:15, previous angular velocity 15:18]
        states = nominal_states[:-1] if with_final_outputs else nominal_states
        N = states.shape[0]

        #Autograd with respect to the full 19-number state (no perturb() in the autograd pass), then mapped onto the
        #error state: only the quaternion part isn't the identity, dq/d(dtheta) = 0.5 [-u^T; w I - [u]x] for
        #q = (w, u) and R = exp(dtheta) R_nom
        def g(dstate, du):
            F_total, tau_total, _, info = self.forces_and_torques(states + dstate, input_sequence + du)
            wrench = torch.cat([F_total, tau_total, info["F_n"].unsqueeze(-1), info["F_t"]], dim=-1)     # (N, 10)
            return wrench.sum(0), wrench.detach()

        zeros_state = torch.zeros(N, 19, device=self.device)
        zeros_du = torch.zeros(N, self.num_rotors, device=self.device)
        (Wstate, Wu), wrench = torch.func.jacrev(g, argnums=(0, 1), has_aux=True)(zeros_state, zeros_du)
        q = states[:, 6:10] / states[:, 6:10].norm(dim=-1, keepdim=True)
        state_from_error = torch.zeros(N, 19, 18, device=self.device)
        state_from_error[:, 0:6, 0:6] = torch.eye(6, device=self.device)
        state_from_error[:, 6, 6:9] = -0.5 * q[:, 1:4]
        state_from_error[:, 7:10, 6:9] = 0.5 * (q[:, 0, None, None] * torch.eye(3, device=self.device) - skew(q[:, 1:4]))
        state_from_error[:, 10:19, 9:18] = torch.eye(9, device=self.device)
        Wx = Wstate.permute(1, 0, 2) @ state_from_error              # (N, 7, 18)
        Wu = Wu.permute(1, 0, 2)                                     # (N, 10, M)
        F, tau, F_n, F_t = wrench[:, 0:3], wrench[:, 3:6], wrench[:, 6], wrench[:, 7:10]
        Fx, taux, Fu, tauu = Wx[:, 0:3], Wx[:, 3:6], Wu[:, 0:3], Wu[:, 3:6]

        #The nominal step itself (no derivatives)
        R = quat_to_rot_matrix(states[:, 6:10])
        x_next_nom, _ = self.rigid_body_integrator_euler(F, tau, states, R)

        #Selectors: d(part of the state)/d(dx)
        eye18 = torch.eye(18, device=self.device).expand(N, 18, 18)
        sel_p, sel_v, sel_th, sel_w = eye18[:, 0:3], eye18[:, 3:6], eye18[:, 6:9], eye18[:, 9:12]

        #Integrator (rigid_body_integrator_euler):
        #   v' = v + F/m dt,  p' = p + dt v',  w' = w + dt alpha,  alpha = M (tau - w x J w),  R' = exp(w' dt) R
        #with J = R I R^T and M = R I^-1 R^T in the world frame. Attitude changes rotate them:
        #d(J x)/d(dtheta) = -[J x]x + J [x]x, and the same for M.
        dt, m = self.dt, self.mass
        w = states[:, 10:13]
        J = R @ self.I_body @ R.transpose(-1, -2)
        M = R @ self.I_body_inv @ R.transpose(-1, -2)
        Jw = matvec(J, w)
        net = tau - torch.linalg.cross(w, Jw, dim=-1)
        w_next = w + dt * matvec(M, net)

        A_v = sel_v + dt / m * Fx
        B_v = dt / m * Fu
        A_p = sel_p + dt * A_v
        B_p = dt * B_v

        #d(net) = d(tau) - d(w) x J w - w x J d(w) - w x d(J) w
        w_cross = skew(w)
        d_net_x = (taux + (skew(Jw) - w_cross @ J) @ sel_w
                   - w_cross @ (-skew(Jw) + J @ w_cross) @ sel_th)
        d_alpha_x = (-skew(matvec(M, net)) + M @ skew(net)) @ sel_th + M @ d_net_x
        A_w = sel_w + dt * d_alpha_x
        B_w = dt * M @ tauu

        #Attitude error of the next state: log(R' R'_nom^T) = J_l(a) da + exp(a) dtheta, with a = w' dt
        a = w_next * dt
        left_jacobian, rotation = so3_left_jacobian(a), so3_exp(a)
        A_th = dt * left_jacobian @ A_w + rotation @ sel_th
        B_th = dt * left_jacobian @ B_w

        #The previous velocities of the next state are this state's velocities
        A = torch.cat([A_p, A_v, A_th, A_w, sel_v, sel_w], dim=1)
        B = torch.cat([B_p, B_v, B_th, B_w, torch.zeros(N, 6, self.num_rotors, device=self.device)], dim=1)

        #Outputs at each state (and at the final state, with no normal force, friction or input)
        output_states = nominal_states if with_final_outputs else states
        extra = output_states.shape[0] - N
        normal_force = torch.cat([F_n, torch.zeros(extra, device=self.device)])
        friction = torch.cat([F_t, torch.zeros(extra, 3, device=self.device)])
        C = self.output_jacobian(output_states)
        C[:N, 0] = Wx[:, 6]
        C[:N, -3:] = Wx[:, 7:10]
        D = torch.zeros(N, self.output_size, self.num_rotors, device=self.device)
        D[:, 0] = Wu[:, 6]
        D[:, -3:] = Wu[:, 7:10]
        nominal_output = self.outputs(output_states, normal_force, friction)
        return A, B, C, D, x_next_nom, nominal_output

    def output_jacobian(self, states):
        #d(outputs)/d(dx) (B, 16+M, 18) for every output except the normal force and friction (row 0 and the last 3,
        #left at zero)
        B = states.shape[0]
        R = quat_to_rot_matrix(states[:, 6:10])
        w = states[:, 10:13]
        n = self.wall_normal_vector
        eye18 = torch.eye(18, device=self.device).expand(B, 18, 18)
        sel_p, sel_v, sel_th, sel_w = eye18[:, 0:3], eye18[:, 3:6], eye18[:, 6:9], eye18[:, 9:12]
        C = torch.zeros(B, self.output_size, 18, device=self.device)

        #Roll = atan2(R21, R22), pitch = asin(-R20). Row 2 of R changes with dtheta as
        #d(R_2j)/d(dtheta) = [R_1j, -R_0j, 0]
        def d_row2(j):
            return torch.stack([R[:, 1, j], -R[:, 0, j], torch.zeros_like(R[:, 0, j])], dim=-1)    # (B, 3)
        y, x = R[:, 2, 1], R[:, 2, 2]
        d_roll = (x[:, None] * d_row2(1) - y[:, None] * d_row2(2)) / (x * x + y * y)[:, None]
        d_pitch = -d_row2(0) / torch.sqrt((1 - R[:, 2, 0] ** 2).clamp_min(1e-12))[:, None]
        C[:, 1, 6:9] = d_roll
        C[:, 2, 6:9] = d_pitch

        #Pad position p + R o, pad velocity v + w x R o, rod direction R r
        lever = matvec(R, self.pad_offset.expand(B, 3))
        C[:, 3:6] = sel_p - skew(lever) @ sel_th
        C[:, 6:9] = sel_v - skew(lever) @ sel_w - skew(w) @ skew(lever) @ sel_th
        C[:, 9:12] = -skew(matvec(R, self.rod_unit.expand(B, 3))) @ sel_th

        #Wall distances n . (p + R q - c): d/dp = n, d/d(dtheta) = (R q) x n. The pad distance is the closest pad
        #node's (the same node autograd would pick)
        pad_points = torch.einsum('bij,nj->bni', R, self.model.pad_rest)                     # (B, 9, 3), from the COM
        closest = ((states[:, None, 0:3] + pad_points - self.wall_center_point) @ n).argmin(dim=1)
        pad_point = pad_points[torch.arange(B, device=self.device), closest]
        rotor_points = torch.einsum('bij,nj->bni', R, self.model.rotor_pos)                  # (B, M, 3)
        C[:, 12, 0:3] = n
        C[:, 12, 6:9] = torch.linalg.cross(pad_point, n.expand(B, 3), dim=-1)
        rotors = slice(13, 13 + self.num_rotors)
        C[:, rotors, 0:3] = n
        C[:, rotors, 6:9] = torch.linalg.cross(rotor_points, n.expand(B, self.num_rotors, 3), dim=-1)
        return C
