#PX4-style inner loop: the MPC commands thrust and body rates, and this turns them into rotor thrusts.
#
#It's its own module so every simulator calls the same function each loop step (MuJoCo every 4th 0.5 ms substep,
#Isaac every 2 ms physics step), and the MPC's prediction uses the same math (in torch, batched, on the GPU).
#
#Command (body frame):
#   underactuated quad:  [T, p, q, r]          collective thrust (N) along body z, body rates (rad/s)
#   fully actuated hexa: [Fx, Fy, Fz, p, q, r] thrust vector (N), body rates (rad/s)
#Rate loop (P on the rate error plus the gyroscopic feedforward, no integrator for now):
#   torque = I K (rates_cmd - rates) + rates x I rates
#Allocation: the wanted body wrench [force, torque] -> rotor thrusts with the pseudo-inverse of the allocation matrix
#(exact for any wrench the rotors can make: for the quad that's force along body z only). When the rotors can't make
#all of it, yaw goes first, as in PX4's mixer: thrust, roll and pitch are allocated, then as much of the yaw torque as
#still fits inside the rotor limits, then anything still outside is clipped. (Yaw authority comes only from the rotors'
#drag torque, so it's the axis that saturates; clipping each rotor on its own would trade roll and pitch for yaw.)

from dataclasses import dataclass
import numpy as np
import torch
from utilities import quat_to_rot_matrix


JACOBIAN_SPEED_FLOOR = 100.0    # rad/s


@dataclass
class InnerLoopConfig:
    #rate_gain: 1/s per body axis (roll, pitch, yaw), the rate error's time constant is 1/K. 20 gave ~60-85 ms to 63% with
    #5-8% overshoot in MuJoCo with the 25 ms motor lag. Yaw is softer (8): yaw authority is only the rotors' drag torque,
    #and at 20 the yaw loop saturated the rotors while sliding sideways (horizontal seeds 7 and 42 crashed at 20,
    #tracked to ~5 mm at 8).
    rate_gain: tuple = (20.0, 20.0, 8.0)
    loop_dt: float = 0.002                  # s, how often the simulator runs the loop (500 Hz)
    min_thrust: float = 0.0                 # N per rotor
    max_thrust: float = 100.0               # N per rotor (the MuJoCo actuators' range)


class InnerLoop:
    def __init__(self, drone_cfg, config=InnerLoopConfig(), device="cpu"):
        #drone_cfg: the DroneConfig from the model's checkpoint (model.cfg): rotor positions and axes, spin directions,
        #k_f, k_m, COM offset and inertia
        self.config = config
        self.device = torch.device(device)
        allocation = allocation_matrix(drone_cfg)                                       # (6, rotors)
        self.allocation = torch.as_tensor(allocation, dtype=torch.float32, device=self.device)
        self.allocation_inverse = torch.as_tensor(np.linalg.pinv(allocation), dtype=torch.float32, device=self.device)
        self.inertia = torch.as_tensor(np.asarray(drone_cfg.inertia, dtype=float), dtype=torch.float32,
                                       device=self.device)
        self.rate_gain = torch.as_tensor(config.rate_gain, dtype=torch.float32, device=self.device)
        #Underactuated: every rotor pushes along the same axis, so the command's thrust is one number along it
        axes = np.asarray(drone_cfg.rotor_axis, dtype=float)
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        self.thrust_axis = None
        if np.allclose(axes, axes[0]):
            self.thrust_axis = torch.as_tensor(axes[0], dtype=torch.float32, device=self.device)
        self.command_size = 4 if self.thrust_axis is not None else 6
        self.k_f = float(drone_cfg.k_f)

    def wrench(self, command, rates):
        #command (B, 4 or 6), rates (B, 3) measured body rates -> wanted body wrench (B, 6)
        rates_command = command[..., -3:]
        if self.thrust_axis is not None:
            force = command[..., :1] * self.thrust_axis
        else:
            force = command[..., :3]
        inertia_rates = rates @ self.inertia.T
        torque = (self.rate_gain * (rates_command - rates)) @ self.inertia.T + torch.cross(rates, inertia_rates, dim=-1)
        return torch.cat([force, torque], dim=-1)

    def rotor_thrusts(self, command, rates, clip=True):
        #command (B, 4 or 6), rates (B, 3) -> rotor thrusts (B, rotors), N. clip=False: the plain allocation, limits
        #ignored
        wrench = self.wrench(command, rates)
        if not clip:
            return wrench @ self.allocation_inverse.T
        low, high = self.config.min_thrust, self.config.max_thrust
        base = wrench[..., :5] @ self.allocation_inverse[:, :5].T
        yaw = wrench[..., 5:] * self.allocation_inverse[:, 5]
        #The largest share of the yaw torque (0 to 1) that keeps every rotor inside its limits
        room = torch.where(yaw > 0, high - base, low - base)
        share = torch.where(yaw.abs() > 1e-9, room / torch.where(yaw.abs() > 1e-9, yaw, torch.ones_like(yaw)),
                            torch.full_like(yaw, 1e9))
        share = share.clamp(0.0, 1.0).amin(dim=-1, keepdim=True)
        return (base + share * yaw).clamp(low, high)

    def speed_commands(self, state, command):
        #For the MPC's prediction: the model's state (B, 19, angular velocity in the world frame at 10:13) and the
        #command (B, 4 or 6) -> the rotor speed commands (B, rotors), rad/s
        rates = (state[:, 10:13].unsqueeze(-2) @ quat_to_rot_matrix(state[:, 6:10])).squeeze(-2)    # R^T w
        return torch.sqrt(self.rotor_thrusts(command, rates) / self.k_f)

    def unclipped_speed_commands(self, state, command):
        #speed_commands without the rotor limits (and without the yaw-first desaturation): sign(thrust) sqrt(|thrust| / k_f).
        #What the MPC keeps inside the rotor limits, so the inner loop's own limiting rarely has to act.
        rates = (state[:, 10:13].unsqueeze(-2) @ quat_to_rot_matrix(state[:, 6:10])).squeeze(-2)
        thrusts = self.rotor_thrusts(command, rates, clip=False)
        return torch.sign(thrusts) * torch.sqrt(thrusts.abs() / self.k_f)

    def speed_command_jacobians(self, state, command):
        #Derivatives of speed_commands with respect to the model's 18-number error state (attitude as
        #R = exp(dtheta) R_nom at 6:9, world angular velocity at 9:12; nothing else enters) and to the command:
        #   rates = R^T w:  d rates = R^T dw + R^T [w]x dtheta
        #   torque = I K (rates_cmd - rates) + rates x I rates:  d torque = I K d rates_cmd + (G - I K) d rates,
        #            G = [rates]x I - [I rates]x
        #   thrusts = pinv(allocation) [force; torque],   speed = sqrt(thrust / k_f):  d speed = d thrust / (2 k_f speed)
        #Taken without the rotor limits (the MPC keeps the commands inside them), with the speed floored at
        #JACOBIAN_SPEED_FLOOR so a rotor near zero thrust doesn't blow the derivative up.
        #Returns (B, rotors, 18) and (B, rotors, 4 or 6).
        R = quat_to_rot_matrix(state[:, 6:10])
        R_T = R.transpose(-1, -2)
        world_rates = state[:, 10:13]
        rates = (R_T @ world_rates.unsqueeze(-1)).squeeze(-1)
        raw = self.wrench(command, rates) @ self.allocation_inverse.T
        speeds = torch.sqrt(raw.abs() / self.k_f)
        per_thrust = 1.0 / (2.0 * self.k_f * speeds.clamp_min(JACOBIAN_SPEED_FLOOR))         # (B, rotors)

        inertia_gain = self.inertia * self.rate_gain                                          # I K
        gyroscopic = skew(rates) @ self.inertia - skew(rates @ self.inertia.T)
        torque_from_rates = gyroscopic - inertia_gain                                         # (B, 3, 3)
        thrust_from_torque = self.allocation_inverse[:, 3:]                                   # (rotors, 3)
        thrust_from_rates = thrust_from_torque @ torque_from_rates                            # (B, rotors, 3)

        from_state = torch.zeros(state.shape[0], raw.shape[1], 18, device=state.device)
        from_state[:, :, 6:9] = thrust_from_rates @ R_T @ skew(world_rates)
        from_state[:, :, 9:12] = thrust_from_rates @ R_T
        if self.thrust_axis is not None:
            thrust_from_force = (self.allocation_inverse[:, :3] @ self.thrust_axis).unsqueeze(-1)  # (rotors, 1)
        else:
            thrust_from_force = self.allocation_inverse[:, :3]                                     # (rotors, 3)
        from_command = torch.cat([thrust_from_force, thrust_from_torque @ inertia_gain], dim=-1)
        from_command = from_command.expand(state.shape[0], -1, -1)
        return per_thrust.unsqueeze(-1) * from_state, per_thrust.unsqueeze(-1) * from_command

    def __call__(self, command, rates):
        #The simulator's call: one command and the measured body rates (numpy) -> rotor thrusts (numpy, N)
        command = torch.as_tensor(np.asarray(command, dtype=np.float32), device=self.device)[None]
        rates = torch.as_tensor(np.asarray(rates, dtype=np.float32), device=self.device)[None]
        return self.rotor_thrusts(command, rates)[0].cpu().numpy().astype(float)


def skew(v):
    #(..., 3) -> (..., 3, 3) cross-product matrices: skew(a) @ b = a x b
    zero = torch.zeros_like(v[..., 0])
    return torch.stack([zero, -v[..., 2], v[..., 1],
                        v[..., 2], zero, -v[..., 0],
                        -v[..., 1], v[..., 0], zero], dim=-1).reshape(v.shape[:-1] + (3, 3))


def allocation_matrix(drone_cfg):
    #Rotor thrusts (rotors,) -> body wrench [force (3), torque about the COM (3)]: each rotor pushes along its axis at
    #its hub and adds the yaw reaction k_m/k_f per newton against its spin (as in the MuJoCo actuators)
    positions = np.asarray(drone_cfg.rotor_pos, dtype=float) - np.asarray(drone_cfg.com_offset, dtype=float)
    axes = np.asarray(drone_cfg.rotor_axis, dtype=float)
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    spin = np.asarray(drone_cfg.spin_dir, dtype=float)
    torques = np.cross(positions, axes) - (spin * drone_cfg.k_m / drone_cfg.k_f)[:, None] * axes
    return np.vstack([axes.T, torques.T])
