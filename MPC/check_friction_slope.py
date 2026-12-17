#Does the model's friction respond to the push at a stuck pad? The friction saturation cost needs it to: around a stuck
#pad the plan's pad motion doesn't respond to the push, so the cost works through the friction's response instead
#(about -1 per N of push along the slide if the contact network learned to stick).
#For the stuck steps of a run (in contact, the reference moving, the pad not), two rotor-speed changes, each 1 N along
#the wanted slide direction d:
#   force:         a pure force at the COM (no torque). Against a pinned pad it mostly swings the drone about the pad:
#                  rigid-body physics gives friction f = -F I / (I + m L^2) (I about the swing axis, L the rod lever),
#                  about 5% of the push on this drone (printed as "rigid body" for comparison)
#   force+moment:  the force plus the moment r x d (r: COM -> pad) that holds the body still, so all of it loads the
#                  pad: f = -F
#Usage: python check_friction_slope.py <run .npz> [model .pt]

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "GNS"))      #the GNS code next to this folder, as the run file
from model import Drone_Dynamics
from utilities import quat_to_rot_matrix_np

run_path = Path(sys.argv[1])
model_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "MPC_Model" / "hexa_20ms_final.pt"
STEPS_TO_CHECK = 8

d = np.load(run_path, allow_pickle=True)
n = np.asarray(d["wall_normal_vector"], dtype=float)
model = Drone_Dynamics("cpu", model_path, wall_normal_vector=n, wall_center_point=d["wall_center_point"],
                       wind_vector=d["wind_vector"], contact_cutoff_gap=0.001)
model.set_friction_scale(1.0)

#Stuck steps: in contact, the reference moving along the wall faster than 2 cm/s, the pad slower than 5 mm/s
states, speeds = d["states"], d["rotor_speeds"]
steps = min(len(states), len(speeds), len(d["times"]))
t, reference_time = d["times"][:steps], d["reference_time"]
reference_velocity = np.array([np.interp(t, reference_time, d["reference_pad_velocity"][:, j]) for j in range(3)]).T
reference_velocity -= np.outer(reference_velocity @ n, n)
pad_offset = model.pad_offset.cpu().numpy()
rotations = np.array([quat_to_rot_matrix_np(q) for q in states[:steps, 6:10]])
pad = states[:steps, 0:3] + np.einsum("kij,j->ki", rotations, pad_offset)
pad_velocity = np.gradient(pad, t, axis=0)
pad_velocity -= np.outer(pad_velocity @ n, n)
in_contact = d["normal_force"][:steps] > 0.5
stuck = np.flatnonzero(in_contact & (np.linalg.norm(reference_velocity, axis=1) > 0.02)
                       & (np.linalg.norm(pad_velocity, axis=1) < 0.005))
if len(stuck) == 0:
    sys.exit("no stuck steps in this run (try a slide or circle run)")
print(f"{len(stuck)} stuck steps; checking {min(STEPS_TO_CHECK, len(stuck))} of them | model mu {model.friction_mu:.3f}")


def propulsion_wrench(rotor_speeds, R):
    force, torque = model.get_propulsion_force(rotor_speeds, R)
    return torch.cat([model.model.to_newtons(force), model.model.to_newtons(torque)], dim=-1)[0]


print(" step   t (s)  | model F_n  friction along  limit mu F_n | d(friction along)/d(push): force    force+moment")
slopes, checks = [], []
for k in stuck[np.linspace(0, len(stuck) - 1, min(STEPS_TO_CHECK, len(stuck))).astype(int)]:
    direction = reference_velocity[k] / np.linalg.norm(reference_velocity[k])
    state = torch.tensor(states[k:k + 1], dtype=torch.float32)
    speed = torch.tensor(speeds[k:k + 1], dtype=torch.float32)
    R = torch.tensor(rotations[k:k + 1], dtype=torch.float32)

    #Rotor-speed changes for the two 1 N pushes: least-norm solves of the wrench Jacobian
    wrench_jacobian = torch.func.jacrev(lambda s: propulsion_wrench(s[None], R))(speed[0]).numpy()       # (6, M)
    lever = rotations[k] @ pad_offset                                                                  # COM -> pad
    deltas = {name: np.linalg.lstsq(wrench_jacobian, np.concatenate([direction, moment]), rcond=None)[0]
              for name, moment in [("force", np.zeros(3)), ("force+moment", np.cross(lever, direction))]}

    #Rigid body against a pinned pad: I about the swing axis (r x d), lever perpendicular to d
    axis = np.cross(lever, direction); axis /= np.linalg.norm(axis)
    inertia = axis @ rotations[k] @ model.I_body.cpu().numpy() @ rotations[k].T @ axis
    lever_perp = np.linalg.norm(lever - (lever @ direction) * direction)
    rigid = -inertia / (inertia + model.mass * lever_perp**2)

    _, _, _, D, _, outputs = model.horizon_jacobians_analytic(state, speed)
    D, outputs = D[0].numpy(), outputs[0].numpy()
    friction_along = direction @ outputs[-3:]
    slope = {name: direction @ (D[-3:] @ delta) for name, delta in deltas.items()}
    slopes.append((slope["force"], slope["force+moment"], rigid))
    checks.append((k, state, speed, direction, deltas))
    print(f"{k:5d}  {t[k]:6.2f}  | {outputs[0]:8.2f}  {friction_along:+13.2f}  {model.friction_mu * outputs[0]:11.2f} |"
          f" {slope['force']:+7.3f} (rigid body {rigid:+.3f})   {slope['force+moment']:+7.3f}")

slopes = np.array(slopes)
print(f"mean d(friction along)/d(push): force {slopes[:, 0].mean():+.3f} (rigid body {slopes[:, 2].mean():+.3f}), "
      f"force+moment {slopes[:, 1].mean():+.3f} (about -1: holding the body still sends the push into the pad)")

#Over several steps: the model rolled forward ROLLOUT_STEPS MPC steps from each stuck state with the rotor speeds held,
#with and without an extra push along the slide held the whole time (the same pure-force rotor change, x PUSHES N).
#Differences show how the model's friction and pad respond to a sustained push: friction building to cancel it (the
#pad sticks), or the pad starting to slide.
ROLLOUT_STEPS, PUSHES = 10, (1.0, 3.0)
mpc_dt = float(d["mpc_dt"]) if "mpc_dt" in d.files else 0.02
multiple = max(1, round(mpc_dt / model.dt))
print(f"\nSustained push, {ROLLOUT_STEPS} steps of {mpc_dt * 1000:.0f} ms, rotor speeds held (differences from no extra push):")
print(" step  push              | friction along after 1 / 2 / 5 / 10 steps (N)  | pad speed along after 5 / 10 (mm/s) | pad moved (mm)")
for k, state, speed, direction, deltas in checks:
    held = speed.repeat(ROLLOUT_STEPS, 1)
    base_states, base_outputs = model.rollout(state[0], held, multiple, with_outputs=True)
    for (name, delta_speed), push in [(item, push) for item in deltas.items() for push in PUSHES]:
        pushed = held + torch.tensor(push * delta_speed, dtype=torch.float32)
        states_p, outputs_p = model.rollout(state[0], pushed, multiple, with_outputs=True)
        friction = (outputs_p[:, -3:] - base_outputs[:, -3:]).numpy() @ direction
        speed_along = (outputs_p[:, 6:9] - base_outputs[:, 6:9]).numpy() @ direction * 1000
        final = [model.get_pad_values(x[-1:])[0][0].numpy() for x in (states_p, base_states)]
        moved = (final[0] - final[1]) @ direction * 1000
        print(f"{k:5d}  {push:3.0f} N {name:12s} | {friction[1]:+6.2f} {friction[2]:+6.2f} {friction[5]:+6.2f} {friction[-1]:+6.2f}"
              f"                     | {speed_along[5]:+7.1f} {speed_along[-1]:+7.1f}               | {moved:+7.2f}")
