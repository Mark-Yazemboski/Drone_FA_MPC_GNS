"""
Caps the reference normal force so sliding along the wall never asks for more yaw torque than the rotors can spare.

Sliding along the wall, kinetic friction (mu F_n, against the slide) acts at the pad, ahead of the COM, so its
horizontal part is a yaw torque: mu F_n x lever x (horizontal share of the slide). The most yaw torque the drone can
make comes from its own geometry: a small linear program over the rotor thrusts (the inner loop's allocation matrix,
so tilted rotors count too) holding hover thrust with no roll or pitch torque. On the UA quad (yaw from rotor drag
torque only, and its forward COM costs some of it), that's ~0.18 N m, and a 1 N horizontal slide needs ~94% of it;
runs that failed drifted off with the rotors at ~100% and nothing left to correct with (roll and pitch need the same
rotor differentials). So for every step of the horizon, the reference F_n is lowered to
what keeps the slide's yaw torque at `fraction` of the maximum, never below `min_force`. mu is the friction
coefficient the MPC currently plans with (the friction estimator's), so a grippier wall lowers the cap on its own.

That mu is also the feedback half: the friction estimator compares the yaw torque the rotors actually spend while
sliding with what this cap's formula expects, and raises its mu by that ratio when the rotors spend more (a wrong mu,
wind, anything the model misses), so the cap lands on `fraction` of the real yaw authority, not the predicted one.

The slide's horizontal share ramps in from zero over the first `slide_speed` m/s of reference pad speed, so the cap
comes on smoothly as a slide starts instead of stepping.
"""

import numpy as np
from scipy.optimize import linprog

from inner_loop import allocation_matrix


def max_yaw_torque(cfg, rotor_limits):
    #The most yaw torque at hover, N m: rotor thrusts within their limits making the hover force and no roll or pitch
    #torque, with yaw as large as it goes (the smaller of the two directions)
    wrench = allocation_matrix(cfg)
    thrust_limits = (cfg.k_f * rotor_limits[0] ** 2, cfg.k_f * rotor_limits[1] ** 2)
    hover = np.array([0.0, 0.0, cfg.mass * cfg.gravity, 0.0, 0.0])
    yaw = []
    for sign in (1.0, -1.0):
        result = linprog(-sign * wrench[5], A_eq=wrench[:5], b_eq=hover, bounds=[thrust_limits] * wrench.shape[1])
        if not result.success:
            raise ValueError(f"can't hover within the rotor limits: {result.message}")
        yaw.append(sign * wrench[5] @ result.x)
    return min(yaw)


class YawForceLimit:

    def __init__(self, cfg, pad_offset, wall_normal, rotor_limits, fraction=0.7, min_force=0.4, slide_speed=0.02):
        #cfg: the drone config (mass, gravity, rotor geometry, k_f, k_m)
        #pad_offset: the pad from the COM, body frame, m
        #wall_normal: unit wall normal (world)
        #rotor_limits: (min, max) rotor speed, rad/s
        #fraction: share of the maximum yaw torque the slide's friction may take (0.7 leaves 30% for corrections and
        #for the actual F_n running 30-40% above the reference)
        #min_force: lowest reference F_n the cap goes to, N (keeps contact, and stays above the friction estimator's
        #0.3 N contact threshold)
        #slide_speed: reference pad speed along the wall at which the full slide counts, m/s
        self.fraction, self.min_force, self.slide_speed = fraction, min_force, slide_speed

        self.max_yaw_torque = max_yaw_torque(cfg, rotor_limits)

        #Lever arm of a horizontal friction force about the vertical: the pad's horizontal distance from the COM
        self.lever = float(np.linalg.norm(np.asarray(pad_offset)[:2]))

        #The horizontal direction along the wall
        self.normal = np.asarray(wall_normal, dtype=float)
        along = np.cross([0.0, 0.0, 1.0], self.normal)
        self.horizontal = along / max(np.linalg.norm(along), 1e-9)

    def apply(self, reference_window, mu):
        #Lowers reference_window["normal_force"] in place where the slide would need too much yaw torque, for a
        #friction coefficient mu
        velocity = reference_window["pad_velocity"]
        along_wall = velocity - np.outer(velocity @ self.normal, self.normal)
        speed = np.linalg.norm(along_wall, axis=1)
        horizontal_share = np.abs(along_wall @ self.horizontal) / np.maximum(speed, 1e-9)
        horizontal_share *= np.minimum(speed / self.slide_speed, 1.0)

        torque_per_newton = mu * self.lever * horizontal_share
        cap = self.fraction * self.max_yaw_torque / np.maximum(torque_per_newton, 1e-9)
        force = reference_window["normal_force"]
        reference_window["normal_force"] = np.where(force > self.min_force,
                                                    np.minimum(force, np.maximum(cap, self.min_force)), force)
