"""
Online friction scale for the MPC's model: real friction ~ theta x the friction the contact GNN predicts.

Each MPC step it runs the model one step from the last measured state, with the rotor speeds the motors actually ran
at, and compares that with the state measured now. The difference, turned into a wrench (mass x velocity error / dt,
inertia x rate error / dt), is regressed on the model's learned friction wrench g, which is exactly how the model's
wrench changes per unit of friction scale:
    residual ~ (theta - theta_used) g   ->   y = residual + theta_used g ~ theta g
theta is a least squares fit of y on g with forgetting (recent sliding counts most), pulled weakly toward its
starting value. theta follows that fit at a limited rate, inside a sane range, so the plan's friction can't swing
from one step to the next (a real wall's friction jumps step to step with stick-slip, and a fast theta chased it:
horizontal seed 42 went 0.90 -> 1.18 -> 0.92 in 0.4 s and crashed).

When it updates:
    - Only while the pad slides in steady contact. That's the only time friction = mu F_n, so the only time theta shows
      up in the motion (in the air there's no friction, and a stuck pad's friction is whatever holds it). It holds its
      value otherwise, so it carries from one slide to the next.
    - Not for a few steps after contact starts, so the impact doesn't count.
    - Not while a rotor is pinned at a limit (the drone is off-nominal and the residual is mostly not friction).
    - Not for a step whose residual is mostly something friction can't explain at any theta (the part of y off the
      direction of g, several times its usual size).
    - Off the wall, the residual is all the model's non-friction error (thrust, aero). It's averaged there as a bias
      and taken out of the residual in contact, so that error doesn't end up in theta.

    - Not while the drone has run out of yaw: the rotors' yaw torque at the top of what they can make, or the arm
      turned more than max_arm_angle off the wall normal (yaw control lost; the clean runs stayed within 10 deg). The
      model is far from its training data there and the residual isn't friction: wind circle 42 lost yaw and theta
      ran down 0.97 -> 0.74, which raised the yaw limit's force cap and made it worse.

friction_coefficient is the mu the yaw-limited normal force (yaw_force_limit.py) is sized with:
    theta x model_mu x yaw_factor
    model_mu:   the model's own sliding friction / normal force, a plain average of the sliding steps so far until
                there's a time constant's worth, then the moving average (before the first slide, the network's
                implied mu from training, model.friction_mu). It used to be set by the first sliding step alone and
                only averaged in slowly after, which left it up to 15% off on the same wall depending on that one step.
    yaw_factor: the feedback half of the yaw limit. While sliding, the yaw torque the rotors actually spend (from the
                rotor speeds; on hardware the ESCs' rpm or the mixer's output) is fit against what the cap's formula
                expects at this state (theta x model_mu x F_n x pad lever x horizontal share of the slide). When the
                rotors spend more (a wrong mu, wind, anything the model misses), the ratio raises the cap's mu, so the
                cap lands on its share of the real yaw authority. Never below 1 (the predicted cap stays the most
                force allowed) and at most the top of theta's range.

update() is split from start() so the run file can hand it the step's data first and run it while the CPU waits on
the GPU (it's one CPU model step, ~5 ms).
"""

import numpy as np
import torch

from MPC_controller import log_event
from inner_loop import allocation_matrix
from utilities import quat_to_rot_matrix
from yaw_force_limit import max_yaw_torque


class FrictionScaleEstimator:

    def __init__(self, model, rotor_limits, initial=1.0, time_constant=1.0, bias_time_constant=0.5, prior_weight=0.3,
                 limits=(0.5, 2.0), max_rate=1.0, saturation_margin=0.03, outlier_factor=3.0, min_slide_speed=0.02,
                 min_normal_force=0.3, settle_steps=3, off_wall_gap=0.01, yaw_time_constant=0.5, max_arm_angle=15.0):
        #model: the CPU model (its friction scale is set to theta after each update)
        #rotor_limits: (min, max) rotor speed, rad/s
        #time_constant: how long sliding data is remembered, s
        #bias_time_constant: the same for the off-wall bias, s
        #prior_weight: pull toward the starting value, N^2 (~one step of sliding with 1 N of friction)
        #limits: theta's range
        #max_rate: fastest theta can change, 1/s
        #saturation_margin: a rotor whose mean speed is within this fraction of the speed range of a limit is pinned
        #outlier_factor: a step whose unexplained residual is this many times its usual size is skipped
        #min_slide_speed: pad speed along the wall that counts as sliding, m/s
        #min_normal_force: model normal force that counts as contact, N
        #settle_steps: MPC steps after contact starts before it counts
        #off_wall_gap: pad distance from the wall past which no contact is possible (bias updates there), m
        #yaw_time_constant: how long sliding data is remembered for the yaw factor, s (faster than theta: yaw ran out
        #~1.3 s before wind circle 42 lost it)
        #max_arm_angle: arm turned more than this off the wall normal counts as yaw lost, deg
        self.model = model
        self.dt = model.dt
        self.initial = self.theta = float(initial)
        self.forget = np.exp(-self.dt / time_constant)
        self.bias_forget = np.exp(-self.dt / bias_time_constant)
        self.prior_weight = prior_weight
        self.limits = limits
        self.max_step = max_rate * self.dt
        speed_margin = saturation_margin * (rotor_limits[1] - rotor_limits[0])
        self.speed_band = (rotor_limits[0] + speed_margin, rotor_limits[1] - speed_margin)
        self.outlier_factor = outlier_factor
        self.min_slide_speed = min_slide_speed
        self.min_normal_force = min_normal_force
        self.settle_steps = settle_steps
        self.off_wall_gap = off_wall_gap

        #Torques are divided by the pad's lever arm, so they count like forces at the pad
        self.lever = float(torch.linalg.norm(model.pad_offset))

        #For the yaw factor: the rotors' yaw torque per thrust, the most yaw torque at hover, the pad's horizontal lever
        #(as in yaw_force_limit.py), and the horizontal direction along the wall
        cfg = model.cfg
        self.k_f = cfg.k_f
        self.yaw_row = allocation_matrix(cfg)[5]
        self.max_yaw_torque = max_yaw_torque(cfg, rotor_limits)
        pad_offset = model.pad_offset.cpu().numpy().astype(float)
        self.yaw_lever = float(np.linalg.norm(pad_offset[:2]))
        self.normal = model.wall_normal_vector.cpu().numpy().astype(float) if torch.is_tensor(model.wall_normal_vector) \
            else np.asarray(model.wall_normal_vector, dtype=float)
        along = np.cross([0.0, 0.0, 1.0], self.normal)
        self.horizontal = along / max(np.linalg.norm(along), 1e-9)
        self.arm_direction = pad_offset / np.linalg.norm(pad_offset)
        self.yaw_forget = np.exp(-self.dt / yaw_time_constant)
        self.min_arm_cos = np.cos(np.radians(max_arm_angle))
        self.yaw_out = 1.0 - saturation_margin       #yaw use at which the rotors are out of yaw

        self.sum_gg = 0.0
        self.sum_gy = 0.0
        self.bias = np.zeros(6)
        self.unexplained_scale = None   #the usual size of the residual off the direction of g (running RMS)
        self.contact_steps = 0
        self.model_mu = float(model.friction_mu)    #the model's sliding friction / normal force (implied mu), averaged while sliding
        self.mu_weight = 0.0
        self.sum_xx = 0.0                   #yaw factor fit: expected (x) and spent (y) yaw use while sliding
        self.sum_xy = 0.0
        self.yaw_factor = 1.0
        self.yaw_use = 0.0                  #the rotors' yaw torque / the most at hover, last step
        self.yaw_lost = False               #whether the last step was skipped for running out of yaw, for the logs
        self.logged_yaw_factor = 1.0
        self.updated = False        #whether the last update changed theta (sliding), for the logs
        self.pending = None
        model.set_friction_scale(self.theta)

    def start(self, previous_state, rotor_speeds, state):
        #This step's data: the state at the last MPC step, the rotor speeds the motors ran at since (mean thrust / k_f),
        #and the state now
        self.pending = (previous_state, rotor_speeds, state)

    def update(self):
        #Updates theta from the data given to start() (does nothing if there is none). Returns theta.
        if self.pending is None:
            return self.theta
        previous_state, rotor_speeds, state = self.pending
        self.pending = None
        self.updated = False
        if not (np.all(np.isfinite(previous_state)) and np.all(np.isfinite(state))):
            return self.theta

        model = self.model
        with torch.no_grad():
            x_previous = torch.as_tensor(previous_state, dtype=torch.float32).unsqueeze(0)
            x_now = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            speeds = torch.as_tensor(rotor_speeds, dtype=torch.float32).unsqueeze(0)
            scale_used = float(model.friction_scale)
            predicted, R, info = model.propagate_state(x_previous, speeds)

            #How the wrench changes per unit of friction scale: the learned friction, summed over the pad's nodes
            friction, offsets = info["friction_learned"][0], info["node_offsets"][0]
            g = torch.cat([friction.sum(0), torch.linalg.cross(offsets, friction, dim=-1).sum(0) / self.lever])

            #The wrench the model is missing: the measured velocity and rate changes it didn't predict
            J_world = R[0] @ model.I_body @ R[0].T
            residual = torch.cat([model.mass * (x_now[0, 3:6] - predicted[0, 3:6]),
                                  J_world @ (x_now[0, 10:13] - predicted[0, 10:13]) / self.lever]) / self.dt

            #The model's friction yaw torque at full scale (its sign is the way the rotors have to push back)
            friction_yaw = float(torch.linalg.cross(offsets, friction, dim=-1).sum(0)[2])

            normal_force = float(info["F_n"][0])
            pad_gap = float(model.get_wall_distances(x_now)[0][0])
            slide_speed = min(self.pad_slide_speed(x_previous), self.pad_slide_speed(x_now))
            _, pad_velocity, _ = model.get_pad_values(x_now)
            arm = quat_to_rot_matrix(x_now[:, 6:10])[0].numpy().astype(float) @ self.arm_direction
        g, residual = g.numpy().astype(float), residual.numpy().astype(float)

        #The rotors' yaw torque (body z, ~ vertical in contact), and how far the arm has turned off the wall normal
        #(horizontal angle)
        rotor_yaw = float(self.yaw_row @ (self.k_f * np.asarray(rotor_speeds, dtype=float) ** 2))
        self.yaw_use = abs(rotor_yaw) / self.max_yaw_torque
        arm_horizontal = np.array([arm[0], arm[1], 0.0])
        into_wall = -np.array([self.normal[0], self.normal[1], 0.0])
        arm_cos = arm_horizontal @ into_wall / max(np.linalg.norm(arm_horizontal) * np.linalg.norm(into_wall), 1e-9)

        self.contact_steps = self.contact_steps + 1 if normal_force > self.min_normal_force else 0
        rotor_pinned = np.any((rotor_speeds < self.speed_band[0]) | (rotor_speeds > self.speed_band[1]))
        sliding = self.contact_steps > self.settle_steps and slide_speed > self.min_slide_speed
        if sliding:
            #The model's friction per newton: a plain average of the sliding steps until there's a time constant's
            #worth, then the moving average
            self.mu_weight = self.forget * self.mu_weight + 1.0
            self.model_mu += (np.linalg.norm(g[:3]) / normal_force - self.model_mu) / self.mu_weight

            #The yaw factor: the yaw use the rotors spend against the friction (y) fit on the use the yaw limit's formula
            #expects here (x), both as shares of the most yaw torque. Pulled toward 1 like theta, never below 1.
            velocity = pad_velocity[0].numpy().astype(float)
            along_wall = velocity - (velocity @ self.normal) * self.normal
            horizontal_share = abs(along_wall @ self.horizontal) / max(np.linalg.norm(along_wall), 1e-9)
            x = self.theta * self.model_mu * normal_force * self.yaw_lever * horizontal_share / self.max_yaw_torque
            y = -rotor_yaw * np.sign(friction_yaw) / self.max_yaw_torque
            self.sum_xx = self.yaw_forget * self.sum_xx + x * x
            self.sum_xy = self.yaw_forget * self.sum_xy + x * y
            fit = (self.sum_xy + self.prior_weight) / (self.sum_xx + self.prior_weight)
            self.yaw_factor = float(np.clip(fit, 1.0, self.limits[1]))

        was_yaw_lost = self.yaw_lost
        self.yaw_lost = sliding and (self.yaw_use >= self.yaw_out or arm_cos < self.min_arm_cos)

        #To events.csv: where it starts skipping for running out of yaw, and the yaw factor whenever it moves by 0.05
        if self.yaw_lost and not was_yaw_lost:
            arm_angle = np.degrees(np.arccos(np.clip(arm_cos, -1, 1)))
            log_event("yaw_lost", f"yaw use {self.yaw_use:.2f}, arm {arm_angle:.0f} deg off the wall normal - theta held "
                                  "until yaw is back")
        if abs(self.yaw_factor - self.logged_yaw_factor) >= 0.05:
            log_event("yaw_factor", f"{self.yaw_factor:.2f} (yaw use {self.yaw_use:.2f}) - yaw limit mu "
                                    f"{self.friction_coefficient:.3f} = theta {self.theta:.3f} x model mu {self.model_mu:.3f} x {self.yaw_factor:.2f}")
            self.logged_yaw_factor = self.yaw_factor
        if pad_gap > self.off_wall_gap:
            self.bias = self.bias_forget * self.bias + (1.0 - self.bias_forget) * residual
        elif sliding and not rotor_pinned and not self.yaw_lost:
            y = residual - self.bias + scale_used * g
            gg = g @ g + 1e-9
            unexplained = np.linalg.norm(y - (g @ y) / gg * g)
            if self.unexplained_scale is None:
                self.unexplained_scale = max(unexplained, np.sqrt(gg))
            cutoff = self.outlier_factor * self.unexplained_scale
            #The usual size follows every step, an outlier counted at the cutoff: a lasting rise in the residual (a
            #sticking pad, a stiffer wall) raises it in ~0.2 s instead of locking the estimator out for good
            self.unexplained_scale = np.sqrt(self.forget * self.unexplained_scale ** 2
                                             + (1.0 - self.forget) * min(unexplained, cutoff) ** 2)
            if unexplained < cutoff:
                self.sum_gg = self.forget * self.sum_gg + gg
                self.sum_gy = self.forget * self.sum_gy + g @ y
                fit = (self.sum_gy + self.prior_weight * self.initial) / (self.sum_gg + self.prior_weight)
                fit = np.clip(fit, self.theta - self.max_step, self.theta + self.max_step)
                self.theta = float(np.clip(fit, *self.limits))
                self.updated = True

        model.set_friction_scale(self.theta)
        return self.theta

    @property
    def friction_coefficient(self):
        #The mu the yaw limit sizes the normal force with: theta x the model's, raised by the yaw factor
        return self.theta * self.model_mu * self.yaw_factor

    def pad_slide_speed(self, state):
        #The pad's speed along the wall, m/s
        _, pad_velocity, _ = self.model.get_pad_values(state)
        n = self.model.wall_normal_vector
        return float(torch.linalg.norm(pad_velocity[0] - (pad_velocity[0] @ n) * n))
