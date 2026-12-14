import json

import numpy as np


class Trajectory_Generator:
    def __init__(self, Wind_range, wall_yaw_range, Ref_traj_dt):
        #Range of the wind speed magnitude (m/s)
        self.Wind_min = Wind_range[0]
        self.Wind_max = Wind_range[1]

        #Range of the wall's yaw angle (rotation of the wall about the vertical axis)
        self.min_wall_yaw = wall_yaw_range[0]
        self.max_wall_yaw = wall_yaw_range[1]

        #Time step of the coarse reference trajectory
        self.Ref_traj_dt = Ref_traj_dt


    def set_pad_offset(self, pad_offset):
        self.pad_offset = np.asarray(pad_offset, dtype=float)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def min_jerk(self, start, end, num_steps):
        #Smooth move from start to end: zero velocity and acceleration at both ends
        #start, end: (3,) positions or scalars.  Returns (num_steps, 3) or (num_steps, 1)
        s = np.linspace(0.0, 1.0, num_steps)[:, None]
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        return start + (end - start) * blend

    def trapezoid(self, distance, speed, ramp_time):
        #Distance travelled vs time for a trapezoidal velocity profile:
        #constant acceleration up to speed, cruise at constant speed, constant deceleration to a stop.
        #The cruise keeps the pad moving (kinetic friction) instead of lingering near zero velocity
        #like a min-jerk profile does, which is where static friction makes the pad stick.
        #Returns the distance at every reference step, from 0 to distance.

        #Short moves never reach full speed
        speed = min(speed, distance / ramp_time)
        cruise_time = distance / speed - ramp_time
        total_time = cruise_time + 2 * ramp_time
        accel = speed / ramp_time

        t = np.arange(0.0, total_time, self.Ref_traj_dt)
        s = np.where(t < ramp_time,
                     0.5 * accel * t**2,                                          # speeding up
                     np.where(t < ramp_time + cruise_time,
                              0.5 * speed * ramp_time + speed * (t - ramp_time),  # cruising
                              distance - 0.5 * accel * (total_time - t)**2))      # slowing down

        #Make sure it ends exactly at the target
        return np.append(s, distance)

    def make_segment(self, positions, forces, contact_flags):
        #Packs one segment into the reference dictionary
        #Velocity comes from differentiating the positions, so it always matches them
        if len(positions) > 1:
            velocities = np.gradient(positions, self.Ref_traj_dt, axis=0)
        else:
            velocities = np.zeros_like(positions)

        segment = {
            "pad_position": positions,                              # (n, 3)
            "pad_velocity": velocities,                             # (n, 3)
            "normal_force": np.asarray(forces).reshape(-1),         # (n,)
            "contact_flag": np.asarray(contact_flags).reshape(-1)   # (n,)
        }
        return segment

    def steps_for(self, time_range):
        #Random duration in time_range, converted to a number of reference steps (at least 2)
        duration = np.random.uniform(time_range[0], time_range[1])
        num_steps = max(int(duration / self.Ref_traj_dt), 2)
        return num_steps

    def wall_direction(self, name):
        #Unit vector in the wall plane: "along" (horizontal) or "up" (vertical)
        index = {"along": 1, "up": 2}[name]
        return self.Wall_rotation_matrix[index]


    # ------------------------------------------------------------------
    # Initial state
    # ------------------------------------------------------------------

    def initilize_state(self, distance_range, yaw_offset_range):
        #Starts the drone hovering at rest, with the pad a random distance from the wall,
        #and the rod pointed at the wall (plus a small random yaw offset)

        #Yaw that points the body x-axis (the rod) into the wall
        heading_into_wall = np.arctan2(-self.Wall_normal_vector[1], -self.Wall_normal_vector[0])
        starting_yaw = heading_into_wall + np.random.uniform(yaw_offset_range[0], yaw_offset_range[1])

        #Yaw-only rotation matrix and quaternion [w, x, y, z]
        R_yaw = np.array([
            [np.cos(starting_yaw), -np.sin(starting_yaw), 0],
            [np.sin(starting_yaw),  np.cos(starting_yaw), 0],
            [0, 0, 1]
        ])
        starting_quaternion = np.array([np.cos(starting_yaw / 2), 0.0, 0.0, np.sin(starting_yaw / 2)])

        #Place the PAD at the chosen distance from the wall, then back out the COM position
        Pad_starting_distance = np.random.uniform(distance_range[0], distance_range[1])
        self.Pad_starting_position = self.Wall_center_point + Pad_starting_distance * self.Wall_normal_vector
        Drone_starting_position = self.Pad_starting_position - R_yaw @ self.pad_offset

        #Starts at rest
        starting_vel = np.zeros(3)
        starting_ang_vel = np.zeros(3)

        #State order the model expects: [pos, vel, quat, ang_vel, vel_prev, ang_vel_prev]
        Starting_state_vector = np.concatenate([Drone_starting_position, starting_vel, starting_quaternion,
                                                starting_ang_vel, starting_vel, starting_ang_vel])

        return Starting_state_vector


    # ------------------------------------------------------------------
    # Segments
    # ------------------------------------------------------------------

    def hold_mode(self, time_range):
        #Hover in place at the starting pad position
        num_steps = self.steps_for(time_range)

        positions = np.tile(self.Pad_starting_position, (num_steps, 1))
        forces = np.zeros(num_steps)
        contact_flags = np.zeros(num_steps)

        return self.make_segment(positions, forces, contact_flags)

    def move_to_wall(self, ref_trajectory, time_range, standoff=0.003, wall_offset=None, max_speed=0.6):
        #Smoothly moves the pad toward the wall, stopping a few mm IN FRONT of it (standoff).
        #Contact is made by the push ramp, so the approach doesn't slam the pad into the wall.
        #wall_offset: where on the wall to go, as a world offset along the wall from the point straight in front of
        #the pad (None = straight in). The move is then slowed if needed so its peak speed stays under max_speed (m/s).
        num_steps = self.steps_for(time_range)
        move_steps = max(int(num_steps * 0.8), 2)
        hold_steps = max(num_steps - move_steps, 1)

        ref_pad_position_initial = ref_trajectory["pad_position"][-1]

        #Point on the wall in front of the pad (moved by wall_offset), backed off by the standoff
        distance_to_wall = self.Wall_normal_vector @ (ref_pad_position_initial - self.Wall_center_point)
        ref_pad_position_final = (ref_pad_position_initial
                                  - distance_to_wall * self.Wall_normal_vector
                                  + standoff * self.Wall_normal_vector)
        if wall_offset is not None:
            ref_pad_position_final = ref_pad_position_final + wall_offset
            #A min-jerk move peaks at 1.875 x its average speed
            distance = np.linalg.norm(ref_pad_position_final - ref_pad_position_initial)
            move_steps = max(move_steps, int(np.ceil(1.875 * distance / max_speed / self.Ref_traj_dt)) + 1)

        #Approach (no contact yet)
        move_positions = self.min_jerk(ref_pad_position_initial, ref_pad_position_final, move_steps)

        #Short settle in front of the wall before pushing
        hold_positions = np.tile(ref_pad_position_final, (hold_steps, 1))

        positions = np.vstack([move_positions, hold_positions])
        forces = np.zeros(len(positions))
        contact_flags = np.zeros(len(positions))

        return self.make_segment(positions, forces, contact_flags)

    def touch_wall(self, ref_trajectory, duration, contact_radius):
        #Closes the standoff gap until the pad's contact sphere just touches the wall. No force and no contact flag
        #yet, so the flag and the force ramp (push_ramp) start when the reference pad actually reaches the wall.
        #Fixed duration, not a random one: drawing a random number here would shift every later draw, so the same
        #seed would no longer give the same scenario as before.
        num_steps = max(int(round(duration / self.Ref_traj_dt)), 2)

        ref_pad_position_initial = ref_trajectory["pad_position"][-1]
        distance_to_wall = self.Wall_normal_vector @ (ref_pad_position_initial - self.Wall_center_point)
        ref_pad_position_final = ref_pad_position_initial - (distance_to_wall - contact_radius) * self.Wall_normal_vector

        positions = self.min_jerk(ref_pad_position_initial, ref_pad_position_final, num_steps)
        return self.make_segment(positions, np.zeros(num_steps), np.zeros(num_steps))

    def push_ramp(self, ref_trajectory, time_range, force_range=(0.5, 1.0), contact_depth=0.002):
        #Starting from the pad touching the wall (touch_wall), smoothly ramps the normal force from 0 to the push force.
        #The position target ends slightly behind the wall surface (contact_depth); during contact
        #the MPC only tracks the in-plane position, so this mostly matters for the baseline controller.
        num_steps = self.steps_for(time_range)

        #One push force for the whole contact phase
        self.push_force = np.random.uniform(force_range[0], force_range[1])

        ref_pad_position_initial = ref_trajectory["pad_position"][-1]
        distance_to_wall = self.Wall_normal_vector @ (ref_pad_position_initial - self.Wall_center_point)
        ref_pad_position_final = (ref_pad_position_initial
                                  - distance_to_wall * self.Wall_normal_vector
                                  - contact_depth * self.Wall_normal_vector)

        positions = self.min_jerk(ref_pad_position_initial, ref_pad_position_final, num_steps)
        forces = self.min_jerk(0.0, self.push_force, num_steps).reshape(-1)
        contact_flags = np.ones(num_steps)

        return self.make_segment(positions, forces, contact_flags)

    def hold_force(self, ref_trajectory, time_range):
        #Holds the pad still on the wall at the push force
        num_steps = self.steps_for(time_range)

        positions = np.tile(ref_trajectory["pad_position"][-1], (num_steps, 1))
        forces = np.full(num_steps, self.push_force)
        contact_flags = np.ones(num_steps)

        return self.make_segment(positions, forces, contact_flags)

    def slide_line(self, ref_trajectory, direction, distance_range=(0.10, 0.15),
                   speed_range=(0.05, 0.10), ramp_time=0.3):
        #Slides the pad in a straight line on the wall at the push force, with a trapezoidal
        #speed profile. direction: "along" (horizontal) or "up" (vertical). The sign is random,
        #so "up" can also slide down.
        distance = np.random.uniform(distance_range[0], distance_range[1])
        speed = np.random.uniform(speed_range[0], speed_range[1])
        sign = np.random.choice([-1.0, 1.0])
        line_direction = sign * self.wall_direction(direction)

        ref_pad_position_initial = ref_trajectory["pad_position"][-1]
        s = self.trapezoid(distance, speed, ramp_time)
        positions = ref_pad_position_initial + s[:, None] * line_direction

        forces = np.full(len(positions), self.push_force)
        contact_flags = np.ones(len(positions))

        return self.make_segment(positions, forces, contact_flags)

    def draw_circle(self, ref_trajectory, time_range, radius_range=(0.1, 0.2)):
        #Slides the pad around one circle on the wall while holding the push force
        num_steps = self.steps_for(time_range)
        radius = np.random.uniform(radius_range[0], radius_range[1])

        ref_pad_position_initial = ref_trajectory["pad_position"][-1]

        #Starting point in the wall frame: [out of wall, along wall, up the wall]
        wall_frame_initial_position = self.Wall_rotation_matrix @ (ref_pad_position_initial - self.Wall_center_point)

        #Circle center is one radius above the start, so the circle begins exactly at the start point
        circle_center = wall_frame_initial_position + np.array([0.0, 0.0, radius])

        #Angle goes from -90 deg (bottom of the circle = start point) once around,
        #with a min-jerk profile so it starts and stops smoothly
        theta = self.min_jerk(-np.pi / 2, 3 * np.pi / 2, num_steps).reshape(-1)

        circle_positions = np.zeros((num_steps, 3))
        circle_positions[:, 0] = wall_frame_initial_position[0]              # same depth as the start
        circle_positions[:, 1] = circle_center[1] + radius * np.cos(theta)   # along the wall
        circle_positions[:, 2] = circle_center[2] + radius * np.sin(theta)   # up the wall

        #Back to the world frame
        positions = self.Wall_center_point + (self.Wall_rotation_matrix.T @ circle_positions.T).T

        forces = np.full(num_steps, self.push_force)
        contact_flags = np.ones(num_steps)

        return self.make_segment(positions, forces, contact_flags)

    def load_drawn_path(self, drawn_path):
        #A path drawn with draw_trajectory.html: its slide speed and its strokes, each an array of [right, up] in m
        #seen from the drone looking at the wall, from the wall center point. Each point's time and pen pressure are
        #saved too, unused so far.
        with open(drawn_path) as file:
            drawing = json.load(file)
        strokes = [np.asarray(stroke, dtype=float)[:, :2] for stroke in drawing["strokes"]]
        return float(drawing.get("slide_speed", 0.08)), strokes

    def wall_point(self, right, up):
        #World offset of a point on the wall, right and up as seen from the drone facing the wall
        #("along" points to the drone's left)
        return -right * self.wall_direction("along") + up * self.wall_direction("up")

    def offset_to(self, ref_trajectory, right, up):
        #In-plane offset from the point on the wall straight in front of the pad to the wall point (right, up), for
        #move_to_wall's wall_offset
        pad = ref_trajectory["pad_position"][-1]
        in_front = pad - (self.Wall_normal_vector @ (pad - self.Wall_center_point)) * self.Wall_normal_vector
        return self.Wall_center_point + self.wall_point(right, up) - in_front

    def follow_stroke(self, ref_trajectory, stroke, speed, ramp_time=0.3, smoothing=0.01, spacing=0.001):
        #Slides the pad along one stroke drawn with draw_trajectory.html, at the push force, starting from where the
        #pad is (the stroke's first point: the approach flies there).
        #The stroke is resampled every `spacing` m, smoothed with a moving average `smoothing` m wide (hand jitter,
        #sharp corners), and flown at `speed` with a trapezoidal speed profile (like slide_line), so how fast it was
        #drawn doesn't matter.
        points = stroke - stroke[0]

        #Resampled evenly along the stroke (repeated points dropped first). A dot (no length) is a hold in place.
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        points = np.vstack([points[:1], points[1:][steps > 1e-6]])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        if arc[-1] < 1e-3:
            return self.hold_force(ref_trajectory, time_range=[0.5, 0.5])
        even = np.linspace(0.0, arc[-1], max(int(arc[-1] / spacing), 2) + 1)
        points = np.column_stack([np.interp(even, arc, points[:, i]) for i in range(2)])

        #Smoothed, with the ends held where they are (padded with copies of the end points)
        half_window = max(int(smoothing / spacing / 2), 1)
        if len(points) > 2 * half_window + 1:
            kernel = np.ones(2 * half_window + 1) / (2 * half_window + 1)
            padded = np.pad(points, ((half_window, half_window), (0, 0)), mode="edge")
            points = np.column_stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(2)])
            points[0] = 0.0

        #Flown at constant speed along the smoothed stroke
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        s = self.trapezoid(arc[-1], speed, ramp_time)
        right = np.interp(s, arc, points[:, 0])
        up = np.interp(s, arc, points[:, 1])

        #To the world frame
        ref_pad_position_initial = ref_trajectory["pad_position"][-1]
        positions = ref_pad_position_initial + self.wall_point(right[:, None], up[:, None])

        forces = np.full(len(positions), self.push_force)
        contact_flags = np.ones(len(positions))

        return self.make_segment(positions, forces, contact_flags)

    def follow_drawn_path(self, ref_trajectory, drawn_path, pad_contact_radius, hop_distance=0.05):
        #All the strokes of a drawing, starting with the pad pushing on the first stroke's first point. Each stroke:
        #settle, slide along it, settle. Between strokes (where the pen was lifted) the pad lets go of the wall, backs
        #off hop_distance (m), flies to in front of the next stroke's first point and touches and pushes there again.
        speed, strokes = self.load_drawn_path(drawn_path)
        segments = []
        last = ref_trajectory
        for k, stroke in enumerate(strokes):
            if k > 0:
                segments.append(self.release(last, time_range=[1.0, 1.0], backoff_distance=hop_distance))
                segments.append(self.move_to_wall(segments[-1], time_range=[1.0, 1.0],
                                                  standoff=pad_contact_radius + 0.005,
                                                  wall_offset=self.offset_to(segments[-1], *stroke[0])))
                segments.append(self.touch_wall(segments[-1], duration=0.3, contact_radius=pad_contact_radius))
                segments.append(self.push_ramp(segments[-1], time_range=[0.5, 0.5],
                                               force_range=(self.push_force, self.push_force)))
            segments.append(self.hold_force(segments[-1] if segments else last, time_range=[0.5, 0.5]))   # settle
            segments.append(self.follow_stroke(segments[-1], stroke, speed))
            segments.append(self.hold_force(segments[-1], time_range=[0.5, 0.5]))       # settle after stopping
            last = segments[-1]
        return segments

    def release(self, ref_trajectory, time_range, backoff_distance=0.15):
        #Ramps the force back to zero at the wall, then backs the pad away from the wall
        num_steps = self.steps_for(time_range)
        ramp_steps = max(num_steps // 3, 2)
        backoff_steps = max(num_steps - ramp_steps, 2)

        ref_pad_position_initial = ref_trajectory["pad_position"][-1]

        #Force ramp down, still in contact
        ramp_positions = np.tile(ref_pad_position_initial, (ramp_steps, 1))
        ramp_forces = self.min_jerk(self.push_force, 0.0, ramp_steps).reshape(-1)
        ramp_flags = np.ones(ramp_steps)

        #Back off along the wall normal, no contact
        backoff_target = ref_pad_position_initial + backoff_distance * self.Wall_normal_vector
        backoff_positions = self.min_jerk(ref_pad_position_initial, backoff_target, backoff_steps)
        backoff_forces = np.zeros(backoff_steps)
        backoff_flags = np.zeros(backoff_steps)

        positions = np.vstack([ramp_positions, backoff_positions])
        forces = np.concatenate([ramp_forces, backoff_forces])
        contact_flags = np.concatenate([ramp_flags, backoff_flags])

        return self.make_segment(positions, forces, contact_flags)


    # ------------------------------------------------------------------
    # Full trajectory
    # ------------------------------------------------------------------

    def generate_free_flight_trajectory(self, time_range=[2.0, 4.0]):
        self.initial_state = self.initilize_state(distance_range=[0.5, 1.0], yaw_offset_range=[0.0, 0.0])

        num_steps = self.steps_for(time_range)
        positions = np.tile(self.Pad_starting_position, (num_steps, 1))
        forces = np.zeros(num_steps)
        contact_flags = np.zeros(num_steps)
        self.reference_time = np.arange(num_steps) * self.Ref_traj_dt
        trajectory_time_length = self.reference_time[-1]

        self.reference_trajectory = self.make_segment(positions, forces, contact_flags)
        return trajectory_time_length, self.reference_trajectory

    def generate_trajectory(self, scenario="push", force_range=(0.5, 1.0), drawn_path=None):
        #Builds the reference for one scenario:
        #   "push"            approach, push, hold the force still, release        (~5-6 s)
        #   "line_horizontal" approach, push, slide sideways along the wall, release (~6-7 s)
        #   "line_vertical"   approach, push, slide up or down the wall, release     (~6-7 s)
        #   "circle"          approach, push, one circle on the wall, release        (~10-14 s)
        #   "drawn"           fly from in front of the wall center to the first point of the path in drawn_path
        #                     (draw_trajectory.html), push, follow each stroke, lifting off and flying to the next
        #                     stroke between them, release

        #Initial state of the drone (close to the wall so the approach is short)
        self.initial_state = self.initilize_state(distance_range=[0.3, 0.4], yaw_offset_range=[-np.radians(5), np.radians(5)])

        #A drawn path: the approach flies to the path's first point instead of straight in to the wall center
        wall_offset = None
        if scenario == "drawn":
            if drawn_path is None:
                raise ValueError('scenario "drawn" needs drawn_path, the .json saved by draw_trajectory.html')
            wall_offset = self.wall_point(*self.load_drawn_path(drawn_path)[1][0][0])

        #Same start for every scenario: hover, approach, push
        hold_traj = self.hold_mode(time_range=[0.5, 0.5])
        pad_contact_radius = 0.004
        move_traj = self.move_to_wall(hold_traj, time_range=[1.5, 2.0], standoff=pad_contact_radius + 0.005,
                                      wall_offset=wall_offset)
        touch_traj = self.touch_wall(move_traj, duration=0.3, contact_radius=pad_contact_radius)
        push_traj = self.push_ramp(touch_traj, time_range=[0.5, 0.5], force_range=force_range)
        segments = [hold_traj, move_traj, touch_traj, push_traj]

        #Scenario-specific middle
        if scenario == "push":
            segments.append(self.hold_force(segments[-1], time_range=[2.0, 2.0]))

        elif scenario in ("line_horizontal", "line_vertical"):
            direction = "along" if scenario == "line_horizontal" else "up"
            segments.append(self.hold_force(segments[-1], time_range=[0.5, 0.5]))       # settle before sliding
            segments.append(self.slide_line(segments[-1], direction))
            segments.append(self.hold_force(segments[-1], time_range=[0.5, 0.5]))       # settle after stopping

        elif scenario == "circle":
            segments.append(self.draw_circle(segments[-1], time_range=[6.0, 10.0], radius_range=[0.1, 0.2]))

        elif scenario == "drawn":
            segments += self.follow_drawn_path(segments[-1], drawn_path, pad_contact_radius)

        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        #Same end for every scenario: release and back off
        segments.append(self.release(segments[-1], time_range=[1.0, 1.0]))

        self.reference_trajectory = {
            key: np.concatenate([segment[key] for segment in segments], axis=0)
            for key in segments[0]
        }

        #Time of every reference point, and the total length of the trajectory
        num_points = len(self.reference_trajectory["normal_force"])
        self.reference_time = np.arange(num_points) * self.Ref_traj_dt
        trajectory_time_length = self.reference_time[-1]

        return trajectory_time_length, self.reference_trajectory

    def generate_wall_and_wind(self, wind_vector=None, Wall_yaw=None, Wall_center_point=None):
        #One constant wind vector for the whole run (horizontal, random direction and speed)
        if wind_vector is None:
            wind_speed = np.random.uniform(self.Wind_min, self.Wind_max)
            wind_direction = np.random.uniform(0.0, 2 * np.pi)
            wind_vector = wind_speed * np.array([np.cos(wind_direction), np.sin(wind_direction), 0.0])
        self.wind_vector = np.asarray(wind_vector, dtype=float)

        if Wall_yaw is None:
            Wall_yaw = np.random.uniform(self.min_wall_yaw, self.max_wall_yaw)

        #Point on the wall surface (1.5 m up, like the MuJoCo generator)
        if Wall_center_point is None:
            Wall_center_point = np.array([0.0, 0.0, 1.5])
        self.Wall_center_point = np.asarray(Wall_center_point, dtype=float)

        #Outward wall normal (points from the wall into free space)
        self.Wall_normal_vector = np.array([-np.cos(Wall_yaw), -np.sin(Wall_yaw), 0.0])

        #Wall frame axes: out of the wall, horizontal along the wall, up the wall
        along_wall = np.cross(self.Wall_normal_vector, np.array([0.0, 0.0, 1.0]))
        along_wall = along_wall / np.linalg.norm(along_wall)
        up_wall = np.cross(along_wall, self.Wall_normal_vector)

        #From inertial to wall frame (rows are the wall axes)
        self.Wall_rotation_matrix = np.vstack([self.Wall_normal_vector, along_wall, up_wall])

        return self.wind_vector, self.Wall_normal_vector, self.Wall_center_point

    # ------------------------------------------------------------------
    # Sampling the reference at other time steps
    # ------------------------------------------------------------------

    def sample(self, times):
        #Linearly interpolates the coarse reference at any list of times
        #Times past the end hold the last value
        sampled = {}
        for key, values in self.reference_trajectory.items():
            if values.ndim == 1:
                sampled[key] = np.interp(times, self.reference_time, values)
            else:
                columns = [np.interp(times, self.reference_time, values[:, i]) for i in range(values.shape[1])]
                sampled[key] = np.stack(columns, axis=1)

        #The contact flag is an on/off intent, so snap it back to 0 or 1
        sampled["contact_flag"] = np.round(sampled["contact_flag"])
        return sampled

    def interpolate(self, dt):
        #The whole reference resampled at a finer dt (useful for plotting)
        times = np.arange(0.0, self.reference_time[-1] + 1e-9, dt)
        return self.sample(times)

    def get_reference_window(self, current_time, MPC_dt, horizon_length):
        #The N+1 reference points the MPC needs: now, now + MPC_dt, ..., now + N * MPC_dt
        times = current_time + np.arange(horizon_length + 1) * MPC_dt
        return self.sample(times)
