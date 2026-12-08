"""Retarget the side grasp and vertical toss from the seeded Tower demonstration."""
import numpy as np

from embodied_project.controllers.kinematics import ArmKinematics
from embodied_project.controllers.tower_waypoints import TOWER
from embodied_project.controllers.trajectory import JointTrajectory

# Settled green center in the fixed-seed reference demonstration, in world metres.
REFERENCE_CENTER = np.array([0.23873137, -0.02759863, 0.015])


class TowerGeometry:
    def __init__(self, urdf_path, base):
        self.arm = ArmKinematics(urdf_path, base)
        self.shoulder = (base @ self.arm.origins[0])[:3, 3]
        grasp = self.arm.gripper(TOWER[3][2])
        self.cube_in_gripper = grasp[:3, :3].T @ (REFERENCE_CENTER - grasp[:3, 3])

    def _position(self, q):
        pose = self.arm.gripper(q)
        return pose[:3, 3] + pose[:3, :3] @ self.cube_in_gripper

    def trajectory(self, center, seed, *, radial_m=0., height_m=0., pitch_rad=0.,
                   lift_radial_m=0., lift_pitch_delta=0., roll_delta=0., tangent_m=0.):
        # Rotate the approach about the shoulder, then solve the radial reach for
        # each manipulation waypoint while preserving side-grasp pitch and roll.
        nominal = REFERENCE_CENTER[:2] - self.shoulder[:2]
        radial = center[:2] - self.shoulder[:2]
        yaw = np.arctan2(radial[1], radial[0]) - np.arctan2(nominal[1], nominal[0])
        direction = radial / np.linalg.norm(radial)
        # Closing the moving jaw pushes the stack outward. Bias the gripper
        # 8 mm toward the base, calibrated on development layouts.
        distance = np.linalg.norm(radial) - np.linalg.norm(nominal) - 0.008
        phases = []
        for index, (row, phase, angles, duration) in enumerate(TOWER):
            q = np.array(angles)
            q[0] -= yaw
            if index >= 2:
                reach = distance + radial_m + (lift_radial_m if index >= 4 else 0.)
                target = self._position(q) + np.r_[reach * direction, height_m]
                if tangent_m:
                    target[:2] += tangent_m * np.array([-direction[1], direction[0]])
                q[4] += roll_delta
                q[3] += pitch_rad + (lift_pitch_delta if index >= 4 else 0.)
                q = self._reach(q, target)
            if index == len(TOWER) - 1:
                duration += 65
            phases.append((row, phase, q, duration))
        return JointTrajectory(seed, 0.78, tuple(phases))

    def _reach(self, reference, target):
        q = reference.copy()
        pitch = sum(q[1:4])

        def pose(angles):
            q[:3] = angles
            q[3] = pitch - sum(angles[1:3])
            return self._position(q)

        angles = reference[:3].copy()
        for _ in range(32):
            position = pose(angles)
            error = target - position
            if np.linalg.norm(error) < 0.0001:
                break
            jac = np.column_stack([(pose(angles + d) - position) / 0.0001 for d in np.eye(3) * 0.0001])
            change = np.linalg.lstsq(jac, error, rcond=0.001)[0]
            angles += change / max(1, np.max(np.abs(change)) / 0.12)
        pose(angles)
        # Near the workspace boundary the servo can only execute in-limit targets.
        return np.clip(q, *self.arm.limits)


class TowerTeacher(TowerGeometry):
    def __init__(self, robot):
        base = robot.articulation.get_root_pose().to_transformation_matrix().astype(float)
        super().__init__(robot.config.urdf_path, base)

    def feedback_actions(self, env, initial, trajectory, *, cushion_m=0.0):
        """Use current contacts and cube motion to gate the lift and aim the catch."""
        action = initial.copy()
        cube_start = env.green_cube.pose.p.copy()
        grasp_offset = np.zeros(2)
        vertical_offset = 0.
        for index, (row, phase, angles, duration) in enumerate(trajectory.phases):
            start = trajectory.phases[index - 1][2] if index else action[row].copy()
            steady_grip = 0
            if phase == "上颠":
                launch_xy = env.green_cube.pose.p[:2].copy()
                catch_xy = np.zeros(2)
            for step in range(1, duration + 1):
                mix = min(1., step / (duration * trajectory.ramp))
                q = start + mix * (angles - start)
                green = env.green_cube.pose.p
                red = env.red_cube.pose.p
                if phase == "夹紧底块":
                    drift = green[:2] - cube_start[:2]
                    grasp_offset = np.clip(-0.45 * drift, -0.005, 0.005)
                    steady_grip = steady_grip + 1 if self._grip_aligned(env, red, green) else 0
                offset = grasp_offset.copy()
                if phase == "上颠":
                    offset -= np.clip(0.7 * (green[:2] - launch_xy), -0.008, 0.008)
                if phase in ("回落接块", "接稳"):
                    vertical_offset *= 0.8
                    if env.air_steps and env.stage != "catch":
                        velocity = env.red_body.linear_velocity
                        gap = max(0., red[2] - green[2] - 2 * env.task_config.cube_half_size_m)
                        flight_time = (velocity[2] + np.sqrt(velocity[2]**2 + 2 * 9.81 * gap)) / 9.81
                        intercept = red[:2] + velocity[:2] * min(0.12, flight_time)
                        catch_xy = np.clip(0.5 * (intercept - green[:2]), -0.008, 0.008)
                        if cushion_m and flight_time < env.sim_config.control_dt_s:
                            vertical_offset = np.clip(velocity[2] * 0.012, -cushion_m, 0.)
                    offset += catch_xy
                if np.any(offset) or vertical_offset:
                    q = self._reach(q, self._position(q) + np.r_[offset, vertical_offset])
                action[row] = q
                yield phase, action
            if phase == "夹紧底块" and steady_grip < 3:
                for _ in range(24):
                    aligned = self._grip_aligned(env, env.red_cube.pose.p, env.green_cube.pose.p)
                    steady_grip = steady_grip + 1 if aligned else 0
                    if steady_grip >= 3:
                        break
                    yield phase, action
                else:
                    return

            if phase == "保持" and env.stage != "ready":
                for _ in range(32):
                    yield phase, action
                    if env.stage == "ready":
                        break
                else:
                    return

    @staticmethod
    def _grip_aligned(env, red, green):
        contacts = env._contact_pairs()
        return (all({finger, env.green_cube} in contacts for finger in env.fingers)
                and np.linalg.norm(red[:2] - green[:2]) < env.task_config.cube_half_size_m)
