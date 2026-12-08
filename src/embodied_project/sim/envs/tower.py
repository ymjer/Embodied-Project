"""Lift a preassembled tower by its green base, then toss and catch the red cube."""
from dataclasses import dataclass

import numpy as np

from .placement import PlacementEnv, PlacementConfig
from embodied_project.rig import CENTER_CELL
from embodied_project.sim.layout import sample_region
from embodied_project.sim.scene.cubes import reset_cube


@dataclass(frozen=True)
class TowerTaskConfig(PlacementConfig):
    max_episode_steps: int | None = 700
    success_hold_steps: int = 20
    lift_clearance_m: float = 0.03
    max_lateral_shift_m: float = 0.02
    minimum_toss_gap_m: float = 0.008

    def __post_init__(self):
        super().__post_init__()
        if min(self.lift_clearance_m, self.max_lateral_shift_m, self.minimum_toss_gap_m) <= 0:
            raise ValueError("Tower lift clearance, lateral tolerance and toss gap must be positive")


class TowerEnv(PlacementEnv):
    episode_milestones = ("grip", "lift", "flight")
    start_cell = CENTER_CELL
    stacked_start = True
    config_type = TowerTaskConfig
    task_id = "tower"
    requires_settled_release = False
    prompt = "Lift the preassembled tower by its green base, then toss and catch red on green."

    def _load_task_assets(self):
        super()._load_task_assets()
        links = {link.name: link.entity for link in self.robots["right"].articulation.links}
        self.fingers = {links["gripper_link"], links["moving_jaw_so101_v1_link"]}

    def _reset_task(self, region=None):
        cfg = self.task_config
        xmin, xmax, ymin, ymax = self.start_cell
        radius = max(self._radii(cfg))
        low = np.array([xmin, ymin]) + radius
        high = np.array([xmax, ymax]) - radius
        xy = self.np_random.uniform(low, high) if region is None else sample_region(self.np_random, low, high, region)
        half = cfg.cube_half_size_m
        reset_cube(self.green_cube, self.green_body, xy, half, yaw_deg=cfg.green_initial_yaw_deg)
        reset_cube(self.red_cube, self.red_body, xy, half, yaw_deg=cfg.cube_initial_yaw_deg, support_height=2 * half)
        self.stage = "pick"
        self.failure_reason = ""
        self.lift_origin = xy
        self._success_streak = 0
        self.lift_hold_steps = 0
        self.air_steps = 0
        self.peak_gap = 0.0
        self.launch_upward = False
        self.hold_reference = None
        self.catch_stable = False

    def _simulate(self, steps):
        # A flight can begin and end between two 20 Hz control observations.
        if self.stage not in ("ready", "flight", "catch"):
            return super()._simulate(steps)
        self.catch_stable = True
        for _ in range(steps):
            super()._simulate(1)
            if self.stage != "failed":
                self._observe_toss()

    def _observe_toss(self):
        contacts = self._contact_pairs()
        green = self.green_cube.pose.to_transformation_matrix()
        red = self.red_cube.pose.to_transformation_matrix()
        support = frozenset((self.green_cube, self.red_cube))
        checks = (
            ("lost_base_grip", all({self.green_cube, finger} in contacts for finger in self.fingers)),
            ("red_contact", not any(self.red_cube in pair and pair != support for pair in contacts)),
            ("insufficient_clearance", self._above_table(green) >= self.task_config.lift_clearance_m),
            ("lateral_shift", np.linalg.norm(green[:2, 3] - self.toss_origin) <= self.task_config.max_lateral_shift_m),
        )
        self.failure_reason = ",".join(name for name, passed in checks if not passed)
        if self.failure_reason:
            self.stage = "failed"
            return
        if support not in contacts:
            if self.stage == "catch":
                self.stage = "failed"
                self.failure_reason = "lost_catch"
                return
            if self.air_steps == 0:
                self.launch_upward = self.red_body.linear_velocity[2] > 0
            self.air_steps += 1
            top_of_green = green[2, 3] + self.task_config.cube_half_size_m * np.abs(green[2, :3]).sum()
            gap = self._above_table(red) - top_of_green
            self.peak_gap = max(self.peak_gap, float(gap))
            if self.launch_upward and self.peak_gap >= self.task_config.minimum_toss_gap_m:
                self.stage = "flight"
        elif self.stage == "flight":
            self.stage = "catch"
            self.hold_reference = None
        elif self.stage == "ready":
            self.air_steps = 0
            self.peak_gap = 0.0
        if self.stage == "catch":
            held = self._poses_held(red, green)
            self.catch_stable = self.catch_stable and held

    def _poses_held(self, red, green):
        # Compare to the start of the hold so gradual drift cannot count as stable.
        if self.hold_reference is not None:
            for pose, ref in zip((red, green), self.hold_reference):
                translation = np.linalg.norm(pose[:3, 3] - ref[:3, 3])
                cos_angle = (np.trace(ref[:3, :3].T @ pose[:3, :3]) - 1) / 2
                if translation > 0.002 or cos_angle < np.cos(np.deg2rad(4)):
                    break
            else:
                return True
        self.hold_reference = (red.copy(), green.copy())
        return False

    def _above_table(self, transform):
        return transform[2, 3] - self.task_config.cube_half_size_m * np.abs(transform[2, :3]).sum()

    def _placement(self, red, green, contacts):
        cfg = self.task_config
        support = frozenset((self.red_cube, self.green_cube))
        ground = self.tabletop.ground
        on_table = {self.green_cube, ground} in contacts
        touching_red = any(self.red_cube in pair and pair != support and ground not in pair for pair in contacts)
        holding_base = all({self.green_cube, finger} in contacts for finger in self.fingers)
        offset = np.linalg.norm(red[:2, 3] - green[:2, 3])
        height = red[2, 3] - green[2, 3]
        intact = (support in contacts and offset < cfg.cube_half_size_m
                  and abs(height - 2 * cfg.cube_half_size_m) < 0.005)
        clearance = self._above_table(green)
        in_goal = self._in_cell(green, CENTER_CELL) and self._in_cell(red, CENTER_CELL)
        if self.stage in ("pick", "hold") and self._elapsed_steps > 0:
            self.failure_reason = ",".join(name for name, passed in (
                ("broken_stack", intact),
                ("lateral_shift", np.linalg.norm(green[:2, 3] - self.lift_origin) <= cfg.max_lateral_shift_m),
            ) if not passed)
            if self.failure_reason:
                self.stage = "failed"
                self.lift_hold_steps = 0
            elif holding_base and not touching_red and clearance >= cfg.lift_clearance_m:
                self.stage = "hold"
                self.lift_hold_steps = self.lift_hold_steps + 1 if self._poses_held(red, green) else 0
                if self.lift_hold_steps >= cfg.success_hold_steps:
                    self.stage = "ready"
                    self.toss_origin = green[:2, 3].copy()
            else:
                self.stage = "pick"
                self.lift_hold_steps = 0

        caught = self.stage == "catch" and intact and self.catch_stable
        metrics = dict(center_offset_m=float(offset), stack_supported=on_table and support in contacts,
                       stage=self.stage, clearance_m=float(clearance), in_target=in_goal,
                       tower_intact=intact, base_held=holding_base, touching_red=touching_red,
                       lift_hold_steps=self.lift_hold_steps, peak_toss_gap_m=self.peak_gap,
                       air_time_s=self.air_steps * self.sim_config.sim_dt_s, failure_reason=self.failure_reason)
        metrics["grip"] = bool(holding_base and intact and not touching_red)
        metrics["lift"] = self.stage in ("ready", "flight", "catch")
        metrics["flight"] = bool(self.launch_upward and self.peak_gap >= cfg.minimum_toss_gap_m)
        if self.stage == "catch":
            metrics["stable"] = self.catch_stable
        return caught, metrics
