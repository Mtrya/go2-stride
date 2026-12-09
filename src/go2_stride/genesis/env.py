"""Batched Go2 velocity tracking in Genesis World."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from math import isclose, isfinite
from typing import TYPE_CHECKING

import numpy as np
import torch

from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT, default_go2_scene_path
from go2_stride.genesis.height_curriculum import (
    HeightCommandCurriculum,
    HeightCommandCurriculumConfig,
)
from go2_stride.genesis.hip_reward import moving_hip_position_cost
from go2_stride.genesis.perception_noise import (
    HeightScanNoise,
    HeightScanNoiseConfig,
    TerrainEntryRandomization,
    validate_terrain_entry_offset,
)
from go2_stride.genesis.terrain_commands import TerrainManeuvers
from go2_stride.genesis.terrain_rewards import (
    climb_posture_scales,
    climb_terrain_mask,
    feet_stumble_mask,
)
from go2_stride.genesis.turn_entry import TurnEntryCurriculum
from go2_stride.interface import (
    ACTION_SIZE,
    COMMAND_LIMITS,
    COMMAND_MIN,
    OBSERVATION_SIZE,
    ControlConfig,
    joint_targets_torch,
    observation_torch,
    world_to_base_torch,
)
from go2_stride.perception import (
    heading_probe_positions_xy,
    mask_forward_scan,
    scale_height_contrast,
)
from go2_stride.robot import GO2_STANDING_BASE_POS_M, GO2_STANDING_BASE_QUAT_WXYZ

if TYPE_CHECKING:
    from go2_stride.genesis.terrain import TerrainCurriculumConfig


@dataclass(frozen=True)
class VelocityTrackingConfig:
    episode_s: float = 12.0
    command_hold_s: float = 2.0
    command_ranges: tuple[tuple[float, float], ...] | None = None
    command_min_abs_vx_m_s: float = 0.0
    command_min_abs_vy_m_s: float = 0.0
    mix_command_axes: bool = False
    command_mode_weights: tuple[int, int, int, int, int] = (1, 1, 1, 1, 6)
    command_anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    command_anchor_fraction: float = 0.0
    base_height_target_m: float = 0.25
    stand_still: float = 0.0
    hip_pos: float = 0.0
    hip_pos_lateral_scale: float = 0.5
    tracking_linear: float = 1.5
    tracking_linear_error_scale: float = 0.25
    flat_sprint_tracking: float = 0.0
    stop_linear_error_scale: float | None = None
    tracking_yaw: float = 0.8
    stop_yaw_error_scale: float | None = None
    directional_progress: float = 0.0
    upright: float = 0.7
    base_height: float = 3.0
    base_height_loss: str = "square"
    height_command_fraction: float = 0.35
    height_command_max_speed_m_s: float = 0.6
    vertical_velocity: float = 0.4
    sprint_min_forward_m_s: float | None = None
    sprint_base_height_scale: float = 1.0
    sprint_base_height_upward_only: bool = False
    sprint_vertical_velocity_scale: float = 1.0
    climb_upright_scale: float = 1.0
    climb_base_height_scale: float = 1.0
    climb_vertical_velocity_scale: float = 1.0
    climb_relax_rough: bool = False
    climb_min_forward_m_s: float | None = None
    roll_pitch_rate: float = 0.03
    action_rate: float = 0.012
    torque: float = 0.05
    mechanical_power: float = 0.0
    dof_acc: float = 0.0
    feet_stumble: float = 0.0
    feet_stumble_climb_only: bool = False
    foot_air_time: float = 0.4
    stair_hind_clearance: float = 0.0
    obstacle_swing_clearance: float = 0.0
    diagonal_contact: float = 0.1
    flat_forward_diagonal_bonus: float = 0.0
    flat_forward_front_hind_penalty: float = 0.0
    flat_forward_gait_max_m_s: float | None = None
    fall: float = 2.0
    stall_termination_s: float | None = None
    stall_speed_m_s: float = 0.08
    stall_min_command_m_s: float = 0.30
    friction_ratio: tuple[float, float] = (0.75, 1.25)
    foot_slip: float = 0.0
    lateral_stance_penalty: float = 0.0
    pure_yaw_stance_min_rad_s: float | None = None
    penalize_pure_yaw_stance: bool = False
    turn_entry_flat_envs: int = 0
    turn_entry_order: str = "stop-last"
    forward_probe_dropout_probability: float = 0.0
    height_scan_noise: HeightScanNoiseConfig = HeightScanNoiseConfig()
    height_command_curriculum: HeightCommandCurriculumConfig | None = None
    terrain_entry_max_wait_s: float = 0.0
    terrain_entry_max_offset_m: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.forward_probe_dropout_probability <= 1:
            raise ValueError("Forward-probe dropout probability must be in [0, 1]")
        if isinstance(self.height_scan_noise, dict):
            object.__setattr__(
                self, "height_scan_noise", HeightScanNoiseConfig(**self.height_scan_noise)
            )
        if isinstance(self.height_command_curriculum, dict):
            object.__setattr__(
                self,
                "height_command_curriculum",
                HeightCommandCurriculumConfig(**self.height_command_curriculum),
            )
        for value in (self.terrain_entry_max_wait_s, self.terrain_entry_max_offset_m):
            if not isfinite(value) or value < 0:
                raise ValueError(
                    "Terrain entry wait and spawn offset must be finite and nonnegative"
                )
        if not isfinite(self.tracking_linear_error_scale) or self.tracking_linear_error_scale <= 0:
            raise ValueError("Linear tracking squared-error scale must be finite and positive")
        if not isfinite(self.flat_sprint_tracking) or self.flat_sprint_tracking < 0:
            raise ValueError("Flat sprint tracking weight must be finite and nonnegative")
        for axis, stop_scale in (
            ("linear", self.stop_linear_error_scale),
            ("yaw", self.stop_yaw_error_scale),
        ):
            if stop_scale is not None and (not isfinite(stop_scale) or stop_scale <= 0):
                raise ValueError(
                    f"Stop {axis} tracking squared-error scale must be finite and positive"
                )
        if not isfinite(self.stair_hind_clearance) or self.stair_hind_clearance < 0:
            raise ValueError("Stair hind-foot clearance weight must be finite and nonnegative")
        if not isfinite(self.obstacle_swing_clearance) or self.obstacle_swing_clearance < 0:
            raise ValueError("Obstacle swing clearance weight must be finite and nonnegative")
        for value in (self.flat_forward_diagonal_bonus, self.flat_forward_front_hind_penalty):
            if not isfinite(value) or value < 0:
                raise ValueError("Forward contact pattern weights must be finite and nonnegative")
        gait_max = self.flat_forward_gait_max_m_s
        if gait_max is not None and (not isfinite(gait_max) or gait_max < 0.3):
            raise ValueError("The flat forward gait maximum must be finite and at least 0.3 m/s")
        if not isfinite(self.stand_still) or self.stand_still < 0:
            raise ValueError("Stand-still weight must be finite and nonnegative")
        if not isfinite(self.hip_pos) or self.hip_pos < 0:
            raise ValueError("Hip position weight must be finite and nonnegative")
        if not 0 <= self.hip_pos_lateral_scale <= 1:
            raise ValueError("Hip position lateral scale must be in [0, 1]")
        if not isfinite(self.foot_slip) or self.foot_slip < 0:
            raise ValueError("Foot slip weight must be finite and nonnegative")
        if not isfinite(self.lateral_stance_penalty) or self.lateral_stance_penalty < 0:
            raise ValueError("Lateral stance penalty must be finite and nonnegative")
        sprint_min = self.sprint_min_forward_m_s
        if sprint_min is not None and (not isfinite(sprint_min) or sprint_min <= 0):
            raise ValueError("Sprint minimum forward speed must be finite and positive")
        for scale in (self.sprint_base_height_scale, self.sprint_vertical_velocity_scale):
            if not 0 <= scale <= 1:
                raise ValueError("Sprint posture scales must be between zero and one")
        if type(self.sprint_base_height_upward_only) is not bool:
            raise ValueError("Sprint upward-only height relaxation must be a boolean")
        if self.base_height_loss not in ("square", "absolute"):
            raise ValueError("Base height loss must be 'square' or 'absolute'")
        if (
            not isfinite(self.height_command_fraction)
            or not 0 <= self.height_command_fraction <= 1
        ):
            raise ValueError("Height command fraction must be within [0, 1]")
        if (
            not isfinite(self.height_command_max_speed_m_s)
            or self.height_command_max_speed_m_s <= 0
        ):
            raise ValueError("Height command speed limit must be finite and positive")
        for name, weight in (
            ("mechanical power", self.mechanical_power),
            ("joint acceleration", self.dof_acc),
        ):
            if not isfinite(weight) or weight < 0:
                raise ValueError(f"{name} penalty weight must be finite and nonnegative")
        stall_s = self.stall_termination_s
        if stall_s is not None and (not isfinite(stall_s) or stall_s <= 0):
            raise ValueError("Stall termination window must be finite and positive")
        if not isfinite(self.stall_speed_m_s) or self.stall_speed_m_s <= 0:
            raise ValueError("Stall speed threshold must be finite and positive")
        if not isfinite(self.stall_min_command_m_s) or self.stall_min_command_m_s <= 0:
            raise ValueError("Stall command threshold must be finite and positive")
        if self.stall_speed_m_s >= self.stall_min_command_m_s:
            raise ValueError("Stall speed threshold must be below the command threshold")
        for name, scale in (
            ("upright", self.climb_upright_scale),
            ("base height", self.climb_base_height_scale),
            ("vertical velocity", self.climb_vertical_velocity_scale),
        ):
            if not isfinite(scale) or scale < 0:
                raise ValueError(f"Climb {name} scale must be finite and nonnegative")
        if type(self.climb_relax_rough) is not bool:
            raise ValueError("Climb rough relaxation must be a boolean")
        climb_min = self.climb_min_forward_m_s
        if climb_min is not None and (not isfinite(climb_min) or climb_min < 0):
            raise ValueError("Climb minimum forward speed must be finite and nonnegative")
        if not isfinite(self.feet_stumble) or self.feet_stumble < 0:
            raise ValueError("Feet stumble weight must be finite and nonnegative")
        if type(self.feet_stumble_climb_only) is not bool:
            raise ValueError("Climb-only foot stumble must be a boolean")
        yaw_min = self.pure_yaw_stance_min_rad_s
        if yaw_min is not None and not 0 < yaw_min <= COMMAND_LIMITS[2]:
            raise ValueError("Pure-yaw stance threshold must be positive and within the yaw limit")
        if self.penalize_pure_yaw_stance and (yaw_min is None or not self.lateral_stance_penalty):
            raise ValueError(
                "Pure-yaw stance cost needs a yaw threshold and a positive stance weight"
            )
        if type(self.turn_entry_flat_envs) is not int or self.turn_entry_flat_envs < 0:
            raise ValueError("Turn-entry flat environment count must be a nonnegative integer")
        weights = self.command_mode_weights
        if (
            len(weights) != 5
            or any(type(w) is not int or w < 0 for w in weights)
            or not sum(weights)
        ):
            raise ValueError("Expected five nonnegative integer weights with a positive total")
        if not 0 <= self.command_anchor_fraction <= 1:
            raise ValueError("The anchor fraction must lie within [0, 1]")
        for axis, (value, lower) in enumerate(zip(self.command_anchor, COMMAND_MIN, strict=True)):
            if not isfinite(value) or value < lower or (axis and value > -lower):
                raise ValueError(f"Invalid anchor command: {value}")
        if self.command_ranges is not None:
            for axis, (bounds, lower) in enumerate(
                zip(self.command_ranges, COMMAND_MIN, strict=True)
            ):
                low, high = bounds
                if not isfinite(high) or not lower <= low <= high or (axis and high > -lower):
                    raise ValueError(f"Invalid command range: {(low, high)}")

        floors = (self.command_min_abs_vx_m_s, self.command_min_abs_vy_m_s)
        for axis, (name, minimum) in enumerate(
            zip(("longitudinal", "lateral"), floors, strict=True)
        ):
            if not 0 <= minimum <= COMMAND_LIMITS[axis]:
                raise ValueError(f"Minimum {name} command magnitude must be within its limit")
            if not minimum:
                continue
            if self.command_ranges is None:
                raise ValueError(f"A minimum {name} command needs an explicit range")
            low, high = self.command_ranges[axis]
            if low > -minimum or high < minimum:
                raise ValueError(f"The {name} command range must span both signs of the minimum")


@dataclass(frozen=True)
class Transition:
    reward: torch.Tensor
    next_critic_obs: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    tracking_error_sq: torch.Tensor
    fell: torch.Tensor


@dataclass(frozen=True)
class State:
    base_pos: torch.Tensor
    base_quat: torch.Tensor
    base_velocity: torch.Tensor
    base_omega: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor


class Go2VelocityTracking:
    _downhill_courses: bool = False
    _climb_posture_scales: torch.Tensor | None = None
    _probe_dropout_start: torch.Tensor | None = None
    _climb_terrain_mask: torch.Tensor | None = None
    _terrain_maneuvers: TerrainManeuvers | None = None
    _height_curriculum: HeightCommandCurriculum | None = None
    _stall_steps: torch.Tensor | None = None
    _stall_step_limit: int = 0
    _stall_terminated_count: int = 0

    def __init__(
        self,
        num_envs: int,
        control: ControlConfig,
        config: VelocityTrackingConfig,
        terrain_config: TerrainCurriculumConfig | None = None,
        terrain_seed: int = 1,
        *,
        forward_height_probes_m: tuple[tuple[float, float], ...] = (),
        forward_height_contrast_scale: float = 1.0,
    ) -> None:
        import genesis as gs
        import mujoco

        from go2_stride.genesis.terrain import TerrainCurriculum
        from go2_stride.mujoco.terrain import KINDS, ROUGH_KINDS, TERRAIN_SETS

        if config.command_anchor[0] > control.forward_speed_limit_m_s or (
            config.command_ranges is not None
            and config.command_ranges[0][1] > control.forward_speed_limit_m_s
        ):
            raise ValueError("Training commands exceed the configured forward speed limit")
        self.config = config
        self.control = control
        self.num_envs = num_envs
        self.device = gs.device
        self._forward_probes = (
            self._tensor(forward_height_probes_m) if forward_height_probes_m else None
        )
        self._forward_height_contrast_scale = forward_height_contrast_scale
        self._height_scan_noise = None
        if config.height_scan_noise.enabled:
            if self._forward_probes is None:
                raise ValueError("Height scan noise requires forward height probes")
            self._height_scan_noise = HeightScanNoise(
                config.height_scan_noise, num_envs, self.device, terrain_seed + 1
            )
        if config.height_command_curriculum is not None:
            if control.base_height_range_m is None:
                raise ValueError("The height command curriculum needs a base height range")
            self._height_curriculum = HeightCommandCurriculum(
                config.height_command_curriculum,
                standing_target_m=control.standing_height_target_m,
                range_m=control.base_height_range_m,
                num_envs=num_envs,
                period_s=control.period_s,
                device=self.device,
            )
        self.max_episode_steps = round(config.episode_s / control.period_s)
        self.command_steps = round(config.command_hold_s / control.period_s)
        if config.stall_termination_s is not None:
            self._stall_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
            self._stall_step_limit = max(1, round(config.stall_termination_s / control.period_s))
            self._stall_terminated_count = 0
        if self.max_episode_steps < 1 or self.command_steps < 1:
            raise ValueError("Episode and command durations must span at least one control step")
        pause_s = terrain_config.crossing_pause_s if terrain_config is not None else 0.0
        self.crossing_pause_steps = round(pause_s / control.period_s)
        max_wait_steps = round(config.terrain_entry_max_wait_s / control.period_s)
        max_offset_m = config.terrain_entry_max_offset_m
        entry_randomization = bool(max_wait_steps or max_offset_m)
        if config.terrain_entry_max_wait_s and not max_wait_steps:
            raise ValueError("The terrain entry wait must span at least one control step")
        if (
            pause_s
            and not 0 < self.crossing_pause_steps < self.max_episode_steps - self.command_steps
        ):
            raise ValueError(
                "The crossing pause must span at least one step and allow time to resume"
            )
        if (
            max_wait_steps
            and max_wait_steps
            + (self.command_steps + self.crossing_pause_steps if self.crossing_pause_steps else 0)
            >= self.max_episode_steps
        ):
            raise ValueError("Terrain entry wait and crossing pause must leave time to move")
        if terrain_config is None and entry_randomization:
            raise ValueError("Terrain entry randomization requires a terrain curriculum")
        if terrain_config is not None and max_offset_m:
            terrain_parameters, _ = TERRAIN_SETS[terrain_config.course_split]
            validate_terrain_entry_offset(
                max_offset_m, GO2_STANDING_BASE_POS_M[0], terrain_parameters.start_x_m
            )

        scene_file = default_go2_scene_path()
        model = mujoco.MjModel.from_xml_path(str(scene_file))
        substeps = round(control.period_s / model.opt.timestep)
        if substeps < 1 or not isclose(substeps * model.opt.timestep, control.period_s):
            raise ValueError("The control period must be a multiple of the Go2 physics timestep")
        self.scene = gs.Scene(
            show_viewer=False,
            sim_options=gs.options.SimOptions(dt=control.period_s, substeps=substeps),
            rigid_options=gs.options.RigidOptions(
                enable_mujoco_compatibility=True,
                enable_torsional_friction=True,
                enable_rolling_friction=True,
                friction_cone=gs.friction_cone.elliptic,
                impratio=float(model.opt.impratio),
                contact_pruning_tolerance=None,
                integrator=gs.integrator.Euler,
                max_collision_pairs=48,
            ),
        )
        self.scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=1.0))
        self.terrain = (
            TerrainCurriculum(self.scene, num_envs, terrain_config, terrain_seed)
            if terrain_config is not None
            else None
        )
        self._downhill_courses = bool(terrain_config and terrain_config.downhill_fraction)
        if self.terrain is not None and terrain_config.maneuver_fraction:
            kind = self.terrain.kind
            maneuvers = kind.new_tensor([KINDS.index(name) for name in ("ramp", *ROUGH_KINDS)])
            self._terrain_maneuvers = TerrainManeuvers(
                torch.isin(kind, maneuvers) & ~self.terrain.downhill,
                terrain_config.maneuver_fraction,
                self.terrain.start_x_m + 0.15,
                control.period_s,
                terrain_seed,
                stop_s=terrain_config.maneuver_stop_s,
            )
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(
                file=str(scene_file.with_name("go2.xml")), align=False, visualization=False
            )
        )
        self.scene.build(n_envs=num_envs)

        joints = [self.robot.get_joint(name) for name in control.joint_names]
        self.dofs = tuple(joint.dofs_idx_local[0] for joint in joints)
        base = self.robot.get_link("base")
        self.base_idx = base.idx_local
        if base.idx != self.robot.base_link_idx:
            raise ValueError("Expected the pinned Go2's floating body to be its Genesis base link")
        self.feet = tuple(
            self.robot.get_link(f"{leg}_calf").idx_local
            for leg in (
                "FL",
                "FR",
                "RL",
                "RR",
            )
        )

        # Read the MuJoCo motor limits in policy joint order, then apply the same PD controller.
        actuator_ids_by_joint = dict(zip(model.actuator_trnid[:, 0], range(model.nu), strict=True))
        joint_ids = [model.joint(name).id for name in control.joint_names]
        limits = model.actuator_ctrlrange[[actuator_ids_by_joint[index] for index in joint_ids]]
        lower, upper = self._tensor(limits).T.contiguous()
        self.robot.set_dofs_kp([control.kp_nm_per_rad] * ACTION_SIZE, self.dofs)
        self.robot.set_dofs_kv([control.kd_nms_per_rad] * ACTION_SIZE, self.dofs)
        self.robot.set_dofs_force_range(lower, upper, self.dofs)
        self.torque_limit = torch.maximum(lower.abs(), upper.abs())
        self._velocity_reference = 1.0 / control.observation_scales.dof_vel
        self._previous_joint_vel = torch.zeros((num_envs, ACTION_SIZE), device=self.device)

        friction_low, friction_high = config.friction_ratio
        friction = torch.empty(num_envs, 1, device=self.device).uniform_(
            friction_low, friction_high
        )
        self.robot.set_friction_ratio(friction.expand(-1, len(self.feet)).contiguous(), self.feet)

        initial_qpos = self.robot.get_qpos()[0].clone()
        base_qpos = base.joints[0].qs_idx_local
        initial_qpos[base_qpos] = self._tensor(
            (*control.standing_spawn_pos_m, *GO2_STANDING_BASE_QUAT_WXYZ)
        )
        initial_qpos[[joint.qs_idx_local[0] for joint in joints]] = self._tensor(
            control.nominal_joint_pos_rad
        )
        self.initial_qpos = initial_qpos
        self.base_qpos_xyz = base_qpos[:3]
        self.command_min = self._tensor(COMMAND_MIN)
        self.command_limits = self._tensor(control.command_max)
        self._touchdown_command_scale = self._tensor(COMMAND_LIMITS)
        command_mode_totals = tuple(accumulate(config.command_mode_weights))
        self._command_mode_total = command_mode_totals[-1]
        self._command_mode_boundaries = torch.tensor(command_mode_totals[:-1], device=self.device)
        if config.command_ranges is not None:
            self.command_low, self.command_high = self._tensor(config.command_ranges).T
        if config.command_anchor_fraction:
            self.command_anchor = self._tensor(config.command_anchor)
        self.down = self._tensor((0, 0, -1))
        self.commands = torch.zeros(num_envs, 3, device=self.device)
        if control.base_height_range_m is not None:
            self._height_commands_m = self.commands.new_zeros(num_envs)
            self._height_command_crouch = torch.zeros(
                num_envs, dtype=torch.bool, device=self.device
            )
        self.previous_action = torch.zeros(num_envs, ACTION_SIZE, device=self.device)
        self.air_time_s = torch.zeros(num_envs, len(self.feet), device=self.device)
        self._lateral_stance_time_s = None
        if config.lateral_stance_penalty:
            self._lateral_stance_time_s = torch.zeros_like(self.air_time_s)
        if config.pure_yaw_stance_min_rad_s is not None:
            self._pure_yaw_stance_time_s = torch.zeros_like(self.air_time_s)
            self._pure_yaw_command_steps = torch.zeros(2, dtype=torch.long, device=self.device)
            self._pure_yaw_overlong_steps = torch.zeros(
                2, len(self.feet), dtype=torch.long, device=self.device
            )
            self._pure_yaw_velocity_sums = torch.zeros(2, 2, device=self.device)
        self.episode_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        if config.forward_probe_dropout_probability:
            if self._forward_probes is None:
                raise ValueError("Forward-probe dropout requires forward height probes")
            self._probe_dropout_generator = torch.Generator(device=self.device).manual_seed(
                terrain_seed
            )
            self._probe_dropout_start = torch.full_like(self.episode_steps, self.max_episode_steps)
            self._probe_dropout_end = self._probe_dropout_start.clone()
            self._probe_dropout_starts = torch.tensor(
                [round(t / control.period_s) for t in (0.8, 1.1, 1.4, 1.7, 2.0, 2.2)],
                device=self.device,
            )
            self._probe_dropout_durations = torch.tensor(
                [max(1, round(t / control.period_s)) for t in (0.12, 0.30)], device=self.device
            )
        if config.stand_still:
            self._zero_motion_steps = torch.zeros_like(self.episode_steps)
            self._stand_delay_steps = max(1, round(0.24 / control.period_s))
        if config.stand_still or config.hip_pos:
            self._nominal_qpos = self._tensor(control.nominal_joint_pos_rad)
        if config.hip_pos:
            self._hip_indices = tuple(
                index
                for index, name in enumerate(control.joint_names)
                if name.endswith("_hip_joint")
            )
            self._nominal_hip_pos = self._nominal_qpos[list(self._hip_indices)]
        if config.turn_entry_flat_envs:
            flat_envs = (
                torch.arange(num_envs, device=self.device)
                if self.terrain is None
                else (~self.terrain.crossing).nonzero().flatten()
            )
            self.turn_entry = TurnEntryCurriculum(
                flat_envs,
                config.turn_entry_flat_envs,
                config.turn_entry_order,
                control.period_s,
                self.max_episode_steps,
            )
        self._stair_indices = None
        if self.terrain is not None and config.stair_hind_clearance:
            climbing_stairs = (self.terrain.kind == KINDS.index("stairs")) & ~self.terrain.downhill
            self._stair_indices = climbing_stairs.nonzero().flatten()
        self._obstacle_indices = None
        if self.terrain is not None and config.obstacle_swing_clearance:
            obstacle_indices = (self.terrain.kind == KINDS.index("obstacles")).nonzero().flatten()
            if obstacle_indices.numel():
                self._obstacle_indices = obstacle_indices
                self._obstacle_lookahead_m = self._tensor([[0.06], [0.12]])
        if (
            config.foot_slip
            or self._stair_indices is not None
            or self._obstacle_indices is not None
        ):
            self._foot_spheres = tuple(self._foot_sphere(link_index) for link_index in self.feet)
        if config.foot_slip:
            self._previous_foot_support = torch.zeros_like(self.air_time_s, dtype=torch.bool)
        if self._stair_indices is not None:
            self._hind_spheres = self._foot_spheres[2:]
            self._hind_radii_m = self._tensor([sphere.data[0] for sphere in self._hind_spheres])
        if self._obstacle_indices is not None:
            self._foot_radii_m = self._tensor([sphere.data[0] for sphere in self._foot_spheres])
        climb_scales = (
            config.climb_upright_scale,
            config.climb_base_height_scale,
            config.climb_vertical_velocity_scale,
        )
        if self.terrain is not None and (
            climb_scales != (1.0, 1.0, 1.0) or config.feet_stumble_climb_only
        ):
            self._climb_terrain_mask = (
                climb_terrain_mask(
                    self.terrain.kind,
                    self.terrain.kinds,
                    include_rough=config.climb_relax_rough,
                )
                & ~self.terrain.downhill
            )
            self._climb_posture_scales = climb_posture_scales(
                self._climb_terrain_mask, climb_scales
            )
        self._terrain_entry = None
        if entry_randomization:
            eligible = torch.isin(
                self.terrain.kind,
                self.terrain.kind.new_tensor(
                    [KINDS.index(kind) for kind in ("stairs", "obstacles", *ROUGH_KINDS)]
                ),
            )
            eligible[self.terrain.platform_indices] = False
            self._terrain_entry = TerrainEntryRandomization(
                eligible, max_wait_steps, max_offset_m, terrain_seed + 2
            )
        all_envs = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self._reset(all_envs)
        self.state = self._read_state()
        self._sample_commands(all_envs)
        self.physics = self._compare_models(model, joint_ids, limits, substeps)

    def _compare_models(self, model, joint_ids, limits, substeps) -> dict:
        genesis, mujoco_model = {}, {}
        dof_ids = model.jnt_dofadr[joint_ids]
        for label, authored, installed in (
            ("joint_damping", model.dof_damping[dof_ids], self.robot.get_dofs_damping(self.dofs)),
            (
                "joint_frictionloss",
                model.dof_frictionloss[dof_ids],
                self.robot.get_dofs_frictionloss(self.dofs),
            ),
            (
                "joint_armature",
                model.dof_armature[dof_ids],
                self.robot.get_dofs_armature(self.dofs),
            ),
        ):
            mujoco_model[label] = authored.tolist()
            genesis[label] = installed.tolist()
        mujoco_model["joint_torque_bounds_nm"] = limits.tolist()
        genesis["joint_torque_bounds_nm"] = torch.stack(
            self.robot.get_dofs_force_range(self.dofs), dim=-1
        ).tolist()
        mujoco_model["mass_kg"] = float(model.body_mass.sum())
        genesis["mass_kg"] = self.robot.get_links_mass().sum().item()
        genesis["initial_joint_positions_rad"] = self.state.joint_pos[0].tolist()
        mujoco_model["initial_joint_positions_rad"] = list(self.control.nominal_joint_pos_rad)
        spawn_position = self.state.base_pos[0].clone()
        if self.terrain is not None:
            spawn_position[1] -= self.terrain.origin_y()[0]
        if self._terrain_entry is not None:
            spawn_position[0] -= self._terrain_entry.offset_m[0]
        genesis["initial_base_position_m"] = spawn_position.tolist()
        mujoco_model["initial_base_position_m"] = list(self.control.standing_spawn_pos_m)

        genesis_feet, mujoco_feet = {}, {}
        for leg, link_idx in zip(("FL", "FR", "RL", "RR"), self.feet, strict=True):
            foot = model.geom(leg)
            sphere = self._foot_sphere(link_idx)
            genesis_feet[leg] = {
                "radius_m": float(sphere.data[0]),
                "offset_m": sphere.init_pos.tolist(),
            }
            mujoco_feet[leg] = {"radius_m": float(foot.size[0]), "offset_m": foot.pos.tolist()}
        genesis["foot_spheres"] = genesis_feet
        mujoco_model["foot_spheres"] = mujoco_feet

        for field in genesis.keys() - {"foot_spheres"}:
            if not np.allclose(genesis[field], mujoco_model[field], atol=1e-6):
                raise ValueError(f"Genesis and MuJoCo disagree on {field}")
        for leg in genesis_feet:
            for field in genesis_feet[leg]:
                if not np.allclose(genesis_feet[leg][field], mujoco_feet[leg][field], atol=1e-6):
                    raise ValueError(f"Genesis and MuJoCo disagree on {leg} foot {field}")
        return {
            "menagerie_commit": MUJOCO_MENAGERIE_COMMIT,
            "joint_names": self.control.joint_names,
            "physics_step_s": float(model.opt.timestep),
            "substeps": substeps,
            "genesis": genesis,
            "mujoco": mujoco_model,
        }

    def _tensor(self, data) -> torch.Tensor:
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)

    def _foot_sphere(self, link_index: int):
        from genesis import GEOM_TYPE

        return next(
            geom for geom in self.robot.links[link_index].geoms if geom.type == GEOM_TYPE.SPHERE
        )

    def _read_state(self) -> State:
        quat = self.robot.get_quat()
        return State(
            base_pos=self.robot.get_pos(),
            base_quat=quat,
            base_velocity=world_to_base_torch(quat, self.robot.get_vel()),
            base_omega=world_to_base_torch(quat, self.robot.get_ang()),
            joint_pos=self.robot.get_dofs_position(self.dofs),
            joint_vel=self.robot.get_dofs_velocity(self.dofs),
        )

    def _reset(self, done: torch.Tensor) -> None:
        qpos = self.initial_qpos
        if self._height_scan_noise is not None:
            self._height_scan_noise.reset(done)
        if self.terrain is not None:
            qpos = qpos.repeat(self.num_envs, 1)
            x, y, z = self.base_qpos_xyz
            qpos[:, y] += self.terrain.origin_y()
            if self._downhill_courses:
                qpos[:, z] += self.terrain.spawn_surface_m()
            if self._terrain_entry is not None:
                self._terrain_entry.reset(done)
                qpos[:, x] += self._terrain_entry.offset_m
            if self.terrain.platform_start_xz is not None:
                indices = self.terrain.platform_indices
                start_x, height = self.terrain.platform_start_xz
                qpos[indices, x] += start_x
                qpos[indices, z] += height
        if done.any():
            self.robot.set_qpos(qpos, envs_idx=done, zero_velocity=True)
        self.previous_action.masked_fill_(done[:, None], 0)
        self._previous_joint_vel.masked_fill_(done[:, None], 0)
        if self._stall_steps is not None:
            self._stall_steps.masked_fill_(done, 0)
        self.air_time_s.masked_fill_(done[:, None], 0)
        if self._lateral_stance_time_s is not None:
            self._lateral_stance_time_s.masked_fill_(done[:, None], 0)
        if self.config.pure_yaw_stance_min_rad_s is not None:
            self._pure_yaw_stance_time_s.masked_fill_(done[:, None], 0)
        if self.config.foot_slip:
            self._previous_foot_support.masked_fill_(done[:, None], False)
        self.episode_steps.masked_fill_(done, 0)
        if self._probe_dropout_start is not None:
            # Keep the dropout draws independent from command sampling and PPO sampling.
            random = torch.rand(
                (3, self.num_envs), device=self.device, generator=self._probe_dropout_generator
            )
            starts = self._probe_dropout_starts[
                (random[0] * len(self._probe_dropout_starts)).long()
            ]
            ends = starts + self._probe_dropout_durations[(random[1] >= 0.5).long()]
            active = random[2] < self.config.forward_probe_dropout_probability
            self._probe_dropout_start.copy_(torch.where(done, starts, self._probe_dropout_start))
            self._probe_dropout_end.copy_(
                torch.where(done, torch.where(active, ends, 0), self._probe_dropout_end)
            )
        if self._terrain_maneuvers is not None:
            self._terrain_maneuvers.reset(done)
        if self.config.stand_still:
            self._zero_motion_steps.masked_fill_(done, 0)

    def _sample_commands(self, mask: torch.Tensor) -> None:
        unit = torch.rand_like(self.commands)
        if self.config.command_ranges is None:
            commands = (2 * unit - 1) * -self.command_min
            if self.control.forward_speed_limit_m_s > COMMAND_LIMITS[0]:
                commands[:, 0] = torch.lerp(self.command_min[0], self.command_limits[0], unit[:, 0])
        else:
            commands = torch.lerp(self.command_low, self.command_high, unit)
            floors = (self.config.command_min_abs_vx_m_s, self.config.command_min_abs_vy_m_s)
            for axis, minimum in enumerate(floors):
                if minimum:
                    signed_unit = 2 * unit[:, axis] - 1
                    negative = signed_unit < 0
                    magnitude = torch.where(
                        negative, -self.command_low[axis], self.command_high[axis]
                    )
                    commands[:, axis] = signed_unit * (magnitude - minimum)
                    commands[:, axis] += torch.where(negative, -minimum, minimum)
        if self.config.command_ranges is None or self.config.mix_command_axes:
            # Modes are forward-only, lateral-only, yaw-only, stop, and combined.
            draw = torch.randint(self._command_mode_total, (self.num_envs, 1), device=self.device)
            mode = torch.bucketize(draw, self._command_mode_boundaries, right=True)
            axis = torch.arange(3, device=self.device)
            commands = torch.where((mode == axis) | (mode >= 4), commands, 0)
        if self.config.command_anchor_fraction:
            anchor_sample = torch.rand((self.num_envs, 1), device=self.device)
            commands = torch.where(
                anchor_sample < self.config.command_anchor_fraction, self.command_anchor, commands
            )
        command_mask = mask
        if self.terrain is not None:
            crossing_command = self.terrain.crossing_commands
            crossing_steps = self.episode_steps
            if self._terrain_entry is not None:
                waiting = self._terrain_entry.waiting(crossing_steps)
                crossing_command = torch.where(waiting[:, None], 0, crossing_command)
                crossing_steps = crossing_steps - self._terrain_entry.wait_steps
                command_mask = command_mask | self._terrain_entry.eligible
            if self._terrain_maneuvers is not None:
                base_x_m = self.state.base_pos[:, 0]
                eligible_to_start = crossing_steps >= 0
                if self.crossing_pause_steps:
                    eligible_to_start = crossing_steps >= (
                        self.command_steps + self.crossing_pause_steps
                    )
                crossing_command = self._terrain_maneuvers.commands(
                    crossing_command,
                    self.episode_steps,
                    base_x_m.masked_fill(~eligible_to_start, -torch.inf),
                )
            if self.crossing_pause_steps:
                paused = (crossing_steps >= self.command_steps) & (
                    crossing_steps < self.command_steps + self.crossing_pause_steps
                )
                crossing_command = torch.where(paused[:, None], 0, crossing_command)
                mask = mask | self.terrain.crossing
                command_mask = command_mask | self.terrain.crossing
            if self._terrain_maneuvers is not None:
                command_mask = command_mask | self._terrain_maneuvers.selected
            commands = torch.where(self.terrain.crossing[:, None], crossing_command, commands)
        self.commands.copy_(torch.where(command_mask[:, None], commands, self.commands))
        self._sample_height_targets(mask)
        if self.config.turn_entry_flat_envs:
            self.turn_entry.apply(self.commands, self.episode_steps)

    def _sample_height_targets(self, mask: torch.Tensor) -> None:
        """Sample crouch targets only on flat, slow environments.

        Terrain crossing and fast commands keep the standing height so the climb
        and sprint posture relaxations stay active for the steps that need them.
        """
        if self.control.base_height_range_m is None:
            return
        low, high = self.control.base_height_range_m
        if self._height_curriculum is not None:
            low, high = self._height_curriculum.bounds_m
        nominal_height = self.control.standing_height_target_m
        crouch_target = torch.empty_like(self._height_commands_m).uniform_(low, high)
        flat = ~self.terrain.crossing if self.terrain is not None else torch.ones_like(mask)
        slow = (
            torch.linalg.norm(self.commands[:, :2], dim=-1)
            <= self.config.height_command_max_speed_m_s
        )
        crouch = (
            mask
            & flat
            & slow
            & (torch.rand_like(self._height_commands_m) < self.config.height_command_fraction)
        )
        target = torch.where(
            crouch,
            crouch_target,
            torch.full_like(self._height_commands_m, nominal_height),
        )
        changed_height = mask & (target != self._height_commands_m)
        if self.config.stand_still:
            self._zero_motion_steps.masked_fill_(changed_height, 0)
        self._height_commands_m.copy_(torch.where(mask, target, self._height_commands_m))
        self._height_command_crouch.copy_(
            torch.where(mask, crouch, self._height_command_crouch)
        )
        if self._height_curriculum is not None:
            self._height_curriculum.command_changed(changed_height)

    @property
    def target_base_height_m(self) -> torch.Tensor | float:
        if self.control.base_height_range_m is None:
            return self.config.base_height_target_m
        return self._height_commands_m

    def forward_probe_dropout_mask(self) -> torch.Tensor:
        if self._probe_dropout_start is None:
            return torch.zeros_like(self.episode_steps, dtype=torch.bool)
        return (self.episode_steps >= self._probe_dropout_start) & (
            self.episode_steps < self._probe_dropout_end
        )

    @property
    def terrain_maneuver_phase(self) -> torch.Tensor | None:
        if self._terrain_maneuvers is None:
            return None
        return self._terrain_maneuvers.phase

    def set_training_update(self, completed_updates: int) -> None:
        if self._height_scan_noise is not None:
            self._height_scan_noise.set_update(completed_updates)
        if self._height_curriculum is not None:
            self._height_curriculum.set_update(completed_updates)

    def height_command_curriculum_metrics(self) -> dict | None:
        if self._height_curriculum is None:
            return None
        return self._height_curriculum.metrics()

    def stall_termination_metrics(self) -> dict | None:
        if self._stall_steps is None:
            return None
        return {
            "window_steps": self._stall_step_limit,
            "terminated": self._stall_terminated_count,
        }

    def perception_noise_metrics(self) -> dict | None:
        noise = self._height_scan_noise
        if noise is None:
            return None
        return {
            "scale": noise.scale,
            "active_modes": torch.stack([(noise.mode == i).sum() for i in range(3)]).tolist(),
        }

    def observations(self, *, perturb_actor: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.state
        actor_obs = observation_torch(
            self.commands,
            state.base_quat,
            state.base_omega,
            state.joint_pos,
            state.joint_vel,
            self.previous_action,
            self.control,
            self.target_base_height_m,
        )
        critic_frame = actor_obs
        if self._forward_probes is not None:
            positions = heading_probe_positions_xy(
                state.base_pos, state.base_quat, self._forward_probes
            )
            ground_height = (
                self.terrain.height_at(positions)
                if self.terrain is not None
                else torch.zeros_like(positions[..., 0])
            )
            base_z = state.base_pos[:, 2:3]
            heights = base_z - ground_height
            contrast = self._forward_height_contrast_scale
            critic_frame = torch.cat((actor_obs, scale_height_contrast(heights, contrast)), dim=-1)
            actor_obs = critic_frame
            noise = self._height_scan_noise
            if perturb_actor and noise is not None and noise.scale:
                shifted_heights = (
                    base_z - self.terrain.height_at(noise.positions(positions))
                    if self.terrain is not None and noise.config.position_std_m
                    else heights
                )
                actor_obs = torch.cat(
                    (
                        critic_frame[:, : self.control.proprioceptive_size],
                        scale_height_contrast(noise.heights(shifted_heights), contrast),
                    ),
                    dim=-1,
                )
        critic_inputs = (
            critic_frame,
            state.base_velocity * self.control.observation_scales.lin_vel,
        )
        if self.terrain is not None:
            critic_inputs += (self.terrain.critic_heights(state.base_pos, state.base_quat),)
        if perturb_actor and self._probe_dropout_start is not None:
            # Match the published flat-ground substitute and preserve privileged critic inputs.
            actor_obs = mask_forward_scan(
                actor_obs,
                state.base_pos[:, 2],
                self.forward_probe_dropout_mask(),
                self.control.proprioceptive_size,
            )
        return actor_obs, torch.cat(critic_inputs, dim=-1)

    def _hind_foot_centers(self) -> torch.Tensor:
        centers = [sphere.get_pos(self._stair_indices) for sphere in self._hind_spheres]
        return torch.stack(centers, dim=1)

    def _hind_clearance_cost(
        self, previous_feet: torch.Tensor, hind_support: torch.Tensor
    ) -> torch.Tensor:
        """Penalize inadequate terrain clearance while a rear foot swings forward."""
        return self._swing_clearance_cost(
            self._hind_foot_centers(),
            previous_feet,
            hind_support,
            self._stair_indices,
            self._hind_radii_m,
            self._hind_radii_m[None, :],
        )

    def _obstacle_foot_centers(self) -> torch.Tensor:
        centers = [sphere.get_pos(self._obstacle_indices) for sphere in self._foot_spheres]
        return torch.stack(centers, dim=1)

    def _obstacle_clearance_cost(
        self, previous_feet: torch.Tensor, support: torch.Tensor
    ) -> torch.Tensor:
        return self._swing_clearance_cost(
            self._obstacle_foot_centers(),
            previous_feet,
            support,
            self._obstacle_indices,
            self._foot_radii_m,
            self._obstacle_lookahead_m,
        )

    def _swing_clearance_cost(
        self,
        centers: torch.Tensor,
        previous_feet: torch.Tensor,
        support: torch.Tensor,
        env_indices: torch.Tensor,
        foot_radii_m: torch.Tensor,
        lookahead_m: torch.Tensor,
    ) -> torch.Tensor:
        xy_m = centers[..., :2]
        num_envs, num_feet, _ = centers.shape
        ahead_xy_m = xy_m[:, None].expand(-1, len(lookahead_m), -1, -1).clone()
        ahead_xy_m[..., 0] += lookahead_m
        elevations = self.terrain.height_at(
            torch.cat((xy_m, ahead_xy_m.flatten(1, 2)), dim=1), env_indices=env_indices
        )
        under_m = elevations[:, :num_feet]
        ahead_m = elevations[:, num_feet:].reshape(num_envs, len(lookahead_m), num_feet).amax(1)
        forward_speed = (centers[..., 0] - previous_feet[..., 0]) / self.control.period_s
        ball_bottom_m = centers[..., 2] - foot_radii_m
        shortage = (ahead_m + 0.01 - ball_bottom_m).clamp_min(0.0)
        active = (~support) & (ahead_m - under_m > 1e-6)
        active &= self.commands[env_indices, :1] > 0
        cost = shortage * forward_speed.clamp(0.0, 1.0)
        return torch.where(active, cost, 0.0).sum(dim=1)

    def _stance_overage(self, stance_time_s: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        stance_time_s.add_(self.control.period_s).masked_fill_(~support, 0)
        return (stance_time_s - 0.35).clamp(0, 0.5)

    def _record_pure_yaw_stance(
        self, contact: torch.Tensor, minimum_yaw_rad_s: float
    ) -> torch.Tensor:
        vx, vy, yaw = self.commands.unbind(dim=-1)
        pure_yaw = (vx == 0) & (vy == 0) & (yaw.abs() >= minimum_yaw_rad_s)
        if self.terrain is not None:
            pure_yaw &= ~self.terrain.crossing
        overlong_s = self._stance_overage(self._pure_yaw_stance_time_s, contact & pure_yaw[:, None])
        direction = torch.stack((pure_yaw & (yaw > 0), pure_yaw & (yaw < 0)))
        self._pure_yaw_command_steps.add_(direction.sum(dim=1))
        self._pure_yaw_overlong_steps.add_((direction[:, :, None] & (overlong_s > 0)).sum(dim=1))
        commanded_and_measured = torch.stack((yaw, self.state.base_omega[:, 2]), dim=1)
        self._pure_yaw_velocity_sums.add_(
            torch.where(direction[:, :, None], commanded_and_measured, 0).sum(dim=1)
        )
        return overlong_s

    def pure_yaw_stance_metrics(self) -> dict:
        return {
            direction: {
                "command_steps": commands,
                "overlong_support_steps": steps,
                "mean_command_wz_rad_s": command_sum / commands if commands else None,
                "mean_measured_wz_rad_s": measured_sum / commands if commands else None,
            }
            for direction, commands, steps, (command_sum, measured_sum) in zip(
                ("left", "right"),
                self._pure_yaw_command_steps.tolist(),
                self._pure_yaw_overlong_steps.tolist(),
                self._pure_yaw_velocity_sums.tolist(),
                strict=True,
            )
        }

    def _contact_gait_reward(self, contact: torch.Tensor) -> torch.Tensor:
        config = self.config
        fl, fr, rl, rr = contact.unbind(dim=-1)
        diagonal = (fl == rr) & (fr == rl) & (fl != fr)
        vx, vy, yaw = self.commands.unbind(dim=-1)
        straight = (vx.abs() >= 0.3) & (vy.abs() < 0.25) & (yaw.abs() < 0.25)
        if self.terrain is not None:
            straight = straight & ~self.terrain.crossing
        value = config.diagonal_contact * (diagonal & straight)
        if config.flat_forward_diagonal_bonus or config.flat_forward_front_hind_penalty:
            straight_forward = straight & (vx > 0) & (vy == 0) & (yaw == 0)
            if config.flat_forward_gait_max_m_s is not None:
                straight_forward = straight_forward & (vx <= config.flat_forward_gait_max_m_s)
            front_hind = (fl == fr) & (rl == rr) & (fl != rl)
            value = value + config.flat_forward_diagonal_bonus * (straight_forward & diagonal)
            value = value - config.flat_forward_front_hind_penalty * (straight_forward & front_hind)
        return value

    def _feet_stumble_mask(self, force: torch.Tensor) -> torch.Tensor:
        """Return environments where a foot hits a mostly vertical surface."""
        return feet_stumble_mask(force[:, self.feet])

    def _stand_still_cost(
        self,
        contact: torch.Tensor,
        joint_vel: torch.Tensor,
        base_height: torch.Tensor,
        target_height: torch.Tensor | float,
    ) -> torch.Tensor:
        """Penalize support loss and residual joint speed while standing.

        A height transition needs moving joints to crouch or rise, so the speed
        term is skipped until the base is within 3 cm of the commanded height.
        """
        unsupported = (~contact).to(joint_vel.dtype).mean(dim=-1)
        speed = (joint_vel / 4.0).square().mean(dim=-1)
        transitioning = (target_height - base_height).abs() > 0.03
        speed = torch.where(transitioning, torch.zeros_like(speed), speed)
        return unsupported + speed

    def step(self, action: torch.Tensor) -> Transition:
        config = self.config
        measure_hind_clearance = self._stair_indices is not None and self._stair_indices.numel() > 0
        previous_feet = self._hind_foot_centers() if measure_hind_clearance else None
        previous_obstacle_feet = (
            self._obstacle_foot_centers()
            if config.obstacle_swing_clearance and self._obstacle_indices is not None
            else None
        )
        previous_foot_xy = None
        if config.foot_slip:
            previous_foot_xy = torch.stack(
                [sphere.get_pos()[..., :2] for sphere in self._foot_spheres], dim=1
            )
        self.robot.control_dofs_position(joint_targets_torch(action, self.control), self.dofs)
        self.scene.step()
        self.state = self._read_state()
        self.episode_steps += 1

        state = self.state
        gravity = world_to_base_torch(state.base_quat, self.down)
        force = self.robot.get_links_net_contact_force()
        contact = force[:, self.feet, 2] > 1.0
        min_air_s = 0.08
        # The touchdown threshold tracks physical command magnitudes across speed limits.
        moving = (self.commands / self._touchdown_command_scale).square().sum(dim=-1) > 0.04
        touchdown = contact * (self.air_time_s - min_air_s).clamp(0, 0.18)
        self.air_time_s = torch.where(contact, 0, self.air_time_s + self.control.period_s)

        torque = self.robot.get_dofs_control_force(self.dofs) / self.torque_limit
        velocity = torch.cat((state.base_velocity[:, :2], state.base_omega[:, 2:3]), dim=-1)
        power_cost = (torque * state.joint_vel).abs().sum(dim=-1) / self._velocity_reference
        acceleration_cost = (
            (state.joint_vel - self._previous_joint_vel) / self._velocity_reference
        ).square().sum(dim=-1)
        tracking_error_sq = (velocity - self.commands).square()
        linear_error_scale = config.tracking_linear_error_scale
        yaw_error_scale = 0.25
        if config.stop_linear_error_scale is not None or config.stop_yaw_error_scale is not None:
            stopping = (self.commands == 0).all(dim=-1)
        if config.stop_linear_error_scale is not None:
            linear_error_scale = torch.where(
                stopping, config.stop_linear_error_scale, linear_error_scale
            )
        if config.stop_yaw_error_scale is not None:
            yaw_error_scale = torch.where(stopping, config.stop_yaw_error_scale, yaw_error_scale)
        signed_velocity = velocity * self.commands.sign()
        progress = (torch.minimum(signed_velocity, self.commands.abs()) / self.command_limits).sum(
            dim=-1
        )
        numerical_error = self.scene.get_error_envs_mask()
        fell = (gravity[:, 2] > -0.5) | (force[:, self.base_idx, 2] > 1)
        terminated = fell | numerical_error
        truncated = self.episode_steps >= self.max_episode_steps
        base_height = state.base_pos[:, 2]
        if self.terrain is not None:
            crossed, outside = self.terrain.route_status(state.base_pos)
            terminated = terminated | outside
            truncated = truncated | crossed
            base_height = base_height - self.terrain.height_at(state.base_pos[:, None, :2])[:, 0]
        if self._stall_steps is not None:
            linear_command = torch.linalg.norm(self.commands[:, :2], dim=-1)
            slow = torch.linalg.norm(state.base_velocity[:, :2], dim=-1) < config.stall_speed_m_s
            stalling = (linear_command >= config.stall_min_command_m_s) & slow & ~terminated
            self._stall_steps = torch.where(
                stalling, self._stall_steps + 1, torch.zeros_like(self._stall_steps)
            )
            stalled = (self._stall_steps >= self._stall_step_limit) & ~terminated
            self._stall_terminated_count += int(stalled.sum())
            terminated = terminated | stalled
        truncated = truncated & ~terminated
        target_height = self.target_base_height_m
        if self._height_curriculum is not None:
            crouch_active = self._height_command_crouch
            if self.terrain is not None:
                crouch_active = crouch_active & ~self.terrain.crossing
            self._height_curriculum.record(
                (base_height - target_height).abs(), crouch_active
            )
        nominal_height = abs(target_height - self.control.standing_height_target_m) <= 0.025
        climb_command = None
        if self._climb_terrain_mask is not None and config.climb_min_forward_m_s is not None:
            climb_command = (self.commands[:, 0] > config.climb_min_forward_m_s) & nominal_height
        if self._climb_posture_scales is not None:
            posture_scales = self._climb_posture_scales
            if climb_command is not None:
                posture_scales = torch.where(climb_command[:, None], posture_scales, 1.0)
            upright_scale, base_height_scale, vertical_velocity_scale = posture_scales.unbind(
                dim=-1
            )
        else:
            upright_scale = base_height_scale = vertical_velocity_scale = 1.0
        if config.sprint_min_forward_m_s is not None:
            sprint = (self.commands[:, 0] >= config.sprint_min_forward_m_s) & nominal_height
            if self.terrain is not None:
                sprint = sprint & ~self.terrain.crossing
            sprint_height_scale = torch.full_like(base_height, config.sprint_base_height_scale)
            if config.sprint_base_height_upward_only:
                sprint_height_scale = torch.where(
                    base_height > target_height,
                    sprint_height_scale,
                    torch.ones_like(base_height),
                )
            base_height_scale = base_height_scale * torch.where(
                sprint, sprint_height_scale, 1.0
            )
            vertical_velocity_scale = vertical_velocity_scale * torch.where(
                sprint, config.sprint_vertical_velocity_scale, 1.0
            )
        height_error = base_height - target_height
        height_cost = (
            height_error.abs() if config.base_height_loss == "absolute" else height_error.square()
        )
        reward = (
            config.tracking_linear
            * torch.exp(-tracking_error_sq[:, :2].sum(dim=-1) / linear_error_scale)
            + config.tracking_yaw * torch.exp(-tracking_error_sq[:, 2] / yaw_error_scale)
            + config.directional_progress * progress
            + config.foot_air_time * touchdown.sum(dim=-1) * moving
            + self._contact_gait_reward(contact)
            - config.upright * upright_scale * gravity[:, :2].square().sum(dim=-1)
            - config.base_height * base_height_scale * height_cost
            - config.vertical_velocity
            * vertical_velocity_scale
            * state.base_velocity[:, 2].square()
            - config.roll_pitch_rate * state.base_omega[:, :2].square().sum(dim=-1)
            - config.action_rate * (action - self.previous_action).square().sum(dim=-1)
            - config.torque * torque.square().sum(dim=-1)
            - config.mechanical_power * power_cost
            - config.dof_acc * acceleration_cost
            - config.fall * terminated
        )
        if config.flat_sprint_tracking:
            sprint = (self.commands[:, 0] >= 1.8) & (self.commands[:, 1:] == 0).all(dim=-1)
            if self.terrain is not None:
                sprint = sprint & ~self.terrain.crossing
            reward -= config.flat_sprint_tracking * torch.where(sprint, tracking_error_sq[:, 0], 0)
        if config.feet_stumble:
            stumble = self._feet_stumble_mask(force)
            if config.feet_stumble_climb_only:
                climb_mask = self._climb_terrain_mask
                stumble = stumble & climb_mask if climb_mask is not None else False
                if climb_command is not None:
                    stumble = stumble & climb_command
            reward -= config.feet_stumble * stumble
        if config.hip_pos:
            reward -= config.hip_pos * moving_hip_position_cost(
                state.joint_pos[:, self._hip_indices] - self._nominal_hip_pos,
                self.commands,
                config.hip_pos_lateral_scale,
            )
        if config.stand_still:
            stopping = (self.commands == 0).all(dim=-1)
            self._zero_motion_steps.copy_(torch.where(stopping, self._zero_motion_steps + 1, 0))
            settled = self._zero_motion_steps >= self._stand_delay_steps
            reward -= config.stand_still * settled * self._stand_still_cost(
                contact, state.joint_vel, base_height, target_height
            )
        if previous_feet is not None:
            hind_support = contact[self._stair_indices, 2:]
            reward[self._stair_indices] -= config.stair_hind_clearance * self._hind_clearance_cost(
                previous_feet, hind_support
            )
        if previous_obstacle_feet is not None:
            support = contact[self._obstacle_indices]
            reward[self._obstacle_indices] -= (
                config.obstacle_swing_clearance
                * self._obstacle_clearance_cost(previous_obstacle_feet, support)
            )
        if previous_foot_xy is not None:
            foot_xy = torch.stack(
                [sphere.get_pos()[..., :2] for sphere in self._foot_spheres], dim=1
            )
            slip_speed_sq = ((foot_xy - previous_foot_xy) / self.control.period_s).square().sum(-1)
            supported = contact & self._previous_foot_support
            reward -= config.foot_slip * torch.where(supported, slip_speed_sq, 0.0).sum(dim=1)
            self._previous_foot_support.copy_(contact)
        if self._lateral_stance_time_s is not None:
            lateral = self.commands[:, 1] != 0
            if self.terrain is not None:
                lateral = lateral & ~self.terrain.crossing
            support = contact & lateral[:, None]
            overlong_stance_s = self._stance_overage(self._lateral_stance_time_s, support)
            reward -= config.lateral_stance_penalty * overlong_stance_s.sum(dim=1)
        if config.pure_yaw_stance_min_rad_s is not None:
            overlong_s = self._record_pure_yaw_stance(contact, config.pure_yaw_stance_min_rad_s)
            if config.penalize_pure_yaw_stance:
                reward -= config.lateral_stance_penalty * overlong_s.sum(dim=1)
        self.previous_action = action.clone()
        self._previous_joint_vel.copy_(state.joint_vel)
        _, next_critic_obs = self.observations(perturb_actor=False)
        next_critic_obs = next_critic_obs.masked_fill(terminated[:, None], 0)

        done = terminated | truncated
        if config.turn_entry_flat_envs:
            self.turn_entry.record(self.episode_steps, state.base_velocity, contact, terminated)
        if self.terrain is not None:
            self.terrain.advance(done, crossed & ~terminated, outside)
        self._reset(done)
        self.state = self._read_state()
        self._sample_commands(done | (self.episode_steps % self.command_steps == 0))
        # Critic inputs start with the clean frame, whose first fields are the
        # scaled commands. Only these fields change for continuing environments;
        # ended rows keep their pre-reset timeout target or terminated zeros.
        command_fields = slice(0, len(COMMAND_LIMITS))
        next_commands = self.commands.clamp(self.command_min, self.command_limits)
        next_commands = next_commands * self.commands.new_tensor(
            self.control.observation_scales.command
        )
        next_critic_obs[:, command_fields] = torch.where(
            done[:, None], next_critic_obs[:, command_fields], next_commands
        )
        if self.control.base_height_range_m is not None:
            next_critic_obs[:, OBSERVATION_SIZE] = torch.where(
                done, next_critic_obs[:, OBSERVATION_SIZE], self._height_commands_m
            )
        return Transition(
            torch.where(numerical_error, -config.fall, reward),
            next_critic_obs,
            terminated,
            truncated,
            tracking_error_sq.masked_fill(numerical_error[:, None], 0),
            fell | numerical_error,
        )
