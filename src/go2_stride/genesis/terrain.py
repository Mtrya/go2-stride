"""Terrain courses and per-environment progression for Genesis training."""

from dataclasses import asdict, dataclass, replace
from math import cos, isfinite, sin, tan

import genesis as gs
import numpy as np
import torch

from go2_stride.interface import COMMAND_LIMITS
from go2_stride.mujoco.terrain import (
    KINDS,
    ROUGH_CELL_M,
    ROUGH_KINDS,
    ROUGH_UNIT_M,
    STANDARD_KINDS,
    TERRAIN_SETS,
    TRAINING_SPLITS,
    descending_course,
    rough_heightfield,
    route_half_width_m,
    stair_round_trip_course,
    terrain_course,
)
from go2_stride.perception import HEIGHT_PROBES_M, heading_probe_positions_xy


@dataclass(frozen=True)
class TerrainCurriculumConfig:
    ramp_angles_deg: tuple[float, ...] = (2.0, 4.0, 8.0)
    stair_rises_m: tuple[float, ...] = (0.012, 0.025, 0.045)
    obstacle_heights_m: tuple[float, ...] = (0.012, 0.030, 0.055)
    crossing_speed_m_s: float = 0.5
    crossing_pause_s: float = 0.0
    maneuver_fraction: float = 0.0
    maneuver_stop_s: float = 1.2
    maneuver_stairs: bool = False
    maneuver_obstacles: bool = False
    obstacle_maneuver_offsets_m: tuple[float, ...] = ()
    flat_envs_per_group: int = 1
    stair_exit_clearance_m: float = 0.0
    ramp_exit_clearance_m: float = 0.0
    stair_crossing_speed_m_s: float | None = None
    stair_crossing_speeds_m_s: tuple[float, ...] = ()
    stair_platform_start_fraction: float = 0.0
    stair_fixed_max_fraction: float = 0.0
    stair_round_trip_fraction: float = 0.0
    obstacle_crossing_speeds_m_s: tuple[float, ...] = ()
    ramp_crossing_speeds_m_s: tuple[float, ...] = ()
    rough_crossing_speeds_m_s: tuple[float, ...] = ()
    rubble_crossing_speeds_m_s: tuple[float, ...] = ()
    obstacle_fixed_max_fraction: float = 0.0
    course_split: str = "development"
    obstacle_layouts_per_level: int = 1
    rubble_layouts_per_level: int = 1
    rough_heights_m: tuple[float, ...] = ()
    downhill_fraction: float = 0.0

    def __post_init__(self) -> None:
        levels = (self.ramp_angles_deg, self.stair_rises_m, self.obstacle_heights_m)
        if not levels[0] or any(len(values) != len(levels[0]) for values in levels):
            raise ValueError("Each terrain kind must have the same nonzero number of levels")
        if self.course_split not in TRAINING_SPLITS:
            raise ValueError(f"Training courses must use one of {TRAINING_SPLITS}")
        if self.rough_heights_m and len(self.rough_heights_m) != len(levels[0]):
            raise ValueError("Each roughness level needs a height")
        if self.rough_heights_m and self.course_split != "rough-development":
            raise ValueError("Train on rough terrain with the rough-development split")
        parameters, _ = TERRAIN_SETS[self.course_split]
        limits = (parameters.ramp_angle_deg, parameters.stair_rise_m, parameters.obstacle_height_m)
        if self.rough_heights_m:
            levels += (self.rough_heights_m,)
            limits += (parameters.rough_height_m,)
        for values, maximum in zip(levels, limits, strict=True):
            if not all(low < high for low, high in zip((0.0, *values), values)) or not (
                values[-1] <= maximum
            ):
                raise ValueError(
                    f"Terrain levels must increase from above zero to at most {maximum}"
                )
        if not 0 < self.crossing_speed_m_s <= COMMAND_LIMITS[0]:
            raise ValueError("The crossing speed must be positive and within the forward limit")
        if self.stair_crossing_speed_m_s is not None and not (
            0 < self.stair_crossing_speed_m_s <= COMMAND_LIMITS[0]
        ):
            raise ValueError(
                "The stair crossing speed must be positive and within the forward limit"
            )
        if self.stair_crossing_speed_m_s is not None and self.stair_crossing_speeds_m_s:
            raise ValueError("Set either a single stair speed or multiple stair speeds")
        for kind, speeds in self.speed_bins().items():
            if speeds and not (
                all(isfinite(speed) for speed in speeds)
                and all(low < high for low, high in zip((0.0, *speeds), speeds))
            ):
                raise ValueError(f"{kind} crossing speeds must be finite, positive and increasing")
        if not isfinite(self.crossing_pause_s) or self.crossing_pause_s < 0:
            raise ValueError("The crossing pause must be finite and nonnegative")
        if not 0 <= self.maneuver_fraction <= 1:
            raise ValueError("The terrain maneuver fraction must be between zero and one")
        if not isfinite(self.maneuver_stop_s) or self.maneuver_stop_s <= 0:
            raise ValueError("The maneuver stop must be finite and positive")
        if type(self.maneuver_stairs) is not bool:
            raise ValueError("The maneuver stairs flag must be a boolean")
        if type(self.maneuver_obstacles) is not bool:
            raise ValueError("The maneuver obstacles flag must be a boolean")
        offsets = self.obstacle_maneuver_offsets_m
        if offsets:
            last_obstacle_offset = (parameters.obstacle_count - 1) * parameters.obstacle_spacing_m
            if not self.maneuver_obstacles:
                raise ValueError("Obstacle maneuver offsets require obstacle maneuvers")
            if not (
                all(low < high for low, high in zip((0.0, *offsets), offsets))
                and offsets[-1] <= last_obstacle_offset
            ):
                raise ValueError(
                    "Obstacle maneuver offsets must increase within the obstacle course"
                )
        if not 0 <= self.downhill_fraction <= 1:
            raise ValueError("The downhill fraction must be between zero and one")
        if type(self.obstacle_layouts_per_level) is not int or self.obstacle_layouts_per_level < 1:
            raise ValueError("Use at least one obstacle layout per terrain level")
        if type(self.rubble_layouts_per_level) is not int or self.rubble_layouts_per_level < 1:
            raise ValueError("Use at least one rubble layout per terrain level")
        if self.rubble_layouts_per_level > 1 and not self.rough_heights_m:
            raise ValueError("Multiple rubble layouts require rough terrain heights")
        if type(self.flat_envs_per_group) is not int or self.flat_envs_per_group < 1:
            raise ValueError("Use at least one flat environment per group of terrain types")
        if not isfinite(self.stair_exit_clearance_m) or self.stair_exit_clearance_m < 0:
            raise ValueError("The stair exit clearance must be finite and nonnegative")
        if not isfinite(self.ramp_exit_clearance_m) or self.ramp_exit_clearance_m < 0:
            raise ValueError("The ramp exit clearance must be finite and nonnegative")
        if not 0 <= self.stair_platform_start_fraction < 1:
            raise ValueError("The stair platform start fraction must be in [0, 1)")
        if self.stair_platform_start_fraction and not self.stair_exit_clearance_m:
            raise ValueError("Stair platform starts require a finish beyond the platform")
        for kind, fraction in (
            ("stair", self.stair_fixed_max_fraction),
            ("obstacle", self.obstacle_fixed_max_fraction),
        ):
            if not 0 <= fraction <= 1:
                raise ValueError(f"The fixed maximum {kind} fraction must be in [0, 1]")
        if self.stair_platform_start_fraction + self.stair_fixed_max_fraction > 1:
            raise ValueError("Fixed maximum stair and platform starts must not overlap")
        if not 0 <= self.stair_round_trip_fraction <= 1:
            raise ValueError("The stair round-trip fraction must be between zero and one")

    def speed_bins(self) -> dict[str, tuple[float, ...]]:
        """Configured multi-speed groups in course order."""
        return {
            "ramp": tuple(self.ramp_crossing_speeds_m_s),
            "stairs": tuple(self.stair_crossing_speeds_m_s),
            "obstacles": tuple(self.obstacle_crossing_speeds_m_s),
            "rough": tuple(self.rough_crossing_speeds_m_s),
            "rubble": tuple(self.rubble_crossing_speeds_m_s),
        }

    def maneuver_kinds(self) -> tuple[str, ...]:
        """Return the terrain kinds that receive stop/turn command sequences."""
        kinds = ("ramp", *ROUGH_KINDS)
        if self.maneuver_stairs:
            kinds += ("stairs",)
        if self.maneuver_obstacles:
            kinds += ("obstacles",)
        return kinds


def _straight_command_steps(commands: torch.Tensor, speeds: tuple[float, ...]) -> list[int]:
    straight = (commands[..., 1:] == 0).all(dim=-1)
    matches = commands[..., 0, None] == commands.new_tensor(speeds)
    return (matches & straight[..., None]).sum(dim=(0, 1)).tolist()


class TerrainCurriculum:
    def __init__(self, scene, num_envs: int, config: TerrainCurriculumConfig, seed: int) -> None:
        self.num_levels = len(config.ramp_angles_deg)
        template, _ = TERRAIN_SETS[config.course_split]
        self.start_x_m = template.start_x_m
        self.kinds = KINDS if config.rough_heights_m else STANDARD_KINDS
        group = (0,) * config.flat_envs_per_group + tuple(range(1, len(self.kinds)))
        group_kinds = torch.tensor(group, device=gs.device)
        self.kind = group_kinds[torch.arange(num_envs, device=gs.device) % len(group)]
        self.level = torch.zeros_like(self.kind)
        self.crossing = self.kind != 0
        stairs = KINDS.index("stairs")
        self.platform_indices = torch.empty(0, dtype=torch.long, device=gs.device)
        self._fixed_max_indices = torch.empty_like(self.platform_indices)
        if config.stair_platform_start_fraction or config.stair_fixed_max_fraction:
            stair_indices = (self.kind == stairs).nonzero(as_tuple=True)[0]
            stair_count = stair_indices.numel()
            platform_count = int(stair_count * config.stair_platform_start_fraction)
            fixed_count = int(stair_count * config.stair_fixed_max_fraction)
            self.platform_indices = stair_indices[stair_count - platform_count :]
            self._fixed_max_indices = stair_indices[:fixed_count]
            self.level[self.platform_indices] = self.num_levels - 1
        self.platform_start_xz = None
        self.round_trip = torch.zeros_like(self.crossing)
        self._round_trip_indices = torch.empty(0, dtype=torch.long, device=gs.device)
        if config.stair_round_trip_fraction:
            eligible = self.kind == stairs
            eligible[self.platform_indices] = False
            eligible[self._fixed_max_indices] = False
            indices = eligible.nonzero(as_tuple=True)[0]
            count = int(indices.numel() * config.stair_round_trip_fraction)
            if count:
                selected = indices[:count]
                self.round_trip[selected] = True
                self._round_trip_indices = selected
        self.downhill = torch.zeros_like(self.crossing)
        self._platform_results = torch.zeros(2, dtype=torch.long, device=gs.device)
        self.crossing_commands = torch.zeros((num_envs, 3), device=gs.device)
        self.crossing_commands[:, 0] = config.crossing_speed_m_s
        if config.stair_crossing_speed_m_s is not None:
            self.crossing_commands[self.kind == stairs, 0] = config.stair_crossing_speed_m_s
        obstacles = KINDS.index("obstacles")
        self._obstacle_indices = (self.kind == obstacles).nonzero(as_tuple=True)[0]
        if config.obstacle_fixed_max_fraction:
            fixed_count = int(self._obstacle_indices.numel() * config.obstacle_fixed_max_fraction)
            self._fixed_max_indices = torch.cat(
                (self._fixed_max_indices, self._obstacle_indices[:fixed_count])
            )
        if self._fixed_max_indices.numel():
            self.level[self._fixed_max_indices] = self.num_levels - 1
        self._obstacle_speeds_m_s = tuple(config.obstacle_crossing_speeds_m_s)
        speed_count = len(self._obstacle_speeds_m_s)
        if speed_count:
            self._obstacle_speed_indices = (
                torch.arange(self._obstacle_indices.numel(), device=gs.device) % speed_count
            )
            speeds = self.crossing_commands.new_tensor(self._obstacle_speeds_m_s)
            self.crossing_commands[self._obstacle_indices, 0] = speeds[self._obstacle_speed_indices]
            self._obstacle_events = torch.zeros(
                (3, speed_count, self.num_levels), dtype=torch.long, device=gs.device
            )
        layout_count = config.obstacle_layouts_per_level
        self._physical_course = self.kind
        self._obstacle_layout_events = None
        if layout_count > 1:
            obstacle_ordinal = torch.arange(self._obstacle_indices.numel(), device=gs.device)
            self._obstacle_layout = (obstacle_ordinal // max(1, speed_count)) % layout_count
            self._physical_course = self.kind.clone()
            self._physical_course[self._obstacle_indices] = obstacles + self._obstacle_layout
            self._physical_course[self.kind > obstacles] += layout_count - 1
            self._obstacle_layout_events = torch.zeros(
                (3, layout_count, self.num_levels), dtype=torch.long, device=gs.device
            )
        physical_courses = [(kind, 0, False, False) for kind in STANDARD_KINDS[1:]]
        physical_courses.extend(
            ("obstacles", layout, False, False) for layout in range(1, layout_count)
        )
        if config.rough_heights_m:
            physical_courses.extend((kind, 0, False, False) for kind in ROUGH_KINDS)
        rubble_layout_count = config.rubble_layouts_per_level
        self._rubble_layout_events = None
        if rubble_layout_count > 1:
            self._rubble_indices = (self.kind == KINDS.index("rubble")).nonzero(as_tuple=True)[0]
            rubble_ordinal = torch.arange(self._rubble_indices.numel(), device=gs.device)
            rubble_speed_count = max(1, len(config.rubble_crossing_speeds_m_s))
            self._rubble_layout = (rubble_ordinal // rubble_speed_count) % rubble_layout_count
            self._physical_course = self._physical_course.clone()
            self._physical_course[self._rubble_indices] = (
                len(physical_courses) + self._rubble_layout
            )
            physical_courses.extend(
                ("rubble", layout, False, False) for layout in range(1, rubble_layout_count)
            )
            self._rubble_layout_events = torch.zeros(
                (3, rubble_layout_count, self.num_levels), dtype=torch.long, device=gs.device
            )
        if self._round_trip_indices.numel():
            self._physical_course = self._physical_course.clone()
            self._physical_course[self._round_trip_indices] = len(physical_courses) + 1
            physical_courses.append(("stairs", 0, False, True))
        if config.downhill_fraction:
            self._physical_course = self._physical_course.clone()
            for kind in ("ramp", "stairs"):
                eligible = self.kind == KINDS.index(kind)
                eligible[self.platform_indices] = False
                eligible[self._fixed_max_indices] = False
                eligible[self._round_trip_indices] = False
                indices = eligible.nonzero(as_tuple=True)[0]
                count = int(indices.numel() * config.downhill_fraction)
                if count:
                    selected = indices[:count]
                    self.downhill[selected] = True
                    self._physical_course[selected] = len(physical_courses) + 1
                    physical_courses.append((kind, 0, True, False))
        self._crossing_speed_groups = {}
        for kind, speeds in config.speed_bins().items():
            # Obstacles already have per-speed assignment, layout and outcome accounting.
            if not speeds or kind == "obstacles":
                continue
            eligible = self.kind == KINDS.index(kind)
            if kind == "ramp":
                eligible &= ~self.downhill
            indices = eligible.nonzero(as_tuple=True)[0]
            assignments = torch.arange(indices.numel(), device=gs.device) % len(speeds)
            self.crossing_commands[indices, 0] = self.crossing_commands.new_tensor(speeds)[
                assignments
            ]
            self._crossing_speed_groups[kind] = (indices, speeds)
        self._probes = torch.tensor(HEIGHT_PROBES_M, device=gs.device)
        self._origin_y = torch.zeros((len(physical_courses) + 1, self.num_levels), device=gs.device)
        self._finish_x = torch.zeros_like(self._origin_y)
        self._spawn_surface_m = torch.zeros_like(self._origin_y)
        self._origin_y[0] = -16.0
        self._route_half_width_m = torch.tensor(
            [route_half_width_m(kind, template) for kind in self.kinds], device=gs.device
        )
        # Split stair routes in the counters only. Curriculum and geometry still use kind.
        self._downhill_stair_row = len(self.kinds)
        self._round_trip_row = self._downhill_stair_row + 1
        route = self.kind.clone()
        route[(self.kind == stairs) & self.downhill] = self._downhill_stair_row
        route[self._round_trip_indices] = self._round_trip_row
        self._route_offset = route * self.num_levels
        self._route_events = torch.zeros(
            (3, len(self.kinds) + 2, self.num_levels), dtype=torch.long, device=gs.device
        )
        stair_boxes = (
            2 * template.stair_count
            if config.stair_round_trip_fraction
            else template.stair_count + 1
        )
        box_count = max(stair_boxes, template.obstacle_count, 2)
        # Local top-center x/y/z, projected half-width in x, half-width in y, and slope.
        self._surfaces = torch.zeros((*self._origin_y.shape, box_count, 6), device=gs.device)
        self.courses = []
        ground = gs.materials.Rigid(friction=1.0)
        rough_lanes = []
        for terrain_index, (kind, layout, downhill, round_trip) in enumerate(
            physical_courses, start=1
        ):
            for level in range(self.num_levels):
                parameters = replace(
                    template,
                    ramp_angle_deg=config.ramp_angles_deg[level],
                    stair_rise_m=config.stair_rises_m[level],
                    obstacle_height_m=config.obstacle_heights_m[level],
                    rough_height_m=(
                        config.rough_heights_m[level]
                        if config.rough_heights_m
                        else template.rough_height_m
                    ),
                )
                kind_index = KINDS.index(kind)
                course_seed = (
                    ((seed + 1) << 32) + (layout << 16) + kind_index * self.num_levels + level
                )
                platform = None
                if downhill:
                    boxes, finish, spawn_surface = descending_course(kind, parameters, course_seed)
                    self._spawn_surface_m[terrain_index, level] = spawn_surface
                elif kind == "stairs" and round_trip:
                    boxes, finish = stair_round_trip_course(parameters, course_seed)
                    platform = next(box for box in boxes if box.name == "stride_stair_platform")
                else:
                    boxes, finish = terrain_course(kind, parameters, course_seed)
                    if kind == "stairs":
                        platform = boxes[-1]
                if kind == "ramp" and not downhill and config.ramp_exit_clearance_m:
                    platform = boxes[-1]
                    finish = (
                        platform.center_m[0] + platform.half_size_m[0]
                        + config.ramp_exit_clearance_m
                    )
                if kind == "stairs" and not downhill and config.stair_exit_clearance_m:
                    platform_end_x = platform.center_m[0] + platform.half_size_m[0]
                    if round_trip:
                        finish += config.stair_exit_clearance_m
                    else:
                        finish = platform_end_x + config.stair_exit_clearance_m
                    if self.platform_indices.numel() and level == self.num_levels - 1:
                        self.platform_start_xz = torch.tensor(
                            (platform_end_x - 0.75, platform.center_m[2] + platform.half_size_m[2]),
                            device=gs.device,
                        )
                origin_y = 4.0 * ((terrain_index - 1) * self.num_levels + level)
                self._origin_y[terrain_index, level] = origin_y
                self._finish_x[terrain_index, level] = finish
                self.courses.append(
                    {
                        "terrain": kind,
                        "level": level,
                        "parameters": asdict(parameters),
                        "seed": course_seed,
                        "finish_x_m": finish,
                        **({"direction": "downhill"} if downhill else {}),
                        **({"round_trip": True} if round_trip else {}),
                        **(
                            {"layout": layout}
                            if (kind == "obstacles" and layout_count > 1)
                            or (kind == "rubble" and rubble_layout_count > 1)
                            else {}
                        ),
                    }
                )
                if kind in ROUGH_KINDS:
                    rough_lanes.append((origin_y, rough_heightfield(kind, parameters, course_seed)))
                for index, box in enumerate(boxes):
                    x, y, z = box.center_m
                    hx, hy, hz = box.half_size_m
                    pitch = box.pitch_rad
                    scene.add_entity(
                        gs.morphs.Box(
                            pos=(x, y + origin_y, z),
                            quat=box.quat_wxyz,
                            size=(2 * hx, 2 * hy, 2 * hz),
                            fixed=True,
                            visualization=False,
                            batch_fixed_verts=False,
                        ),
                        material=ground,
                    )
                    self._surfaces[terrain_index, level, index] = torch.tensor(
                        (
                            x + hz * sin(pitch),
                            y,
                            z + hz * cos(pitch),
                            hx * cos(pitch),
                            hy,
                            -tan(pitch),
                        ),
                        device=gs.device,
                    )

        self._heightfield = None
        if rough_lanes:
            # Genesis supports one collidable height field per scene. Place the
            # rough courses side by side in that field, with flat gaps.
            first_y, first = rough_lanes[0]
            last_y = rough_lanes[-1][0]
            nx, ny = first.shape
            width = round((last_y - first_y) / ROUGH_CELL_M) + ny
            heights = np.zeros((nx, width), dtype=first.dtype)
            for center_y, lane in rough_lanes:
                start = round((center_y - first_y) / ROUGH_CELL_M)
                heights[:, start : start + ny] = lane
            self._heightfield = scene.add_entity(
                gs.morphs.Terrain(
                    pos=(template.start_x_m, first_y - (ny - 1) * ROUGH_CELL_M / 2, 0),
                    horizontal_scale=ROUGH_CELL_M,
                    vertical_scale=ROUGH_UNIT_M,
                    height_field=heights,
                    visualization=False,
                ),
                material=ground,
            )

    def origin_y(self) -> torch.Tensor:
        return self._origin_y[self._physical_course, self.level]

    def spawn_surface_m(self) -> torch.Tensor:
        return self._spawn_surface_m[self._physical_course, self.level]

    def height_at(
        self, positions_xy: torch.Tensor, *, env_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return course surface heights for each environment's world-frame query points."""
        local_x = positions_xy[..., 0]
        courses = (
            self._physical_course if env_indices is None else self._physical_course[env_indices]
        )
        levels = self.level if env_indices is None else self.level[env_indices]
        local_y = positions_xy[..., 1] - self._origin_y[courses, levels, None]
        surfaces = self._surfaces[courses, levels]
        x, y, z, hx, hy, slope = surfaces.unbind(dim=-1)
        dx = local_x[..., None] - x[:, None]
        dy = local_y[..., None] - y[:, None]
        on_top = (dx.abs() <= hx[:, None]) & (dy.abs() <= hy[:, None])
        boxes = torch.where(on_top, z[:, None] + slope[:, None] * dx, 0).amax(dim=-1)
        if self._heightfield is not None:
            rough = self._heightfield.get_terrain_height(
                positions_xy.contiguous(), envs_idx=env_indices
            )
            boxes = torch.maximum(boxes, rough.nan_to_num(nan=0))
        return boxes.clamp_min(0)

    def critic_heights(self, base_pos: torch.Tensor, quat_wxyz: torch.Tensor) -> torch.Tensor:
        probes = heading_probe_positions_xy(base_pos, quat_wxyz, self._probes)
        return base_pos[:, 2:3] - self.height_at(probes)

    def route_status(self, base_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        offset_y_m = (base_pos[:, 1] - self.origin_y()).abs()
        outside = offset_y_m > self._route_half_width_m[self.kind]
        crossed = (base_pos[:, 0] >= self._finish_x[self._physical_course, self.level]) & ~outside
        return self.crossing & crossed, self.crossing & outside

    def finish_x_m(self) -> torch.Tensor:
        """Return each environment's route finish in world X."""
        return self._finish_x[self._physical_course, self.level]

    def landing_mask(self) -> torch.Tensor:
        """Select ascending stair crossings for the exit landing reward."""
        stairs = KINDS.index("stairs")
        return self.crossing & (self.kind == stairs) & ~self.downhill

    def advance(self, done: torch.Tensor, success: torch.Tensor, outside: torch.Tensor) -> None:
        failure = done & self.crossing & ~success
        if self.platform_indices.numel():
            success = success.clone()
            self._platform_results[0] += success[self.platform_indices].sum()
            self._platform_results[1] += failure[self.platform_indices].sum()
            success[self.platform_indices] = False
            failure[self.platform_indices] = False
        index = self._route_offset + self.level
        outcomes = torch.stack((success, failure, outside)).long()
        self._route_events.flatten(1).scatter_add_(1, index.expand_as(outcomes), outcomes)
        if self._obstacle_speeds_m_s or self._obstacle_layout_events is not None:
            obstacles = self._obstacle_indices
            obstacle_levels = self.level[obstacles]
            events = outcomes[:, obstacles]
            if self._obstacle_speeds_m_s:
                speed_level = self._obstacle_speed_indices * self.num_levels + obstacle_levels
                self._obstacle_events.flatten(1).scatter_add_(
                    1, speed_level.expand_as(events), events
                )
            if self._obstacle_layout_events is not None:
                layout_level = self._obstacle_layout * self.num_levels + obstacle_levels
                self._obstacle_layout_events.flatten(1).scatter_add_(
                    1, layout_level.expand_as(events), events
                )
        if self._rubble_layout_events is not None:
            rubble = self._rubble_indices
            layout_level = self._rubble_layout * self.num_levels + self.level[rubble]
            events = outcomes[:, rubble]
            self._rubble_layout_events.flatten(1).scatter_add_(
                1, layout_level.expand_as(events), events
            )
        self.level = (self.level + success.long() - failure.long()).clamp(0, self.num_levels - 1)
        if self._fixed_max_indices.numel():
            self.level[self._fixed_max_indices] = self.num_levels - 1

    def metrics(self, sampled_commands: torch.Tensor | None = None) -> dict:
        stairs = KINDS.index("stairs")
        counts = torch.bincount(
            self._route_offset + self.level, minlength=self._route_events[0].numel()
        ).reshape_as(self._route_events[0])
        platform_count = self.platform_indices.numel()
        counts[stairs, -1] -= platform_count
        summary = torch.cat((counts[None], self._route_events)).cpu()
        metrics = {"stair_direction": {}}
        for direction, row in (("uphill", stairs), ("downhill", self._downhill_stair_row)):
            levels, wins, failures, _ = summary[:, row].tolist()
            metrics["stair_direction"][direction] = {
                "environments": sum(levels),
                "crossings": wins,
                "failures": failures,
            }
        # Preserve the original totals, including round trips but excluding platform starts.
        summary[:, stairs] += summary[:, len(self.kinds) :].sum(dim=1)
        for key, values in zip(("level_counts", "crossings", "failures"), summary[:3]):
            metrics[key] = values[: len(self.kinds)].tolist()
        if self._crossing_speed_groups:
            metrics["crossing_speed"] = {}
            for kind, (indices, speeds) in self._crossing_speed_groups.items():
                group = {"speeds_m_s": speeds, "environments": indices.numel()}
                if sampled_commands is not None:
                    group["command_steps"] = _straight_command_steps(
                        sampled_commands[:, indices], speeds
                    )
                metrics["crossing_speed"][kind] = group
        if self._obstacle_layout_events is not None:
            wins, failures, exits = self._obstacle_layout_events.tolist()
            metrics["obstacle_layouts"] = {
                "crossings": wins,
                "failures": failures,
                "route_exits": exits,
            }
        if self._rubble_layout_events is not None:
            wins, failures, exits = self._rubble_layout_events.tolist()
            metrics["rubble_layouts"] = {
                "crossings": wins,
                "failures": failures,
                "route_exits": exits,
            }
        if platform_count:
            wins, failures = self._platform_results.tolist()
            metrics["stair_platform"] = {
                "environments": platform_count,
                "crossings": wins,
                "failures": failures,
            }
        if self._round_trip_indices.numel():
            wins, failures, exits = summary[1:, self._round_trip_row].tolist()
            metrics["stair_round_trip"] = {
                "environments": self._round_trip_indices.numel(),
                "crossings": wins,
                "failures": failures,
                "route_exits": exits,
            }
        if self._obstacle_speeds_m_s:
            wins, failures, exits = self._obstacle_events.tolist()
            obstacle_metrics = {
                "speeds_m_s": self._obstacle_speeds_m_s,
                "crossings": wins,
                "failures": failures,
                "lane_exits": exits,
            }
            if sampled_commands is not None:
                obstacle_metrics["command_steps"] = _straight_command_steps(
                    sampled_commands[:, self._obstacle_indices], self._obstacle_speeds_m_s
                )
            metrics["obstacle_speed"] = obstacle_metrics
        return metrics
