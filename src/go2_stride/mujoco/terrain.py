"""Generate reproducible MuJoCo terrain scenes and their command schedules."""

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT, default_go2_scene_path
from go2_stride.interface import COMMAND_LIMITS
from go2_stride.mujoco.eval import DEFAULT_EVAL_SCHEDULE, CommandSegment


@dataclass(frozen=True)
class TerrainParameters:
    start_x_m: float = 0.65
    width_m: float = 2.0
    ramp_run_m: float = 1.2
    ramp_angle_deg: float = 8.0
    stair_count: int = 4
    stair_rise_m: float = 0.045
    stair_tread_m: float = 0.24
    obstacle_count: int = 4
    obstacle_height_m: float = 0.055
    obstacle_spacing_m: float = 0.45
    obstacle_height_min_ratio: float = 0.65

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or value <= 0 for value in asdict(self).values()):
            raise ValueError("Terrain dimensions and counts must be positive and finite")
        if self.ramp_angle_deg >= 45:
            raise ValueError("Ramp angle must be less than 45 degrees")
        if type(self.stair_count) is not int or type(self.obstacle_count) is not int:
            raise ValueError("Terrain counts must be integers")
        if self.obstacle_height_min_ratio > 1:
            raise ValueError("Minimum obstacle height ratio must be at most one")
        if self.obstacle_spacing_m < 0.3:
            raise ValueError("Obstacle spacing must be at least 0.3 m to keep gaps between blocks")


DEVELOPMENT = TerrainParameters()
HELD_OUT = replace(
    DEVELOPMENT,
    ramp_angle_deg=10,
    stair_rise_m=0.05,
    stair_tread_m=0.26,
    obstacle_height_m=0.06,
    obstacle_spacing_m=0.48,
)
EXPLORATION = replace(
    DEVELOPMENT,
    start_x_m=0.95,
    stair_rise_m=0.080,
    obstacle_height_m=0.080,
    obstacle_height_min_ratio=1.0,
)
TERRAIN_SETS = {
    "development": (DEVELOPMENT, 103),
    "held-out": (HELD_OUT, 1619),
    "exploration": (EXPLORATION, 2593),
}
KINDS = ("flat", "ramp", "stairs", "obstacles")


@dataclass(frozen=True)
class TerrainBox:
    name: str
    center_m: tuple[float, float, float]
    half_size_m: tuple[float, float, float]
    pitch_rad: float = 0.0

    @property
    def quat_wxyz(self) -> tuple[float, float, float, float]:
        return (math.cos(self.pitch_rad / 2), 0, math.sin(self.pitch_rad / 2), 0)


def _add_box(world: ET.Element, box: TerrainBox) -> None:
    args = {
        "name": box.name,
        "type": "box",
        "pos": " ".join(map(str, box.center_m)),
        "size": " ".join(map(str, box.half_size_m)),
        "rgba": "0.52 0.53 0.52 1",
    }
    if box.pitch_rad:
        args["quat"] = " ".join(map(str, box.quat_wxyz))
    ET.SubElement(world, "geom", args)


def _platform(name: str, start: float, length: float, height: float, width: float) -> TerrainBox:
    return TerrainBox(
        name, (start + length / 2, 0, height / 2), (length / 2, width / 2, height / 2)
    )


def terrain_course(
    kind: str, params: TerrainParameters, seed: int
) -> tuple[list[TerrainBox], float]:
    """Resolve collision boxes and the finish position in the course frame."""
    x = params.start_x_m
    if kind == "flat":
        return [], 1.2
    if kind == "ramp":
        angle = math.radians(params.ramp_angle_deg)
        run = params.ramp_run_m
        rise = run * math.tan(angle)
        half_thickness = 0.08
        ramp = TerrainBox(
            "stride_ramp",
            (
                x + run / 2 + half_thickness * math.sin(angle),
                0,
                rise / 2 - half_thickness * math.cos(angle),
            ),
            (run / (2 * math.cos(angle)), params.width_m / 2, half_thickness),
            -angle,
        )
        platform = _platform("stride_ramp_platform", x + run, 2.0, rise, params.width_m)
        return [ramp, platform], x + run + 0.2
    if kind == "stairs":
        boxes = []
        for step in range(params.stair_count):
            boxes.append(
                _platform(
                    f"stride_step_{step}",
                    x + step * params.stair_tread_m,
                    params.stair_tread_m,
                    (step + 1) * params.stair_rise_m,
                    params.width_m,
                )
            )
        end = x + params.stair_count * params.stair_tread_m
        boxes.append(
            _platform(
                "stride_stair_platform",
                end,
                2.0,
                params.stair_count * params.stair_rise_m,
                params.width_m,
            )
        )
        return boxes, end + 0.2

    if kind != "obstacles":
        raise ValueError(f"Unknown terrain {kind!r}")
    rng = np.random.default_rng(seed)
    boxes = []
    for index in range(params.obstacle_count):
        half_length = float(rng.uniform(0.055, 0.09))
        half_width = float(rng.uniform(0.18, 0.28))
        height = params.obstacle_height_m * float(
            rng.uniform(params.obstacle_height_min_ratio, 1.0)
        )
        center_x = x + index * params.obstacle_spacing_m + float(rng.uniform(-0.035, 0.035))
        center_y = float(rng.uniform(-0.12, 0.12))
        boxes.append(
            TerrainBox(
                f"stride_obstacle_{index}",
                (center_x, center_y, height / 2),
                (half_length, half_width, height / 2),
            )
        )
    return boxes, x + (params.obstacle_count - 1) * params.obstacle_spacing_m + 0.25


def route_half_width_m(kind: str, params: TerrainParameters) -> float:
    """Return the lateral limit of the course around its centerline."""
    half_width = params.width_m / 2
    return min(half_width, 0.35) if kind == "obstacles" else half_width


def _regular_schedule(kind: str, route_goal_x_m: float) -> tuple[CommandSegment, ...]:
    if kind == "flat":
        return DEFAULT_EVAL_SCHEDULE
    # Leave the turns and lateral commands for after the nominal obstacle crossing.
    forward_duration_s = math.ceil(route_goal_x_m / (0.34 * 0.02)) * 0.02
    return (
        CommandSegment(0.6, 0, 0, 0),
        CommandSegment(0.8, 0.18, 0, 0),
        CommandSegment(forward_duration_s, 0.34, 0, 0),
        CommandSegment(0.8, 0.22, 0.10, 0.25),
        CommandSegment(0.8, 0.18, -0.10, -0.25),
        CommandSegment(1.0, 0, 0, 0),
    )


def generate_terrain(
    directory: Path,
    kind: str,
    split: str = "development",
    *,
    seed: int | None = None,
    parameter_overrides: dict | None = None,
) -> Path:
    """Make a portable scene directory with the pinned model, scenario data, and schedules."""
    if kind not in KINDS:
        raise ValueError(f"Unknown terrain {kind!r}")
    if split not in TERRAIN_SETS:
        raise ValueError(f"Unknown terrain set {split!r}")
    params, default_seed = TERRAIN_SETS[split]
    params = replace(params, **(parameter_overrides or {}))
    seed = default_seed if seed is None else seed
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    source = default_go2_scene_path()
    scene = ET.parse(source)
    boxes, route_goal = terrain_course(kind, params, seed)
    world = scene.getroot().find("worldbody")
    for box in boxes:
        _add_box(world, box)
    regular = _regular_schedule(kind, route_goal)
    extreme = (
        CommandSegment(0.6, 0, 0, 0),
        CommandSegment(1.2, COMMAND_LIMITS[0], 0, 0),
        CommandSegment(3.0, COMMAND_LIMITS[0], COMMAND_LIMITS[1], COMMAND_LIMITS[2]),
        CommandSegment(0.8, 0, 0, 0),
    )

    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source.with_name("go2.xml"), directory / "go2.xml")
    shutil.copytree(source.with_name("assets"), directory / "assets")
    shutil.copyfile(source.with_name("LICENSE"), directory / "LICENSE")
    path = directory / "scene.xml"
    ET.indent(scene)
    scene.write(path, encoding="unicode")
    metadata = {
        "terrain": kind,
        "split": split,
        "seed": seed,
        "parameters": asdict(params),
        "menagerie_commit": MUJOCO_MENAGERIE_COMMIT,
        "route_goal_x_m": route_goal,
        "route_half_width_m": route_half_width_m(kind, params),
    }
    (directory / "terrain.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for filename, commands in (("regular.json", regular), ("extreme.json", extreme)):
        (directory / filename).write_text(
            json.dumps([asdict(item) for item in commands], indent=2) + "\n"
        )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("output", type=Path, help="New directory for the scene and schedules")
    parser.add_argument("--split", choices=TERRAIN_SETS, default="development")
    parser.add_argument("--seed", type=int, help="Override the split's obstacle layout seed")
    parser.add_argument("--parameters", type=Path, help="JSON overrides for the terrain dimensions")
    args = parser.parse_args(argv)
    overrides = json.loads(args.parameters.read_text()) if args.parameters else None
    path = generate_terrain(
        args.output, args.kind, args.split, seed=args.seed, parameter_overrides=overrides
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
