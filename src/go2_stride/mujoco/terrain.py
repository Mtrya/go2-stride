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
from go2_stride.mujoco.sim import STAIR_CLEARANCE_SITE


@dataclass(frozen=True)
class TerrainParameters:
    start_x_m: float = 0.65
    width_m: float = 2.0
    ramp_run_m: float = 1.2
    ramp_angle_deg: float = 8.0
    ramp_platform_m: float = 2.0
    stair_count: int = 4
    stair_rise_m: float = 0.045
    stair_tread_m: float = 0.24
    stair_platform_m: float = 2.0
    obstacle_count: int = 4
    obstacle_height_m: float = 0.055
    obstacle_spacing_m: float = 0.45
    obstacle_height_min_ratio: float = 0.65
    rough_height_m: float = 0.12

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
ROUGH_DEVELOPMENT = replace(
    DEVELOPMENT,
    stair_rise_m=0.12,
    obstacle_height_m=0.13,
    obstacle_count=6,
    obstacle_spacing_m=0.35,
)
ROUGH_HELD_OUT = replace(
    ROUGH_DEVELOPMENT,
    ramp_angle_deg=9.5,
    stair_rise_m=0.14,
    stair_tread_m=0.27,
    obstacle_height_m=0.15,
    obstacle_spacing_m=0.38,
    rough_height_m=0.13,
)
TRAINING_SPLITS = ("development", "exploration", "rough-development")
TERRAIN_SETS = {
    "development": (DEVELOPMENT, 103),
    "held-out": (HELD_OUT, 1619),
    "exploration": (EXPLORATION, 2593),
    "rough-development": (ROUGH_DEVELOPMENT, 4919),
    "rough-held-out": (ROUGH_HELD_OUT, 7907),
}
STANDARD_KINDS = ("flat", "ramp", "stairs", "obstacles")
ROUGH_KINDS = ("rough", "rubble")
KINDS = (*STANDARD_KINDS, *ROUGH_KINDS)
ROUGH_CELL_M = 0.05
ROUGH_UNIT_M = 0.001
ROUGH_LENGTH_M = 2.4


def rough_heightfield(kind: str, params: TerrainParameters, seed: int) -> np.ndarray:
    """Elevation samples in millimeters, indexed by course x then y."""
    nx = round(ROUGH_LENGTH_M / ROUGH_CELL_M)
    ny = max(4, round(params.width_m / ROUGH_CELL_M))
    x, y = np.meshgrid(
        np.arange(nx + 1) * ROUGH_CELL_M, np.arange(ny + 1) * ROUGH_CELL_M, indexing="ij"
    )
    rng = np.random.default_rng(seed)
    if kind == "rough":
        heading = rng.uniform(0, 2 * math.pi, size=4)
        phase = rng.uniform(0, 2 * math.pi, size=4)
        wavelength = np.array((0.32, 0.48, 0.72, 1.18))
        angle = x[..., None] * np.cos(heading) + y[..., None] * np.sin(heading)
        waves = np.cos(2 * math.pi * angle / wavelength + phase)
        heights = 0.5 + waves @ np.array((0.12, 0.10, 0.16, 0.12))
    elif kind == "rubble":
        ix = (x / (5 * ROUGH_CELL_M)).astype(int)
        iy = (y / (4 * ROUGH_CELL_M)).astype(int)
        tiles = rng.random((ix.max() + 1, iy.max() + 1))
        heights = tiles[ix, iy]
    else:
        raise ValueError(f"Unknown rough terrain {kind!r}")
    # Both ends and both sides meet the surrounding ground plane.
    edge = np.minimum.reduce((x, x.max() - x, y, y.max() - y))
    heights *= np.clip(edge / 0.15, 0, 1)
    return np.rint(heights * params.rough_height_m / ROUGH_UNIT_M).astype(np.int16)


def _add_heightfield(
    scene: ET.Element, world: ET.Element, kind: str, params: TerrainParameters, seed: int
) -> None:
    samples = rough_heightfield(kind, params, seed)
    x_half, y_half = tuple((count - 1) * ROUGH_CELL_M / 2 for count in samples.shape)
    z_max = max(int(samples.max()), 1) * ROUGH_UNIT_M
    # Local x points along world +y and local y along world -x. The rotation
    # puts MuJoCo's cell diagonal on the same world diagonal as Genesis.
    # XML row order is the reverse of the compiled field's row order.
    asset = ET.SubElement(scene, "asset")
    ET.SubElement(
        asset,
        "hfield",
        {
            "name": "stride_rough_heightfield",
            "size": f"{y_half} {x_half} {z_max} 0.05",
            "nrow": str(samples.shape[0]),
            "ncol": str(samples.shape[1]),
            "elevation": " ".join(map(str, samples.ravel())),
        },
    )
    ET.SubElement(
        world,
        "geom",
        {
            "name": "stride_rough_surface",
            "type": "hfield",
            "hfield": "stride_rough_heightfield",
            "pos": f"{params.start_x_m + x_half} 0 0",
            "quat": f"{math.sqrt(0.5)} 0 0 {math.sqrt(0.5)}",
            "rgba": "0.52 0.53 0.52 1",
        },
    )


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
    if kind in ROUGH_KINDS:
        return [], x + ROUGH_LENGTH_M + 0.15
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
        platform = _platform(
            "stride_ramp_platform", x + run, params.ramp_platform_m, rise, params.width_m
        )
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
                params.stair_platform_m,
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


def descending_course(
    kind: str, params: TerrainParameters, seed: int
) -> tuple[list[TerrainBox], float, float]:
    """Return a +x descent, its ground-level finish, and the start platform height."""
    if kind not in ("ramp", "stairs"):
        raise ValueError("Descending courses require a ramp or stairs")
    boxes, _ = terrain_course(kind, params, seed)
    platform = boxes[-1]
    platform_x, _, platform_z = platform.center_m
    pivot = platform_x - platform.half_size_m[0] + params.start_x_m
    descending = [
        replace(
            box,
            center_m=(pivot - box.center_m[0], *box.center_m[1:]),
            pitch_rad=-box.pitch_rad,
        )
        for box in boxes
    ]
    return descending, pivot - params.start_x_m + 0.35, platform_z + platform.half_size_m[2]


def _add_stair_descent(
    boxes: list[TerrainBox], params: TerrainParameters
) -> tuple[list[TerrainBox], float]:
    platform = boxes[-1]
    platform_end = platform.center_m[0] + platform.half_size_m[0]
    descent = [
        replace(
            step,
            name=f"stride_descent_{index}",
            center_m=(platform_end + (index + 0.5) * params.stair_tread_m, *step.center_m[1:]),
        )
        for index, step in enumerate(reversed(boxes[:-2]))
    ]
    return [*boxes, *descent], platform_end + len(descent) * params.stair_tread_m + 0.35


def _join_stair_top(
    world: ET.Element, boxes: list[TerrainBox], stair_count: int
) -> list[TerrainBox]:
    """Remove the internal contact faces between the highest tread and the landing."""
    steps, platform = boxes[:stair_count], boxes[stair_count]

    def far_x(box: TerrainBox) -> float:
        return box.center_m[0] + box.half_size_m[0]

    # Clearance refers to the original treads, including on a mirrored downhill course.
    edge = max(steps, key=far_x)
    ET.SubElement(
        world,
        "site",
        {
            "name": STAIR_CLEARANCE_SITE,
            "pos": f"{far_x(edge)} 0 {edge.center_m[2] + edge.half_size_m[2]}",
            "size": "0.001",
            "rgba": "0 0 0 0",
        },
    )
    top = (steps[-1], platform)
    left = min(box.center_m[0] - box.half_size_m[0] for box in top)
    right = max(map(far_x, top))
    joined = replace(
        platform,
        center_m=((left + right) / 2, *platform.center_m[1:]),
        half_size_m=((right - left) / 2, *platform.half_size_m[1:]),
    )
    return [*steps[:-1], joined, *boxes[stair_count + 1 :]]


def _overlap_treads(boxes: list[TerrainBox], stair_count: int) -> list[TerrainBox]:
    """Extend each lower box half a tread under its taller neighbour."""
    # The joined landing separates the climb from the optional return flight.
    # Keep the upper box full-depth so a sunken foot never hits its underside.
    top = stair_count - 1
    result = []
    for index, box in enumerate(boxes):
        if index == top:
            result.append(box)
            continue
        higher = boxes[index + 1 if index < top else index - 1]
        x, y, z = box.center_m
        dx, dy, dz = box.half_size_m
        shift = dx / 2
        result.append(
            replace(
                box,
                center_m=(x + math.copysign(shift, higher.center_m[0] - x), y, z),
                half_size_m=(dx + shift, dy, dz),
            )
        )
    return result


def _write_robot(source: Path, target: Path, foot_contact_time_s: float | None) -> None:
    if foot_contact_time_s is None:
        shutil.copyfile(source, target)
        return
    # Menagerie's foot geoms have priority over both the floor and the heightfield.
    model = ET.parse(source)
    foot = model.find(".//default[@class='foot']/geom")
    if foot is None:
        raise ValueError("Missing foot contact defaults in the Go2 model")
    foot.set("solref", f"{foot_contact_time_s} 1")
    model.write(target, encoding="unicode")


def stair_round_trip_course(params: TerrainParameters, seed: int) -> tuple[list[TerrainBox], float]:
    """Return an ascending stair course followed by a stepped descent in the same lane."""
    boxes, _ = terrain_course("stairs", params, seed)
    return _add_stair_descent(boxes, params)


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
    descending: bool = False,
    stair_descent: bool = False,
    continuous_stair_top: bool = False,
    overlapping_stairs: bool = False,
    foot_contact_time_s: float | None = None,
) -> Path:
    """Make a portable scene directory with the pinned model, scenario data, and schedules."""
    if kind not in KINDS:
        raise ValueError(f"Unknown terrain {kind!r}")
    if split not in TERRAIN_SETS:
        raise ValueError(f"Unknown terrain set {split!r}")
    if stair_descent and (kind != "stairs" or descending):
        raise ValueError("A descent after climbing requires an ascending stair course")
    continuous_stair_top = continuous_stair_top or overlapping_stairs
    if continuous_stair_top and kind != "stairs":
        raise ValueError("A continuous landing or overlapping treads require stairs")
    if foot_contact_time_s is not None and (
        kind not in ROUGH_KINDS
        or not math.isfinite(foot_contact_time_s)
        or foot_contact_time_s <= 0
    ):
        raise ValueError("Foot contact time must be positive and used on a heightfield")
    params, default_seed = TERRAIN_SETS[split]
    params = replace(params, **(parameter_overrides or {}))
    seed = default_seed if seed is None else seed
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    source = default_go2_scene_path()
    scene = ET.parse(source)
    if descending:
        boxes, route_goal, spawn_surface = descending_course(kind, params, seed)
    else:
        boxes, route_goal = terrain_course(kind, params, seed)
        if stair_descent:
            boxes, route_goal = _add_stair_descent(boxes, params)
    world = scene.getroot().find("worldbody")
    if continuous_stair_top:
        boxes = _join_stair_top(world, boxes, params.stair_count)
    if overlapping_stairs:
        boxes = _overlap_treads(boxes, params.stair_count)
    for box in boxes:
        _add_box(world, box)
    if kind in ROUGH_KINDS:
        _add_heightfield(scene.getroot(), world, kind, params, seed)
    regular = _regular_schedule(kind, route_goal)
    extreme = (
        CommandSegment(0.6, 0, 0, 0),
        CommandSegment(1.2, COMMAND_LIMITS[0], 0, 0),
        CommandSegment(3.0, COMMAND_LIMITS[0], COMMAND_LIMITS[1], COMMAND_LIMITS[2]),
        CommandSegment(0.8, 0, 0, 0),
    )

    directory.mkdir(parents=True, exist_ok=False)
    _write_robot(source.with_name("go2.xml"), directory / "go2.xml", foot_contact_time_s)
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
    if descending:
        metadata["spawn_surface_height_m"] = spawn_surface
    if continuous_stair_top:
        metadata["continuous_stair_top"] = True
    if overlapping_stairs:
        metadata["overlapping_stairs"] = True
    if foot_contact_time_s is not None:
        metadata["foot_contact_time_s"] = foot_contact_time_s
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
    parser.add_argument("--seed", type=int, help="Override the split's terrain seed")
    parser.add_argument("--parameters", type=Path, help="JSON overrides for the terrain dimensions")
    parser.add_argument(
        "--continuous-stair-top",
        action="store_true",
        help="Use one collision box for the highest tread and landing on stairs",
    )
    args = parser.parse_args(argv)
    if args.continuous_stair_top and args.kind != "stairs":
        parser.error("--continuous-stair-top requires stairs")
    overrides = json.loads(args.parameters.read_text()) if args.parameters else None
    path = generate_terrain(
        args.output,
        args.kind,
        args.split,
        seed=args.seed,
        parameter_overrides=overrides,
        continuous_stair_top=args.continuous_stair_top,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
