"""Verify a completed checkpoint and its training log for the #409 development run."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from hashlib import file_digest
from math import isclose
from pathlib import Path

from go2_stride.genesis.continuation import build_model_settings, read_settings
from go2_stride.genesis.terrain_commands import ManeuverPhase
from go2_stride.interface import ControlConfig
from go2_stride.mujoco.terrain import KINDS, TERRAIN_SETS, terrain_course
from go2_stride.perception import HEIGHT_PROBES_M
from go2_stride.rl.policy import load_policy

RECIPE = Path(__file__).resolve().parents[1] / "configs/rough-terrain-perceptive-development.toml"
PHASES = tuple(phase.name.lower() for phase in ManeuverPhase if phase != ManeuverPhase.INACTIVE)
TERRAIN_ORDER = ("flat", "ramp", "stairs", "obstacles", "rough", "rubble")
MANEUVER_TERRAINS = ("ramp", "rough", "rubble")
ABLATIONS = {
    "no-hip": ("environment", "hip_pos", 0.0),
    "no-maneuvers": ("terrain", "maneuver_fraction", 0.0),
    "no-sagittal": ("ppo", "sagittal_augmentation", False),
}
COMMAND_MODES = (
    "stop",
    "forward",
    "left",
    "turn_left",
    "backward",
    "right",
    "turn_right",
    "combined",
)


LEGACY_DEFAULTS = {
    "control": {
        "standing_height_target_m": ControlConfig.standing_height_target_m,
        "standing_spawn_height_m": ControlConfig.standing_spawn_height_m,
    },
    "environment": {
        "sprint_min_forward_m_s": None,
        "sprint_base_height_scale": 1.0,
        "sprint_vertical_velocity_scale": 1.0,
    },
    "terrain": {"downhill_fraction": 0.0},
}


def with_legacy_defaults(config: dict) -> dict:
    """Interpret absent fields using the behavior before they were introduced."""
    return config | {
        section: defaults | config[section] for section, defaults in LEGACY_DEFAULTS.items()
    }


def verify_course_manifest(courses: list, recipe: dict) -> int:
    """Check the course metadata written by the frozen #409 trainer."""
    settings = recipe["terrain"]
    template, _ = TERRAIN_SETS[settings["course_split"]]
    levels = len(settings["ramp_angles_deg"])
    expected = {}
    for kind in KINDS[1:]:
        layouts = settings["obstacle_layouts_per_level"] if kind == "obstacles" else 1
        for layout in range(layouts):
            for level in range(levels):
                parameters = replace(
                    template,
                    ramp_angle_deg=settings["ramp_angles_deg"][level],
                    stair_rise_m=settings["stair_rises_m"][level],
                    obstacle_height_m=settings["obstacle_heights_m"][level],
                    rough_height_m=settings["rough_heights_m"][level],
                )
                seed = (
                    ((recipe["training"]["seed"] + 1) << 32)
                    + (layout << 16)
                    + KINDS.index(kind) * levels
                    + level
                )
                _, finish = terrain_course(kind, parameters, seed)
                expected[kind, layout, level] = (seed, asdict(parameters), finish)

    for course in courses:
        key = (course["terrain"], course.get("layout", 0), course["level"])
        observed = (course["seed"], course["parameters"], course["finish_x_m"])
        if expected.pop(key, None) != observed:
            raise ValueError(f"Unexpected or repeated course in the training manifest: {key}")
    if expected:
        raise ValueError(f"Courses missing from the training manifest: {list(expected)}")
    return len(courses)


def count_matrix(metrics: dict, key: str, rows: int, levels: int, update: int) -> list:
    matrix = metrics[key]
    if (
        len(matrix) != rows
        or any(len(row) != levels for row in matrix)
        or any(type(n) is not int or n < 0 for row in matrix for n in row)
    ):
        raise ValueError(f"Invalid terrain {key} matrix at update {update}")
    return matrix


def terrain_matrix(metrics: dict, key: str, levels: int, update: int) -> dict:
    matrix = count_matrix(metrics, key, len(TERRAIN_ORDER), levels, update)
    return dict(zip(TERRAIN_ORDER, matrix, strict=True))


def record_obstacle_breakdown(metrics, buckets, exits_key, totals, levels, update, previous):
    report = {}
    for key in ("crossings", "failures", exits_key):
        matrix = count_matrix(metrics, key, len(buckets), levels, update)
        if key in totals and [sum(column) for column in zip(*matrix, strict=True)] != totals[key]:
            raise ValueError(
                f"Obstacle {key} breakdown differs from terrain totals at update {update}"
            )
        if previous and any(
            curr < last
            for row, last_row in zip(matrix, previous[key], strict=True)
            for curr, last in zip(row, last_row, strict=True)
        ):
            raise ValueError(f"Cumulative obstacle {key} breakdown decreased at update {update}")
        report[key] = matrix
    if any(
        exits > failures
        for exit_row, failure_row in zip(report[exits_key], report["failures"], strict=True)
        for exits, failures in zip(exit_row, failure_row, strict=True)
    ):
        raise ValueError(f"Obstacle exits exceed obstacle failures at update {update}")
    first = previous["first_crossing_update"] if previous else [None] * len(buckets)
    report["first_crossing_update"] = [
        update if first_update is None and any(row) else first_update
        for first_update, row in zip(first, report["crossings"], strict=True)
    ]
    return report


def verify_recipe(config: dict, recipe: dict) -> None:
    training = recipe["training"]
    if config["training"] != training or "initial_checkpoint" in config:
        raise ValueError("Expected the prescribed training budget and training from scratch")
    for section in ("environment", "terrain", "ppo"):
        observed = config[section]
        if section == "ppo":
            observed = {"sagittal_augmentation": False, **observed}
        for key, value in recipe[section].items():
            if observed[key] != value:
                raise ValueError(f"Run settings differ from the recipe at {section}.{key}")


def comparison_recipe(
    recipe: dict,
    config: dict,
    baseline: Path,
    *,
    ablation: str | None,
    batch_minibatch_size: int | None,
    seed: int | None,
) -> dict:
    reference = with_legacy_defaults(json.loads(baseline.read_text(encoding="utf-8")))
    verify_recipe(reference, recipe)
    if ablation is None:
        section, key, value = "ppo", "minibatch_size", batch_minibatch_size
        training = recipe["training"] | {"num_envs": 1024, "iterations": 300}
    else:
        section, key, value = ABLATIONS[ablation]
        training = recipe["training"] | {"iterations": 800}
    if seed is not None:
        training["seed"] = seed
    expected = recipe | {"training": training, section: recipe[section] | {key: value}}
    if "physics" in reference and config.get("physics") != reference["physics"]:
        raise ValueError("Physics settings differ from the baseline")
    for name in ("control", "policy", "environment", "terrain", "ppo"):
        requested = reference[name].copy()
        if name == section:
            requested[key] = value
        observed = config[name].copy()
        if name == "terrain" and training["seed"] != reference["training"]["seed"]:
            if "courses" in requested and "courses" not in observed:
                raise ValueError("Missing course manifest for the comparison seed")
            requested.pop("courses", None)
            observed.pop("courses", None)
        if name == "ppo":
            observed.setdefault("sagittal_augmentation", False)
        if observed != requested:
            mismatches = sorted(
                k
                for k in observed.keys() | requested.keys()
                if k not in observed or k not in requested or observed[k] != requested[k]
            )
            raise ValueError(f"Unexpected {name} differences from the baseline: {mismatches}")
    return expected


def inspect_run(
    directory: Path,
    update: int,
    expected_sha256: str | None = None,
    *,
    ablation: str | None = None,
    baseline_config: Path | None = None,
    batch_minibatch_size: int | None = None,
    seed: int | None = None,
) -> dict:
    recipe = read_settings(RECIPE)
    config = with_legacy_defaults(
        json.loads((directory / "config.json").read_text(encoding="utf-8"))
    )
    if batch_minibatch_size is not None and (batch_minibatch_size <= 0 or ablation is not None):
        raise ValueError("A batch comparison requires a positive minibatch size and no ablation")
    if (ablation is not None or batch_minibatch_size is not None) != (baseline_config is not None):
        raise ValueError("Specify a comparison and the original run's config.json together")
    if seed is not None and (seed < 0 or baseline_config is None):
        raise ValueError("A comparison must specify a nonnegative seed")
    if baseline_config is not None:
        recipe = comparison_recipe(
            recipe,
            config,
            baseline_config,
            ablation=ablation,
            batch_minibatch_size=batch_minibatch_size,
            seed=seed,
        )
    verify_recipe(config, recipe)
    training = recipe["training"]
    if not 0 < update <= training["iterations"] or update % training["checkpoint_every"]:
        raise ValueError("Choose a saved update from the prescribed recipe")

    num_envs = training["num_envs"]
    steps = num_envs * training["rollout_steps"]
    ramp_updates = recipe["environment"]["height_scan_noise"]["ramp_updates"]
    if tuple(config["terrain"]["kind_order"]) != TERRAIN_ORDER:
        raise ValueError("Unexpected terrain kind order in the run settings")
    courses = config["terrain"].get("courses")
    verified_courses = verify_course_manifest(courses, recipe) if courses is not None else None
    levels = len(recipe["terrain"]["ramp_angles_deg"])
    totals = {kind: Counter(dict.fromkeys(PHASES, 0)) for kind in TERRAIN_ORDER}
    first_maneuver = {kind: dict.fromkeys(PHASES) for kind in MANEUVER_TERRAINS}
    first_crossing = dict.fromkeys(TERRAIN_ORDER)
    first_above_entry = dict.fromkeys(TERRAIN_ORDER)
    previous_crossings = {kind: [0] * levels for kind in TERRAIN_ORDER}
    failure_counts = {kind: [0] * levels for kind in TERRAIN_ORDER}
    noise_modes_seen = [False, False, False]
    speeds = recipe["terrain"]["obstacle_crossing_speeds_m_s"]
    layouts = list(range(recipe["terrain"]["obstacle_layouts_per_level"]))
    obstacle_groups = {
        "obstacle_layouts": (layouts, "route_exits"),
        "obstacle_speed": (speeds, "lane_exits"),
    }
    obstacle_reports = {}
    maneuvers_enabled = recipe["terrain"]["maneuver_fraction"] > 0
    command_totals = Counter()
    command_counts_present = batch_minibatch_size is not None
    with (directory / "training.jsonl").open(encoding="utf-8") as stream:
        for i in range(1, update + 1):
            line = stream.readline()
            if not line:
                raise ValueError(f"Training log ends before update {i}")
            row = json.loads(line)
            if row["iteration"] != i or row["transitions"] != i * steps:
                raise ValueError(f"Unexpected iteration or transition count at update {i}")
            commands = row.get("command_step_counts")
            if i == 1 and commands is not None:
                command_counts_present = True
            if (commands is not None) != command_counts_present:
                raise ValueError(f"Inconsistent command step counts at update {i}")
            if commands is not None:
                if (
                    commands.keys() != set(COMMAND_MODES)
                    or any(type(n) is not int or n < 0 for n in commands.values())
                    or sum(commands.values()) != steps
                ):
                    raise ValueError(f"Invalid command step counts at update {i}")
                command_totals.update(commands)
            noise = row["height_scan_noise"]
            if not isclose(noise["scale"], min((i - 1) / ramp_updates, 1.0)):
                raise ValueError(f"Incorrect height noise ramp at update {i}")
            modes = noise["active_modes"]
            if (
                len(modes) != 3
                or any(type(n) is not int or n < 0 for n in modes)
                or (sum(modes) != training["num_envs"])
            ):
                raise ValueError(f"Incorrect height noise mode counts at update {i}")
            if noise["scale"] > 0:
                noise_modes_seen = [seen or n > 0 for seen, n in zip(noise_modes_seen, modes)]
            terrain = row["terrain"]
            level_counts = terrain_matrix(terrain, "level_counts", levels, i)
            crossings = terrain_matrix(terrain, "crossings", levels, i)
            failures = terrain_matrix(terrain, "failures", levels, i)
            if sum(map(sum, level_counts.values())) != num_envs:
                raise ValueError(f"Terrain level counts do not cover {num_envs} envs at update {i}")
            for kind, counts in level_counts.items():
                if any(counts[1:]) and first_above_entry[kind] is None:
                    first_above_entry[kind] = i
                if any(crossings[kind]) and first_crossing[kind] is None:
                    first_crossing[kind] = i
                for prior, current in (
                    (previous_crossings[kind], crossings[kind]),
                    (failure_counts[kind], failures[kind]),
                ):
                    if any(b < a for a, b in zip(prior, current, strict=True)):
                        raise ValueError(f"Cumulative {kind} events decreased at update {i}")
            previous_crossings, failure_counts = crossings, failures
            obstacle_totals = {
                "crossings": crossings["obstacles"],
                "failures": failures["obstacles"],
            }
            for group, (buckets, exits_key) in obstacle_groups.items():
                raw = terrain.get(group)
                if i > 1 and (raw is not None) != (group in obstacle_reports):
                    raise ValueError(f"Inconsistent {group} breakdown at update {i}")
                if raw is None:
                    continue
                prior = obstacle_reports.get(group)
                detail = record_obstacle_breakdown(
                    raw, buckets, exits_key, obstacle_totals, levels, i, prior
                )
                if group == "obstacle_speed":
                    samples = raw["command_steps"]
                    if (
                        raw["speeds_m_s"] != speeds
                        or len(samples) != len(speeds)
                        or any(type(n) is not int or n < 0 for n in samples)
                        or sum(samples) > steps
                    ):
                        raise ValueError(f"Invalid obstacle speed commands at update {i}")
                    detail["cumulative_command_steps"] = [
                        a + b
                        for a, b in zip(
                            samples,
                            prior["cumulative_command_steps"] if prior else [0] * len(speeds),
                            strict=True,
                        )
                    ]
                    detail["speeds_m_s"] = speeds
                else:
                    detail["layout_ids"] = layouts
                obstacle_reports[group] = detail
            coverage = terrain.get("maneuver_command_steps")
            if not maneuvers_enabled:
                if "maneuver_command_steps" in terrain:
                    raise ValueError(f"Disabled maneuvers logged at update {i}")
                continue
            if coverage is None:
                raise ValueError(f"Missing maneuver command steps at update {i}")
            if coverage.keys() != totals.keys():
                raise ValueError(f"Unexpected maneuver terrains at update {i}")
            for kind, counts in coverage.items():
                if counts.keys() != totals[kind].keys() or any(
                    type(n) is not int or n < 0 or (n and kind not in MANEUVER_TERRAINS)
                    for n in counts.values()
                ):
                    raise ValueError(f"Incorrect {kind} maneuver counts at update {i}")
                totals[kind].update(counts)
            for kind, phases in first_maneuver.items():
                for phase, first in phases.items():
                    if first is None and coverage[kind][phase]:
                        phases[phase] = i
            if sum(n for counts in coverage.values() for n in counts.values()) > steps:
                raise ValueError(f"Maneuver counts exceed the rollout at update {i}")

    checkpoint = directory / f"policy-{update:04d}.pt"
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError(f"{checkpoint.name} SHA-256 differs from the expected hash")
    expected = build_model_settings(recipe, terrain_probe_count=len(HEIGHT_PROBES_M))
    policy, control = load_policy(checkpoint)
    for name, actual, target in (
        ("policy", policy.config, expected.policy_config),
        ("control", control, expected.control),
    ):
        expected_json = json.loads(json.dumps(asdict(target)))
        if actual != target or config[name] != expected_json:
            raise ValueError(f"Checkpoint or run {name} settings differ from the recipe")
    return {
        **({"ablation": ablation} if ablation is not None else {}),
        **(
            {"batch_minibatch_size": batch_minibatch_size}
            if batch_minibatch_size is not None
            else {}
        ),
        **({"command_step_counts": dict(command_totals)} if command_counts_present else {}),
        "device": config["device"],
        "genesis_version": config["genesis_version"],
        "torch_version": config["torch_version"],
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest,
        "verified_updates": update,
        "training_seed": training["seed"],
        "verified_transitions": update * steps,
        "verified_terrain_courses": verified_courses,
        "noise_modes_seen_after_ramp_start": noise_modes_seen,
        "maneuver_command_steps": {kind: totals[kind] for kind in MANEUVER_TERRAINS},
        "first_maneuver_update": first_maneuver,
        **obstacle_reports,
        "terrain_curriculum": {
            kind: {
                "first_crossing_update": first_crossing[kind],
                "first_above_entry_update": first_above_entry[kind],
                "level_counts": level_counts[kind],
                "crossings": crossings[kind],
                "failures": failures[kind],
            }
            for kind in TERRAIN_ORDER
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("update", type=int, help="Checkpoint update to verify")
    parser.add_argument("--expected-sha256", help="Compare with the producer's checkpoint hash")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--ablation", choices=ABLATIONS, help="Select a #446 800-update ablation"
    )
    comparison.add_argument(
        "--batch-minibatch-size",
        type=int,
        metavar="N",
        help="Verify the #446 1024-environment comparison with the declared PPO minibatch size",
    )
    parser.add_argument("--baseline-config", type=Path, help="Original #409 run's config.json")
    parser.add_argument("--seed", type=int, help="Expected seed for the selected comparison")
    args = parser.parse_args()
    try:
        result = inspect_run(
            args.run,
            args.update,
            args.expected_sha256,
            ablation=args.ablation,
            baseline_config=args.baseline_config,
            batch_minibatch_size=args.batch_minibatch_size,
            seed=args.seed,
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
