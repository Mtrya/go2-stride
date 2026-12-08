"""Audit equal-budget #410 height-command continuation runs and their dev scores."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import file_digest
from math import isclose, isfinite
from pathlib import Path

from eval_acceptance import SPLITS, cases

from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT
from go2_stride.genesis.continuation import build_model_settings, read_settings
from go2_stride.genesis.train import HEIGHT_TRANSITIONS
from go2_stride.mujoco.terrain import TERRAIN_SETS, route_half_width_m, terrain_course
from go2_stride.perception import HEIGHT_PROBES_M
from go2_stride.rl.policy import load_policy

ARM_NAMES = ("control", "anchors")
HEIGHT_GROUPS = ("stop", "slow_forward")
HEIGHT_BANDS = ("total", "low", "standing")
INITIAL_SHA256 = "45cd2f51e9d83db1f1745b4927ecc08c5275d19da6a6b925267f3d1fe8856aa4"
RECIPES = Path(__file__).resolve().parents[1] / "configs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def summarize_dev(report, sha256):
    expected = cases("dev")
    split = SPLITS["dev"]
    defaults, seed = TERRAIN_SETS[split]
    results = report["results"]
    if (
        report["split"] != "dev"
        or report["forward_height"] != "actual"
        or report["checkpoint_sha256"] != sha256
        or results.keys() != expected.keys()
    ):
        raise ValueError("Expected the complete #372 development report for this checkpoint")
    for name, verdict in results.items():
        if verdict["rollout"] is None:
            raise ValueError(f"{name} was not executed in the development report")
        case = expected[name]
        params = replace(defaults, **(case.scene_overrides or {}))
        _, goal = terrain_course(case.terrain, params, seed)
        scene = {
            "terrain": case.terrain,
            "split": split,
            "seed": seed,
            "parameters": asdict(params),
            "menagerie_commit": MUJOCO_MENAGERIE_COMMIT,
            "route_goal_x_m": goal,
            "route_half_width_m": route_half_width_m(case.terrain, params),
        }
        if verdict["scenario"] != scene:
            raise ValueError(f"{name} does not use the frozen development scene")
        if verdict["protocol"] != json.loads(json.dumps(asdict(case))):
            raise ValueError(f"{name} does not use the frozen development protocol")
        if verdict["passed"] != (not verdict["reasons"]):
            raise ValueError(f"Inconsistent pass result for {name}")
    passed = [
        name
        for name, case in expected.items()
        if not case.extreme and not case.supplementary and results[name]["passed"]
    ]
    if report["acceptance"] != {"passed": len(passed), "total": 17}:
        raise ValueError("Inconsistent #372 acceptance totals")
    return {
        "passed": passed,
        "total": 17,
        "reasons": {name: result["reasons"] for name, result in results.items()},
        "height_phases": [
            {"phase": phase["phase"], "reasons": phase["reasons"], "metrics": phase.get("metrics")}
            for phase in results["height"].get("phases", [])
        ],
    }


def inspect_arm(root, arm, through_update=None):
    stem = f"410-{arm}"
    folder = root / stem
    recipe = read_settings(RECIPES / f"proprioceptive-height-{arm}.toml")
    cfg = read_json(folder / "config.json")
    model = build_model_settings(recipe, terrain_probe_count=len(HEIGHT_PROBES_M))
    training = recipe["training"]
    if cfg["training"] != training:
        raise ValueError(f"{stem} must use the fixed continuation budget")
    if cfg.get("initial_checkpoint_sha256") != INITIAL_SHA256:
        raise ValueError(f"{stem} did not record the released #410 starting checkpoint digest")
    for section in ("environment", "terrain", "ppo"):
        for key, value in recipe[section].items():
            if cfg[section][key] != value:
                raise ValueError(f"{stem} differs from the fixed recipe at {section}.{key}")
    anchor_fraction = recipe["environment"].get("flat_posture_anchor_fraction", 0.0)
    if cfg["environment"]["flat_posture_anchor_fraction"] != anchor_fraction:
        raise ValueError(f"{stem} has an unexpected anchor fraction")
    physics = cfg.get("physics")
    if not isinstance(physics, dict):
        raise ValueError(f"{stem} did not record its simulator physics")
    if physics.get("menagerie_commit") != MUJOCO_MENAGERIE_COMMIT:
        raise ValueError(f"{stem} used a different Menagerie model")
    if physics.get("joint_names") != list(model.control.joint_names):
        raise ValueError(f"{stem} used an unexpected physics joint order")
    step_s = physics.get("physics_step_s")
    substeps = physics.get("substeps")
    if (
        type(step_s) not in (int, float)
        or not isfinite(step_s)
        or step_s <= 0
        or type(substeps) is not int
        or substeps < 1
        or not isclose(step_s * substeps, model.control.period_s)
    ):
        raise ValueError(f"{stem} physics does not match the control period")
    if not all(
        isinstance(physics.get(name), dict) and physics[name] for name in ("genesis", "mujoco")
    ):
        raise ValueError(f"{stem} did not record both Genesis and MuJoCo physics")
    steps = training["num_envs"] * training["rollout_steps"]
    iterations = training["iterations"]
    checkpoint_every = training["checkpoint_every"]
    if through_update is not None and (
        not 0 < through_update <= iterations or through_update % checkpoint_every
    ):
        raise ValueError(
            f"Select a checkpoint every {checkpoint_every} updates through {iterations}"
        )
    required_update = iterations if through_update is None else through_update
    saved_updates = range(checkpoint_every, required_update + 1, checkpoint_every)
    totals = {name: dict.fromkeys(HEIGHT_BANDS, 0) for name in HEIGHT_GROUPS}
    transitions = dict.fromkeys(HEIGHT_TRANSITIONS, 0)
    has_transitions = None
    reports = {}
    with (folder / "training.jsonl").open(encoding="utf-8") as log:
        for i, line in enumerate(log, 1):
            row = json.loads(line)
            if i > iterations or row["iteration"] != i or row["transitions"] != i * steps:
                raise ValueError(f"{stem} has a nonconsecutive or out-of-budget update at {i}")
            if not isfinite(row["elapsed_s"]) or row["elapsed_s"] < 0:
                raise ValueError(f"{stem} has invalid elapsed time at {i}")
            counts = row["flat_height_command_steps"]
            if counts.keys() != totals.keys():
                raise ValueError(f"{stem} has unexpected height groups at {i}")
            for group, count in counts.items():
                if count.keys() != totals[group].keys() or any(
                    type(n) is not int or n < 0 for n in count.values()
                ):
                    raise ValueError(f"{stem} has invalid {group} counts at {i}")
                if count["low"] + count["standing"] > count["total"]:
                    raise ValueError(f"{stem} has overlapping height coverage at {i}")
                for band in HEIGHT_BANDS:
                    totals[group][band] += count[band]
            if sum(count["total"] for count in counts.values()) > steps:
                raise ValueError(f"{stem} logs more flat height samples than transitions at {i}")
            new_counts = row.get("flat_height_command_transitions")
            if i == 1:
                has_transitions = new_counts is not None
            if has_transitions != (new_counts is not None):
                raise ValueError(f"{stem} mixes rows with and without height transitions at {i}")
            if new_counts is not None:
                if (
                    new_counts.keys() != transitions.keys()
                    or any(type(n) is not int or n < 0 for n in new_counts.values())
                    or sum(new_counts.values()) > steps
                ):
                    raise ValueError(f"{stem} has invalid height transitions at {i}")
                for name, count in new_counts.items():
                    transitions[name] += count
            if i in saved_updates:
                reports[i] = {
                    "cumulative_height_steps": {
                        name: counts.copy() for name, counts in totals.items()
                    },
                }
                if has_transitions:
                    reports[i]["cumulative_height_transitions"] = transitions.copy()
            if through_update is not None and i == through_update:
                break
    if required_update not in reports:
        raise ValueError(f"{stem} is missing updates through {required_update}")

    evaluations = {}
    for i, coverage in reports.items():
        checkpoint = folder / f"policy-{i:04d}.pt"
        sha256 = digest(checkpoint)
        policy, control = load_policy(checkpoint)
        if policy.config != model.policy_config or control != model.control:
            raise ValueError(f"{stem} checkpoint {i} has unexpected actor or control settings")
        dev = read_json(root / f"{stem}-dev-{i:04d}" / "summary.json")
        evaluations[i] = {
            "checkpoint_sha256": sha256,
            **coverage,
            **summarize_dev(dev, sha256),
        }
    return cfg, {
        "transitions": required_update * steps,
        "device": cfg["device"],
        "evaluations": evaluations,
    }


def inspect_pair(root, initial, through_update=None):
    if digest(initial) != INITIAL_SHA256:
        raise ValueError("Unexpected released #410 starting checkpoint")
    configs, report = {}, {}
    for arm in ARM_NAMES:
        configs[arm], report[arm] = inspect_arm(root, arm, through_update)
    control, anchors = (configs[arm] for arm in ARM_NAMES)
    control["environment"].pop("flat_posture_anchor_fraction")
    anchors["environment"].pop("flat_posture_anchor_fraction")
    for key in (
        "device",
        "physics",
        "genesis_version",
        "torch_version",
        "training",
        "control",
        "policy",
        "ppo",
        "terrain",
        "environment",
    ):
        if control[key] != anchors[key]:
            raise ValueError(f"The two runs differ at {key}")
    first_update = min(report["control"]["evaluations"])
    coverage_key = "cumulative_height_transitions"
    if (coverage_key in report["control"]["evaluations"][first_update]) != (
        coverage_key in report["anchors"]["evaluations"][first_update]
    ):
        raise ValueError("The two runs differ in height transition logging")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Directory containing both #410 runs and dev reports"
    )
    parser.add_argument("initial_checkpoint", type=Path, help="Released Demo starting weight")
    parser.add_argument(
        "--through-update",
        type=int,
        help="Check both runs through an existing saved milestone (100, 200, or 300)",
    )
    args = parser.parse_args()
    try:
        report = inspect_pair(args.root, args.initial_checkpoint, args.through_update)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
