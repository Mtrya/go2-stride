"""Prepare or execute the #408 training pair and development replays."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from go2_stride.genesis.continuation import continuation_report, read_settings
from tools.terrain_noise_protocol import COURSES, MASK_DURATIONS_S, WAITS_S, case_label

SOURCE_SHA256 = "852a387c94ce5d8094fe238e6a59f0a5874caebc894269b337437d8163987e94"
LEGACY_ENVIRONMENT = ("obstacle_start_hold_s", "terrain_command_mix", "posture_command_sampling")
NOISE = """
[environment.height_scan_noise]
nominal_std_m = 0.01
position_std_m = 0.08
large_std_m = 0.12
ramp_updates = 50
"""


def prepare(source: Path, checkpoint: Path, output: Path) -> dict[str, Path]:
    with checkpoint.open("rb") as weight:
        if hashlib.file_digest(weight, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Use the published terrain-command control checkpoint at update 100")
    settings = read_settings(source)
    if settings["terrain"]["course_split"] != "rough-development":
        raise ValueError("The training recipe must use the rough-development split")
    if settings["environment"].keys() & {
        "height_scan_noise",
        "terrain_entry_max_wait_s",
        "terrain_entry_max_offset_m",
    }:
        raise ValueError("Start from the published terrain-command control configuration")
    text = source.read_text(encoding="utf-8")
    baseline = (
        "\n".join(
            line
            for line in text.splitlines()
            if line.partition("=")[0].strip() not in LEGACY_ENVIRONMENT
        )
        + "\n"
    )
    treatment = (
        baseline.replace(
            "[environment]",
            "[environment]\nterrain_entry_max_wait_s = 0.9\nterrain_entry_max_offset_m = 0.10",
            1,
        )
        + NOISE
    )
    output.mkdir(parents=True)
    configs = {}
    for name, recipe in (("control", baseline), ("noise-entry", treatment)):
        path = output / f"{name}.toml"
        path.write_text(recipe, encoding="utf-8")
        report = continuation_report(path, checkpoint)
        if not report["compatible"]:
            raise ValueError(json.dumps(report))
        configs[name] = path
    return configs


def train(config: Path, checkpoint: Path, out: Path, seed: int, envs: int, updates: int) -> Path:
    subprocess.run(
        [
            sys.executable,
            "-P",
            "-B",
            "-u",
            "-m",
            "go2_stride.genesis.train",
            "--device",
            "cuda",
            "--config",
            str(config),
            "--init-policy",
            str(checkpoint),
            "--output",
            str(out),
            "--seed",
            str(seed),
            "--num-envs",
            str(envs),
            "--iterations",
            str(updates),
        ],
        check=True,
    )
    weight = out / f"policy-{updates:04d}.pt"
    if not weight.is_file():
        raise RuntimeError(f"Training finished without {weight}")
    return weight


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execute", action="store_true", help="Start CUDA training and replay")
    args = parser.parse_args()
    configs = prepare(args.config, args.checkpoint, args.output)
    if not args.execute:
        return 0

    from go2_stride.genesis.env import VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from tools.eval_terrain_noise_pair import evaluate

    for config in configs.values():
        settings = read_settings(config)
        VelocityTrackingConfig(**settings["environment"])
        TerrainCurriculumConfig(**settings["terrain"])
    smoke = train(configs["noise-entry"], args.checkpoint, args.output / "smoke", 1, 32, 8)
    with smoke.with_name("training.jsonl").open(encoding="utf-8") as log:
        metrics = [json.loads(line)["height_scan_noise"] for line in log]
    if not any(item["scale"] > 0 and item["active_modes"][1] for item in metrics):
        raise RuntimeError("Smoke run did not record any active map-drift environments")
    scene_cache = args.output / "scenes"
    baseline = evaluate(args.checkpoint, args.output / "initial", scene_cache)
    results = {"initial": baseline}
    for seed in (1, 2):
        for arm, config in configs.items():
            name = f"{arm}-seed-{seed}"
            checkpoint = train(config, args.checkpoint, args.output / name, seed, 128, 150)
            results[name] = evaluate(checkpoint, args.output / f"eval-{name}", scene_cache)
    (args.output / "summary.json").write_text(
        json.dumps(
            {"rollouts": results, "paired_counts": paired_counts(results)},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return 0


def paired_counts(results: dict) -> dict:
    conditions = [
        (kind, wait, mask, case_label(kind, wait, mask))
        for kind, _, _ in COURSES
        for wait in WAITS_S
        for mask in MASK_DURATIONS_S
    ]
    expected = {label for _, _, _, label in conditions}
    counts = {}
    for seed in (1, 2):
        control, treatment = (results[f"{arm}-seed-{seed}"] for arm in ("control", "noise-entry"))
        for arm, cases in (("control", control), ("noise-entry", treatment)):
            if cases.keys() != expected:
                missing = sorted(expected - cases.keys())
                extra = sorted(cases.keys() - expected)
                raise ValueError(f"{arm} seed {seed}: missing cases {missing}, extra cases {extra}")
        counts[seed] = {
            "full": _tally(
                control, treatment, [label for _, _, mask, label in conditions if not mask]
            ),
            "masked": _tally(
                control, treatment, [label for _, _, mask, label in conditions if mask]
            ),
            "by_terrain": {
                kind: _tally(
                    control, treatment, [label for k, _, _, label in conditions if k == kind]
                )
                for kind, _, _ in COURSES
            },
            "by_wait_s": {
                f"{wait:g}": _tally(
                    control, treatment, [label for _, w, _, label in conditions if w == wait]
                )
                for wait in WAITS_S
            },
            "by_mask_s": {
                f"{mask:g}": _tally(
                    control, treatment, [label for _, _, m, label in conditions if m == mask]
                )
                for mask in MASK_DURATIONS_S
            },
        }
    return counts


def _tally(control: dict, treatment: dict, labels: list[str]) -> dict:
    pairs = [(control[label]["passed"], treatment[label]["passed"]) for label in labels]
    return {
        "scheduled_cases": len(pairs),
        "control_passes": sum(a for a, _ in pairs),
        "treatment_passes": sum(b for _, b in pairs),
        "control_only": sum(a and not b for a, b in pairs),
        "treatment_only": sum(b and not a for a, b in pairs),
        "control_mask_incomplete": sum(not control[label]["mask_delivered"] for label in labels),
        "treatment_mask_incomplete": sum(
            not treatment[label]["mask_delivered"] for label in labels
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())
