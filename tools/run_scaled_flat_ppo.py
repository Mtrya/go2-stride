"""Train and independently score the gated, from-scratch flat PPO experiment."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch

from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import (
    CommandSegment,
    FootSample,
    evaluate_policy_in_mujoco,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy

REPO = Path(__file__).resolve().parents[1]
# Recipes from the original experiment; the active-tree copies were retired in the
# reward-knob cleanup and remain in git history for historical reproduction.
RECIPES = {
    "four": REPO / "configs/flat-ground-scaled-four-axis.toml",
    "all": REPO / "configs/flat-ground-scaled-all-axes.toml",
}
STOP = CommandSegment(1.0, 0, 0, 0)
MOTIONS = {
    "forward": CommandSegment(6.0, 0.50, 0, 0),
    "backward": CommandSegment(6.0, -0.50, 0, 0),
    "left": CommandSegment(6.0, 0, 0.25, 0),
    "right": CommandSegment(6.0, 0, -0.25, 0),
    "turn-left": CommandSegment(6.0, 0, 0, 0.4),
    "turn-right": CommandSegment(6.0, 0, 0, -0.4),
    "combined-forward": CommandSegment(6.0, 0.35, 0.18, 0.35),
    "combined-backward": CommandSegment(6.0, -0.35, -0.18, -0.35),
}
FEET = ("FL", "FR", "RL", "RR")


def train(device, recipe, output, *, num_envs=None, iterations=None):
    command = [
        sys.executable,
        "-m",
        "go2_stride.genesis.train",
        "--device",
        device,
        "--config",
        str(recipe),
        "--output",
        str(output),
    ]
    if num_envs is not None:
        command.extend(("--num-envs", str(num_envs)))
    if iterations is not None:
        command.extend(("--iterations", str(iterations)))
    subprocess.run(command, check=True)


def complete_swings(feet, start, end):
    counts = {}
    for leg in FEET:
        contacts = [foot.contact for foot in feet[start * 4 : end * 4] if foot.foot == leg]
        swings = 0
        last_contact = None
        for tick, contact in enumerate(contacts):
            if not contact:
                continue
            if last_contact is not None and tick - last_contact >= 3:
                swings += 1
            last_contact = tick
        counts[leg] = swings
    return counts


def score_segments(samples, feet, schedule, period, complete):
    segments = []
    start = 0
    for segment in schedule:
        count = step_count(segment.duration_s, period)
        end = start + count
        measured = np.array(
            [
                (row.meas_vx_m_s, row.meas_vy_m_s, row.meas_wz_rad_s)
                for row in samples[start + count // 2 : end]
            ]
        )
        target = (segment.vx_m_s, segment.vy_m_s, segment.wz_rad_s)
        info = {"command": target, "samples": len(measured), "pass": False}
        if len(measured):
            med = np.median(measured, axis=0)
            errors = np.median(np.abs(measured - target), axis=0)
            speed = float(np.median(np.linalg.norm(measured[:, :2], axis=1)))
            info.update(
                median=med.tolist(), abs_error_median=errors.tolist(), speed_median_m_s=speed
            )
            if any(target):
                tolerance = (0.15 if target[0] else 0.10, 0.10, 0.20)
                swings = complete_swings(feet, start, end)
                info["complete_swings"] = swings
                info["pass"] = bool(
                    complete and np.all(errors <= tolerance) and min(swings.values()) >= 2
                )
            else:
                info["pass"] = bool(complete and speed <= 0.08 and errors[2] <= 0.10)
        segments.append(info)
        start = end
    return segments


def score(checkpoint, output, axes, video):
    policy, control = load_policy(checkpoint)
    cases = {
        name: (STOP, motion, STOP)
        for name, motion in list(MOTIONS.items())[: 4 if axes == "four" else 8]
    }
    cases["restart"] = (STOP, MOTIONS["forward"], STOP, MOTIONS["forward"], STOP)
    cases["change-direction"] = (STOP, MOTIONS["right"], STOP, MOTIONS["left"], STOP)
    output.mkdir()
    results = {}
    for name, schedule in cases.items():
        feet = []
        video_path = output / "restart.mp4" if video and name == "restart" else None
        summary, samples = evaluate_policy_in_mujoco(
            policy, control, schedule=schedule, foot_samples=feet, video_out=video_path
        )
        assert len(feet) == len(samples) * len(FEET)
        save_trajectory_csv(output / f"{name}.csv", samples)
        with (output / f"{name}-feet.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, [field.name for field in fields(FootSample)])
            writer.writeheader()
            writer.writerows(asdict(foot) for foot in feet)
        complete = (
            summary.finite and not summary.fell and summary.completed_steps == summary.total_steps
        )
        segments = score_segments(samples, feet, schedule, control.period_s, complete)
        results[name] = {
            "rollout": asdict(summary),
            "segments": segments,
            "pass": all(segment["pass"] for segment in segments),
        }
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return all(case["pass"] for case in results.values())


def run_stage(root, stage, args):
    recipe = RECIPES[stage]
    shutil.copyfile(recipe, root / recipe.name)
    training = root / f"{stage}-training"
    print(f"GO2_SCALED_FLAT {stage} training started ({args.device})", flush=True)
    train(args.device, recipe, training, num_envs=args.num_envs, iterations=args.iterations)
    checkpoints = sorted(training.glob("policy-*.pt"))
    if not checkpoints:
        raise RuntimeError(f"No checkpoints from {stage} training")
    evaluations = root / f"{stage}-replay"
    evaluations.mkdir()
    gates = {}
    for checkpoint in checkpoints:
        gates[checkpoint.name] = score(
            checkpoint,
            evaluations / checkpoint.stem,
            stage,
            video=not args.no_video and checkpoint == checkpoints[-1],
        )
    return gates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--four-only", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.output.mkdir(parents=True)
    provenance = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout.strip()
    four = run_stage(args.output, "four", args)
    summary = {"source_commit": provenance, "device": args.device, "four": four, "all": None}
    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if not args.four_only and list(four.values())[-1]:
        summary["all"] = run_stage(args.output, "all", args)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("GO2_SCALED_FLAT " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
