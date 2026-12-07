"""Compare joint targets for two height commands on the same saved actor observations."""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from go2_stride.genesis.actor_reference import read_actor_reference
from go2_stride.interface import OBSERVATION_SIZE, joint_targets_torch
from go2_stride.rl.policy import load_policy


def probe(checkpoint: Path, references: Path, output: Path, *, low_m: float, high_m: float) -> dict:
    policy, control = load_policy(checkpoint)
    if (
        control.base_height_range_m is None
        or policy.config.actor_history != "none"
        or policy.config.forward_height_probes_m
        or policy.config.actor_obs_size != OBSERVATION_SIZE + 1
        or policy.config.action_size != len(control.joint_names)
    ):
        raise ValueError("Expected a height-aware, stateless proprioceptive Go2 checkpoint")
    minimum, maximum = control.base_height_range_m
    if not minimum <= low_m < high_m <= maximum:
        raise ValueError(f"Choose distinct heights within {minimum:g}–{maximum:g} m, low to high")
    observations, _, _, reference_sha256 = read_actor_reference(
        references, observation_size=policy.config.actor_obs_size
    )
    frames = next(policy.parameters()).new_tensor(observations)
    lower, upper = frames.clone(), frames.clone()
    lower[:, OBSERVATION_SIZE] = low_m
    upper[:, OBSERVATION_SIZE] = high_m
    with torch.inference_mode():
        delta = (
            joint_targets_torch(policy(upper), control)
            - joint_targets_torch(policy(lower), control)
        ).numpy()
    if not np.isfinite(delta).all():
        raise ValueError("The checkpoint produced nonfinite joint target differences")

    rms = np.sqrt(np.mean(delta**2, axis=1))
    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = file_digest(stream, "sha256").hexdigest()
    output.mkdir(parents=True)
    csv_path = output / "joint-target-deltas.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        rows = csv.writer(stream)
        rows.writerow(
            ("reference_row", "rms_rad", *(f"{name}_delta_rad" for name in control.joint_names))
        )
        rows.writerows(
            (index, frame_rms, *joint_deltas)
            for index, (frame_rms, joint_deltas) in enumerate(zip(rms, delta, strict=True))
        )
    report = {
        "checkpoint_sha256": checkpoint_sha256,
        "reference_sha256": reference_sha256,
        "frames": len(delta),
        "low_target_m": low_m,
        "high_target_m": high_m,
        "joint_target_rms_rad_median": float(np.median(rms)),
        "joint_target_rms_rad_p90": float(np.quantile(rms, 0.9)),
        "max_abs_joint_target_delta_rad": float(np.abs(delta).max()),
        "trajectory": csv_path.name,
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("references", type=Path, help="Go2 actor reference NPZ")
    parser.add_argument("output", type=Path, help="New result directory")
    parser.add_argument("--low", type=float, default=0.16, help="Lower command in meters")
    parser.add_argument("--high", type=float, default=0.27, help="Higher command in meters")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        report = probe(
            args.checkpoint, args.references, args.output, low_m=args.low, high_m=args.high
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
