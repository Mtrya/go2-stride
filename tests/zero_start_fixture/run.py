"""Separate reset drift from yaw after motion in matched simulator replays."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
import torch
import transfer_replay

from go2_stride.rl.policy import load_policy

WEIGHTS = ("source", "quarter-0020", "quarter-0060", "control-0060")
CASES = ("zero", "forward", "left", "nominal")
COMMANDS = ((0, 0, 0), (0.50, 0, 0), (0, 0.25, 0))
SIMULATORS = {"genesis": transfer_replay.genesis_replay, "mujoco": transfer_replay.mujoco_replay}


def yaw_window(rows, start, end):
    yaw = [row["velocity"][2] for row in rows[start:end]]
    return {
        "samples": len(yaw),
        "median_rad_s": median(yaw) if yaw else None,
        "absolute_median_rad_s": median(map(abs, yaw)) if yaw else None,
    }


def summarize(rows, nominal_joint_pos_rad):
    first = rows[0]
    return {
        "steps": len(rows),
        "failure": rows[-1]["failure"],
        "initial_target_error_rms_rad": float(
            np.sqrt(np.mean(np.square(np.asarray(first["targets_rad"]) - nominal_joint_pos_rad)))
        ),
        "initial_yaw": yaw_window(rows, 25, 50),
        "late_yaw": yaw_window(rows, 375, 400),
        "min_z_m": min(row["base_m"][2] for row in rows),
    }


def compare_fixed_targets(policy, control, label, closed_loop, output):
    fixed = {}
    for sender, recipient in (("genesis", "mujoco"), ("mujoco", "genesis")):
        sender_rows = closed_loop[sender]["zero"][:50]
        targets = [row["targets_rad"] for row in sender_rows]
        received, _ = SIMULATORS[recipient](policy, control, target_override=targets)
        received = received["zero"]
        shared_targets = np.asarray([row["targets_rad"] for row in received])
        max_error = float(np.max(np.abs(np.asarray(targets[: len(received)]) - shared_targets)))
        assert max_error < 1e-6
        name = f"{sender}-targets-in-{recipient}"
        transfer_replay.write_json(output / f"{label}-{name}.json", received)
        fixed[name] = {
            "steps": len(received),
            "failure": received[-1]["failure"],
            "max_target_difference_rad": max_error,
            "sender_yaw": yaw_window(sender_rows, 25, 50),
            "recipient_yaw": yaw_window(received, 25, 50),
        }
    return fixed


@torch.inference_mode()
def main(fixture, output):
    torch.set_num_threads(4)
    transfer_replay.COMMANDS = COMMANDS
    transfer_replay.CASES = CASES
    output.mkdir()
    summary = {}
    for label in WEIGHTS:
        print(f"GO2_ZERO_START {label} started", flush=True)
        policy, control = load_policy(fixture / f"{label}.pt")
        assert policy.config.actor_history == "none" and not policy.config.normalize_observations
        assert control.period_s == 0.02
        rows_by_sim = {}
        initial = {}
        results = {}
        for simulator, replay in SIMULATORS.items():
            cases, initial[simulator] = replay(policy, control)
            rows_by_sim[simulator] = cases
            results[simulator] = {}
            for case, rows in cases.items():
                transfer_replay.write_json(output / f"{label}-{simulator}-{case}.json", rows)
                results[simulator][case] = summarize(rows, control.nominal_joint_pos_rad)

        obs_difference = float(np.max(np.abs(np.asarray(initial["genesis"]) - initial["mujoco"])))
        first_target_difference = float(
            np.max(
                np.abs(
                    np.asarray(rows_by_sim["genesis"]["zero"][0]["targets_rad"])
                    - rows_by_sim["mujoco"]["zero"][0]["targets_rad"]
                )
            )
        )
        assert obs_difference < 1e-6 and first_target_difference < 1e-6
        results["initial_observation_max_difference"] = obs_difference
        results["first_target_max_difference_rad"] = first_target_difference
        if label in ("source", "quarter-0060"):
            results["fixed_targets"] = compare_fixed_targets(
                policy, control, label, rows_by_sim, output
            )
        summary[label] = results
        print(f"GO2_ZERO_START {label} complete", flush=True)
    transfer_replay.write_json(output / "summary.json", summary)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
