"""Read yaw response in both simulators and probe the actor on identical inputs."""

import sys
from pathlib import Path

import numpy as np
import torch
import transfer_replay

from go2_stride.interface import joint_targets_torch
from go2_stride.rl.policy import load_policy

COMMANDS = ((0, 0, 0), (0, 0, 0.4), (0, 0, -0.4), (0.35, 0.18, 0.35), (-0.35, -0.18, -0.35))
CASES = ("zero", "turn-left", "turn-right", "combined-forward", "combined-backward", "nominal")
WEIGHTS = ("source", "three-axis-0020", "three-axis-0060")


def yaw_probe(policy, control, rows):
    observations = torch.tensor([row["observation"] for row in rows], dtype=torch.float32)
    variants = observations.unsqueeze(1).repeat(1, 3, 1)
    yaw = observations.new_tensor((0, 0.4, -0.4)) * control.observation_scales.command[2]
    variants[..., 2] = yaw
    targets = joint_targets_torch(policy(variants), control)
    d_pos = (targets[:, 1] - targets[:, 0]).square().mean(dim=-1).sqrt()
    d_neg = (targets[:, 2] - targets[:, 0]).square().mean(dim=-1).sqrt()
    d_pair = (targets[:, 1] - targets[:, 2]).square().mean(dim=-1).sqrt()
    for row, deltas in zip(rows, torch.stack((d_pos, d_neg, d_pair), dim=1).tolist(), strict=True):
        row["yaw_target_rms_rad"] = deltas


def summarize(control, rows, *, nominal):
    motion_start = round(4.0 / control.period_s)
    motion_end = round(7.0 / control.period_s)
    motion = rows[motion_start:motion_end]
    tail = rows[round(7.5 / control.period_s) : round(8.0 / control.period_s)]
    return {
        "steps": len(rows),
        "failure": rows[-1]["failure"],
        "motion_samples": len(motion),
        "motion_median": np.median([row["velocity"] for row in motion], axis=0).tolist()
        if motion
        else None,
        "stop_samples": len(tail),
        "stop_median": np.median([row["velocity"] for row in tail], axis=0).tolist()
        if tail
        else None,
        "yaw_probe_median_rad": np.median(
            [row["yaw_target_rms_rad"] for row in motion], axis=0
        ).tolist()
        if motion and not nominal
        else None,
    }


@torch.inference_mode()
def main(fixture, output):
    torch.set_num_threads(4)
    transfer_replay.COMMANDS = COMMANDS
    transfer_replay.CASES = CASES
    output.mkdir()
    results = {}
    for label in WEIGHTS:
        print(f"GO2_YAW_REPLAY {label} started", flush=True)
        policy, control = load_policy(fixture / f"{label}.pt")
        assert policy.config.actor_history == "none" and not policy.config.normalize_observations
        genesis, genesis_obs = transfer_replay.genesis_replay(policy, control)
        mujoco, mujoco_obs = transfer_replay.mujoco_replay(policy, control)
        error = float(np.max(np.abs(np.asarray(genesis_obs) - mujoco_obs)))
        assert error < 1e-6
        detail = {"initial_observation_max_difference": error}
        for simulator, cases in (("genesis", genesis), ("mujoco", mujoco)):
            detail[simulator] = {}
            for index, (name, rows) in enumerate(cases.items()):
                if name != "nominal":
                    yaw_probe(policy, control, rows)
                for tick, row in enumerate(rows):
                    row["command"] = (
                        COMMANDS[index] if 50 <= tick < 350 and index < 5 else (0, 0, 0)
                    )
                transfer_replay.write_json(output / f"{label}-{simulator}-{name}.json", rows)
                detail[simulator][name] = summarize(control, rows, nominal=name == "nominal")
        results[label] = detail
    transfer_replay.write_json(output / "summary.json", results)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
