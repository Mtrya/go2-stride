"""Counterfactual command probe on the #182 from-scratch GPU checkpoint.

At each sampled closed-loop MuJoCo state we hold the entire proprioceptive
observation fixed and replace only the three command entries, then record the
12 deterministic joint targets. The spread between counterfactual commands
locates whether "single-foot dragging / no right turn" is already present in
the actor output or only downstream in contact dynamics.

Run from the repository root with the locked environment::

    uv run --locked python docs/experiments/assets/flat-command-probe-186/probe.py \
        <checkpoint.pt> <output-dir>

The companion ``audit.py`` recomputes every reported number from the two CSVs
written here plus the #182 published foot trajectories; nothing is trusted
from this script's own summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from go2_stride.interface import COMMAND_LIMITS, joint_targets_numpy, observation_numpy
from go2_stride.mujoco.control import MuJoCoPolicy, step_count
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.rl.policy import load_policy

LIMITS = np.asarray(COMMAND_LIMITS, dtype=np.float64)
STOP = CommandSegment(1.0, 0.0, 0.0, 0.0)
MOTIONS = {
    "forward": CommandSegment(6.0, 0.50, 0.0, 0.0),
    "backward": CommandSegment(6.0, -0.50, 0.0, 0.0),
    "left": CommandSegment(6.0, 0.0, 0.25, 0.0),
    "right": CommandSegment(6.0, 0.0, -0.25, 0.0),
    "turn-left": CommandSegment(6.0, 0.0, 0.0, 0.4),
    "turn-right": CommandSegment(6.0, 0.0, 0.0, -0.4),
    "combined-forward": CommandSegment(6.0, 0.35, 0.18, 0.35),
    "combined-backward": CommandSegment(6.0, -0.35, -0.18, -0.35),
}
ROUTES = {name: (STOP, motion, STOP) for name, motion in MOTIONS.items()}
ROUTES["restart"] = (STOP, MOTIONS["forward"], STOP, MOTIONS["forward"], STOP)
ROUTES["change-direction"] = (STOP, MOTIONS["right"], STOP, MOTIONS["left"], STOP)

# The probe commands are the eight motion commands actually used by the ten
# route scorer, plus standstill. Every state is evaluated against all nine.
PROBE_COMMANDS = {
    "zero": (0.0, 0.0, 0.0),
    **{name: (m.vx_m_s, m.vy_m_s, m.wz_rad_s) for name, m in MOTIONS.items()},
}

# Comparisons reported in the summary. Names refer to PROBE_COMMANDS keys.
PAIRS = (
    ("forward", "backward"),
    ("left", "right"),
    ("turn-left", "turn-right"),
    ("combined-forward", "combined-backward"),
    ("zero", "forward"),
    ("zero", "backward"),
    ("zero", "left"),
    ("zero", "right"),
    ("zero", "turn-left"),
    ("zero", "turn-right"),
    ("zero", "combined-forward"),
    ("zero", "combined-backward"),
)

# Group sampled states by the route they came from, so the report can show
# whether command discrimination differs between failing and passing routes.
GROUPS = {
    "lateral_failing": ("left", "right", "combined-backward", "change-direction"),
    "yaw_failing": ("turn-right",),
    "forward_passing": ("forward", "combined-forward", "restart"),
    "other": ("backward", "turn-left"),
}

FEET = ("FL", "FR", "RL", "RR")
SAMPLE_EVERY = 5


def _commands(schedule: tuple[CommandSegment, ...], period_s: float) -> np.ndarray:
    steps = [step_count(segment.duration_s, period_s) for segment in schedule]
    return np.repeat([(s.vx_m_s, s.vy_m_s, s.wz_rad_s) for s in schedule], steps, axis=0)


def _motion_slices(schedule: tuple[CommandSegment, ...], period_s: float):
    start = 0
    for segment in schedule:
        count = step_count(segment.duration_s, period_s)
        if any((segment.vx_m_s, segment.vy_m_s, segment.wz_rad_s)):
            yield segment, start, start + count
        start += count


def _rms_mrad(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((left - right) ** 2)) * 1000.0)


@torch.inference_mode()
def probe(checkpoint: Path, output: Path) -> dict:
    policy, control = load_policy(checkpoint)
    dtype = next(policy.parameters()).dtype
    device = next(policy.parameters()).device
    command_scale = np.asarray(control.observation_scales.command, dtype=np.float64)
    joint_names = control.joint_names

    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    output.mkdir(parents=True, exist_ok=False)
    states_path = output / "probe_states.csv"
    targets_path = output / "probe_targets.csv"

    state_fields = [
        "route",
        "tick",
        "sim_time_s",
        "base_cmd_vx",
        "base_cmd_vy",
        "base_cmd_wz",
        *[f"obs_{i:02d}" for i in range(45)],
    ]
    target_fields = [
        "route",
        "tick",
        "cmd_id",
        "cmd_vx",
        "cmd_vy",
        "cmd_wz",
        *[f"target_{i:02d}" for i in range(12)],
    ]

    # Per-state raw samples, kept in memory only for the summary; the CSVs are
    # the authoritative inputs for audit.py.
    records: list[dict] = []
    max_self_check_deviation = 0.0

    with (
        states_path.open("w", newline="") as state_stream,
        targets_path.open("w", newline="") as target_stream,
    ):
        state_writer = csv.DictWriter(state_stream, fieldnames=state_fields)
        target_writer = csv.DictWriter(target_stream, fieldnames=target_fields)
        state_writer.writeheader()
        target_writer.writeheader()

        for route, schedule in ROUTES.items():
            sim = Go2MuJoCoSim()
            controller = MuJoCoPolicy(sim, policy, control)
            commands = _commands(schedule, control.period_s)
            motion_slices = list(_motion_slices(schedule, control.period_s))
            sampled = {
                tick for _, start, end in motion_slices for tick in range(start, end, SAMPLE_EVERY)
            }

            for tick, raw_cmd in enumerate(commands):
                telemetry = controller.telemetry
                previous_action = controller._previous_action.copy()
                actor_state = controller._actor_state
                command = np.clip(np.asarray(raw_cmd, dtype=np.float64), -LIMITS, LIMITS)
                observation = observation_numpy(
                    command,
                    telemetry.base_quat_wxyz,
                    telemetry.base_angular_vel_rad_s,
                    np.array([telemetry.joint_pos_rad[name] for name in joint_names]),
                    np.array([telemetry.joint_vel_rad_s[name] for name in joint_names]),
                    previous_action,
                    control,
                )

                if tick in sampled:
                    targets: dict[str, np.ndarray] = {}
                    for cmd_id, probe_cmd in PROBE_COMMANDS.items():
                        counterfactual = observation.copy()
                        counterfactual[:3] = (
                            np.clip(np.asarray(probe_cmd, dtype=np.float64), -LIMITS, LIMITS)
                            * command_scale
                        )
                        tensor = torch.as_tensor(counterfactual, dtype=dtype, device=device)
                        mean, _ = policy.actor_step(tensor, actor_state)
                        action = mean.tanh().cpu().numpy()
                        targets[cmd_id] = joint_targets_numpy(action, control)
                        row = {
                            "route": route,
                            "tick": tick,
                            "cmd_id": cmd_id,
                            "cmd_vx": probe_cmd[0],
                            "cmd_vy": probe_cmd[1],
                            "cmd_wz": probe_cmd[2],
                            **{
                                f"target_{i:02d}": float(value)
                                for i, value in enumerate(targets[cmd_id])
                            },
                        }
                        target_writer.writerow(row)

                    state_writer.writerow(
                        {
                            "route": route,
                            "tick": tick,
                            "sim_time_s": float(telemetry.sim_time_s),
                            "base_cmd_vx": float(command[0]),
                            "base_cmd_vy": float(command[1]),
                            "base_cmd_wz": float(command[2]),
                            **{f"obs_{i:02d}": float(value) for i, value in enumerate(observation)},
                        }
                    )
                    records.append(
                        {
                            "route": route,
                            "tick": tick,
                            "command": command.tolist(),
                            "targets": targets,
                        }
                    )

                # Advance with the deployed controller, then verify that the
                # executed joint targets equal the probe's baseline command.
                controller.step(command)
                executed = joint_targets_numpy(controller._previous_action, control)
                expected = joint_targets_numpy(
                    policy.actor_step(
                        torch.as_tensor(observation, dtype=dtype, device=device),
                        actor_state,
                    )[0]
                    .tanh()
                    .cpu()
                    .numpy(),
                    control,
                )
                max_self_check_deviation = max(
                    max_self_check_deviation,
                    float(np.max(np.abs(executed - expected))),
                )

    summary = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "policy_config": {
            "actor_obs_size": policy.config.actor_obs_size,
            "hidden_sizes": list(policy.config.hidden_sizes),
            "actor_history": policy.config.actor_history,
        },
        "command_scale": command_scale.tolist(),
        "sample_every_steps": SAMPLE_EVERY,
        "sampled_states": len(records),
        "probe_commands": PROBE_COMMANDS,
        "self_check": {
            "max_executed_vs_probe_target_deviation_rad": max_self_check_deviation,
            "pass": max_self_check_deviation < 1e-9,
        },
        "pairs_mrad": {},
        "groups": {},
        "per_foot_pairs_mrad": {},
    }

    def describe(values: list[float]) -> dict:
        array = np.asarray(values)
        return {
            "n": len(values),
            "min": float(array.min()),
            "p10": float(np.percentile(array, 10)),
            "median": float(np.median(array)),
            "p90": float(np.percentile(array, 90)),
            "max": float(array.max()),
            "mean": float(array.mean()),
        }

    for left_name, right_name in PAIRS:
        key = f"{left_name}__vs__{right_name}"
        overall = [
            _rms_mrad(rec["targets"][left_name], rec["targets"][right_name]) for rec in records
        ]
        summary["pairs_mrad"][key] = describe(overall)
        per_foot = {}
        for foot_index, foot in enumerate(FEET):
            columns = slice(foot_index * 3, foot_index * 3 + 3)
            per_foot[foot] = _rms_mrad(
                np.concatenate([rec["targets"][left_name][columns] for rec in records]),
                np.concatenate([rec["targets"][right_name][columns] for rec in records]),
            )
        summary["per_foot_pairs_mrad"][key] = per_foot

    for group, routes in GROUPS.items():
        subset = [rec for rec in records if rec["route"] in routes]
        result = {"states": len(subset), "pairs_mrad": {}}
        for left_name, right_name in PAIRS:
            key = f"{left_name}__vs__{right_name}"
            values = [
                _rms_mrad(rec["targets"][left_name], rec["targets"][right_name]) for rec in subset
            ]
            result["pairs_mrad"][key] = describe(values)
        summary["groups"][group] = result

    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="#182 policy-0300.pt")
    parser.add_argument("output", type=Path, help="New directory for the raw CSVs")
    args = parser.parse_args(argv)
    summary = probe(args.checkpoint, args.output)
    print(
        json.dumps(
            {
                "sampled_states": summary["sampled_states"],
                "self_check_pass": summary["self_check"]["pass"],
                "output": str(args.output / "summary.json"),
            },
            indent=2,
        )
    )
    return 0 if summary["self_check"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
