"""Independent recomputation of the #186 counterfactual command probe.

This script does not import or reuse any aggregation from ``probe.py``. It
loads the checkpoint itself, rebuilds every joint target from the raw 45-column
observation CSV, compares them against the recorded target CSV, recomputes all
pairwise RMS differences and group statistics, and independently recomputes the
per-foot contact/swing statistics from the #182 published foot CSVs.

Usage::

    uv run --locked python docs/experiments/assets/flat-command-probe-186/audit.py \
        <checkpoint.pt> <probe-output-dir> <#182-replay/policy-0300-dir> <audit.json>
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from go2_stride.interface import COMMAND_LIMITS, joint_targets_numpy
from go2_stride.rl.policy import load_policy

LIMITS = np.asarray(COMMAND_LIMITS, dtype=np.float64)
FEET = ("FL", "FR", "RL", "RR")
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
GROUPS = {
    "lateral_failing": ("left", "right", "combined-backward", "change-direction"),
    "yaw_failing": ("turn-right",),
    "forward_passing": ("forward", "combined-forward", "restart"),
    "other": ("backward", "turn-left"),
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


def rms_mrad(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((left - right) ** 2)) * 1000.0)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def recompute_targets(checkpoint: Path, probe_dir: Path) -> tuple[dict, float, float]:
    """Rebuild joint targets from the raw observation columns only."""
    policy, control = load_policy(checkpoint)
    dtype = next(policy.parameters()).dtype
    device = next(policy.parameters()).device
    scale = np.asarray(control.observation_scales.command, dtype=np.float64)

    states = read_csv(probe_dir / "probe_states.csv")
    recorded = read_csv(probe_dir / "probe_targets.csv")
    recorded_by_key = {
        (row["route"], int(row["tick"]), row["cmd_id"]): np.array(
            [float(row[f"target_{i:02d}"]) for i in range(12)]
        )
        for row in recorded
    }

    rebuilt: dict[tuple[str, int, str], np.ndarray] = {}
    obs_deviation = 0.0
    target_deviation = 0.0

    with torch.inference_mode():
        for state in states:
            route = state["route"]
            tick = int(state["tick"])
            obs = np.array([float(state[f"obs_{i:02d}"]) for i in range(45)])
            base_command = np.array(
                [
                    float(state["base_cmd_vx"]),
                    float(state["base_cmd_vy"]),
                    float(state["base_cmd_wz"]),
                ]
            )
            # Verify the observation really encodes the scaled base command
            # in its first three columns and nothing else was altered.
            obs_deviation = max(
                obs_deviation,
                float(np.max(np.abs(obs[:3] - np.clip(base_command, -LIMITS, LIMITS) * scale))),
            )
            for row in recorded:
                if row["route"] != route or int(row["tick"]) != tick:
                    continue
                cmd_id = row["cmd_id"]
                command = np.array(
                    [float(row["cmd_vx"]), float(row["cmd_vy"]), float(row["cmd_wz"])]
                )
                counterfactual = obs.copy()
                counterfactual[:3] = np.clip(command, -LIMITS, LIMITS) * scale
                action = (
                    policy.forward(torch.as_tensor(counterfactual, dtype=dtype, device=device))
                    .cpu()
                    .numpy()
                )
                targets = joint_targets_numpy(action, control)
                rebuilt[(route, tick, cmd_id)] = targets
                target_deviation = max(
                    target_deviation,
                    float(np.max(np.abs(targets - recorded_by_key[(route, tick, cmd_id)]))),
                )
    return rebuilt, obs_deviation, target_deviation


def _motion_windows(trajectory: list[dict]) -> list[tuple[int, int]]:
    """Contiguous non-zero command intervals, matching the scorer's segments."""
    active = [
        any(float(row[f"cmd_{axis}"]) != 0.0 for axis in ("vx_m_s", "vy_m_s", "wz_rad_s"))
        for row in trajectory
    ]
    windows = []
    start = None
    for index, moving in enumerate(active):
        if moving and start is None:
            start = index
        if not moving and start is not None:
            windows.append((start, index))
            start = None
    if start is not None:
        windows.append((start, len(active)))
    return windows


def recompute_foot_stats(replay_dir: Path) -> dict:
    """Recompute contact fraction and complete swings from the foot CSVs."""
    result = {}
    for path in sorted(replay_dir.glob("*-feet.csv")):
        route = path.name.removesuffix("-feet.csv")
        rows = read_csv(path)
        by_foot: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_foot[row["foot"]].append(row)
        windows = _motion_windows(read_csv(replay_dir / f"{route}.csv"))
        segments = []
        for start, end in windows:
            per_foot = {}
            for foot in FEET:
                samples = by_foot[foot][start:end]
                contacts = [row["contact"].strip().lower() == "true" for row in samples]
                swings = 0
                last_contact = None
                for index, touching in enumerate(contacts):
                    if not touching:
                        continue
                    if last_contact is not None and index - last_contact >= 3:
                        swings += 1
                    last_contact = index
                longest_lift = current = 0
                for touching in contacts:
                    if touching:
                        current = 0
                    else:
                        current += 1
                        longest_lift = max(longest_lift, current)
                per_foot[foot] = {
                    "contact_fraction": float(sum(contacts) / len(contacts)),
                    "complete_swings": swings,
                    "longest_lift_steps": longest_lift,
                }
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "min_swings": min(v["complete_swings"] for v in per_foot.values()),
                    "dragging_feet": [
                        foot for foot, v in per_foot.items() if v["complete_swings"] < 2
                    ],
                    "per_foot": per_foot,
                }
            )
        result[route] = {
            "motion_segments": len(segments),
            "min_swings_over_segments": min(s["min_swings"] for s in segments),
            "segments": segments,
        }
    return result


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    checkpoint, probe_dir, replay_dir, out = map(Path, argv)
    rebuilt, obs_deviation, target_deviation = recompute_targets(checkpoint, probe_dir)
    states = read_csv(probe_dir / "probe_states.csv")
    summary = json.loads((probe_dir / "summary.json").read_text(encoding="utf-8"))

    keys = [(row["route"], int(row["tick"])) for row in states]
    audit: dict = {
        "checkpoint": str(checkpoint),
        "probe_dir": str(probe_dir),
        "replay_dir": str(replay_dir),
        "sampled_states": len(keys),
        "counterfactual_rows_rebuilt": len(rebuilt),
        "obs_command_column_max_deviation": obs_deviation,
        "joint_target_max_deviation_rad": target_deviation,
        "pairs_mrad": {},
        "groups": {},
        "per_foot_pairs_mrad": {},
        "summary_deviation": {},
    }

    for left_name, right_name in PAIRS:
        key = f"{left_name}__vs__{right_name}"
        values = [rms_mrad(rebuilt[(*k, left_name)], rebuilt[(*k, right_name)]) for k in keys]
        audit["pairs_mrad"][key] = describe(values)
        audit["summary_deviation"][key] = abs(
            audit["pairs_mrad"][key]["median"] - summary["pairs_mrad"][key]["median"]
        )
        per_foot = {}
        for index, foot in enumerate(FEET):
            columns = slice(index * 3, index * 3 + 3)
            per_foot[foot] = rms_mrad(
                np.concatenate([rebuilt[(*k, left_name)][columns] for k in keys]),
                np.concatenate([rebuilt[(*k, right_name)][columns] for k in keys]),
            )
        audit["per_foot_pairs_mrad"][key] = per_foot

    for group, routes in GROUPS.items():
        subset = [k for k in keys if k[0] in routes]
        audit["groups"][group] = {"states": len(subset), "pairs_mrad": {}}
        for left_name, right_name in PAIRS:
            key = f"{left_name}__vs__{right_name}"
            values = [rms_mrad(rebuilt[(*k, left_name)], rebuilt[(*k, right_name)]) for k in subset]
            audit["groups"][group]["pairs_mrad"][key] = describe(values)

    # Actor joint-target dynamics on each single-command route: how much the
    # thigh target moves over the sampled motion states (mrad). A dragging foot
    # whose target still moves cannot be explained by "the actor ignores it".
    route_commands = {
        "forward": "forward",
        "backward": "backward",
        "left": "left",
        "right": "right",
        "turn-left": "turn-left",
        "turn-right": "turn-right",
        "combined-forward": "combined-forward",
        "combined-backward": "combined-backward",
    }
    dynamics = {}
    for route, cmd_id in route_commands.items():
        sequence = [
            (tick, rebuilt[(route, tick, cmd_id)])
            for tick in sorted({t for r, t in keys if r == route})
            if (route, tick, cmd_id) in rebuilt
        ]
        sequence.sort()
        per_foot = {}
        for index, foot in enumerate(FEET):
            thigh = np.array([target[index * 3 + 1] for _, target in sequence]) * 1000.0
            per_foot[foot] = {
                "std_mrad": float(np.std(thigh)),
                "mean_abs_step_mrad": float(np.mean(np.abs(np.diff(thigh)))),
            }
        dynamics[route] = {"cmd_id": cmd_id, "states": len(sequence), "per_foot": per_foot}
    audit["actor_target_dynamics"] = dynamics

    audit["foot_stats"] = recompute_foot_stats(replay_dir)
    audit["pass"] = bool(
        obs_deviation < 1e-12
        and target_deviation < 1e-9
        and max(audit["summary_deviation"].values()) < 1e-9
    )
    out.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "sampled_states": audit["sampled_states"],
                "rebuilt_rows": audit["counterfactual_rows_rebuilt"],
                "obs_deviation": obs_deviation,
                "target_deviation": target_deviation,
                "max_summary_deviation": max(audit["summary_deviation"].values()),
                "pass": audit["pass"],
            },
            indent=2,
        )
    )
    return 0 if audit["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
