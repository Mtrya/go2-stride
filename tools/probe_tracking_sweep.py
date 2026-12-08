"""Sweep flat-ground commands and score each run with a training reward config.

The sweep replays one checkpoint in MuJoCo over a list of velocity commands, each
from the same standing start. For every command it reports measured tracking in
successive one-second windows, contact-derived gait timing, and the terms of the
training reward recomputed from the MuJoCo trajectory. Use it to see what a policy
gives up in reward when it ignores a command axis, without training.
"""

import argparse
import csv
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import torch

from go2_stride.genesis.env import VelocityTrackingConfig
from go2_stride.genesis.hip_reward import moving_hip_position_cost
from go2_stride.interface import COMMAND_LIMITS, ControlConfig
from go2_stride.mujoco.eval import (
    CommandSegment,
    FootSample,
    MotionSample,
    TrajectorySample,
    evaluate_policy_in_mujoco,
    save_foot_trajectory_csv,
    save_motion_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.policy import load_mujoco_policy
from go2_stride.mujoco.sim import Go2MuJoCoSim

FEET = ("FL", "FR", "RL", "RR")
DEFAULT_COMMANDS = (-0.6, -0.4, -0.2, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
TERM_NAMES = (
    "tracking_linear",
    "tracking_yaw",
    "foot_air_time",
    "diagonal_contact",
    "base_height",
    "upright",
    "stand_still",
    "torque",
    "hip_pos",
    "roll_pitch_rate",
    "vertical_velocity",
)
# Training terms that need signals the MuJoCo trajectory samples do not carry.
OMITTED_TERMS = ("action_rate", "feet_stumble", "fall")
WINDOWS_S = ((1.0, 2.0), (2.0, 3.0), (3.0, 4.0))


def load_reward_config(path: Path) -> VelocityTrackingConfig:
    """Read the ``environment`` section of a training TOML or a run's ``config.json``."""
    if path.suffix == ".json":
        section = json.loads(path.read_text(encoding="utf-8"))["environment"]
    else:
        with path.open("rb") as stream:
            section = tomllib.load(stream)["environment"]
    return VelocityTrackingConfig(**section)


def touchdown_credit(contact: np.ndarray, period_s: float) -> np.ndarray:
    """Return the summed air-time credit of each control step for four feet.

    ``contact`` is a ``(steps, 4)`` flag array in ``FEET`` order. As in training, a
    foot earns ``clamp(air_time - 0.08, 0, 0.18)`` at the step it lands, and its air
    time restarts from zero while it stays in contact.
    """
    air = np.zeros(contact.shape[1])
    credit = np.zeros(len(contact))
    for index, down in enumerate(contact):
        landed = down & (air > 0)
        credit[index] = np.clip(air - 0.08, 0.0, 0.18)[landed].sum()
        air = np.where(down, 0.0, air + period_s)
    return credit


def _settled_flags(stopping: np.ndarray, period_s: float) -> np.ndarray:
    """Mark steps with at least 0.24 s of continuous zero command, as training does."""
    delay = max(1, round(0.24 / period_s))
    settled = np.zeros(len(stopping), dtype=bool)
    streak = 0
    for index in range(len(stopping)):
        streak = streak + 1 if stopping[index] else 0
        settled[index] = streak >= delay
    return settled


def reward_terms(
    samples: list[TrajectorySample],
    contact: np.ndarray,
    motion: list[MotionSample],
    config: VelocityTrackingConfig,
    control: ControlConfig,
    torque_limit_nm: np.ndarray,
) -> dict[str, np.ndarray]:
    """Recompute the identifiable training reward terms of a flat-ground run."""
    if not (len(samples) == len(motion) == len(contact)):
        raise ValueError("Trajectory, contact and motion samples must align step by step")
    period_s = control.period_s
    command = np.array([(s.cmd_vx_m_s, s.cmd_vy_m_s, s.cmd_wz_rad_s) for s in samples])
    measured = np.array([(s.meas_vx_m_s, s.meas_vy_m_s, s.meas_wz_rad_s) for s in samples])
    error_sq = (measured - command) ** 2
    linear_scale = np.full(len(samples), config.tracking_linear_error_scale)
    yaw_scale = np.full(len(samples), 0.25)
    stopping = (command == 0).all(axis=-1)
    if config.stop_linear_error_scale is not None:
        linear_scale = np.where(stopping, config.stop_linear_error_scale, linear_scale)
    if config.stop_yaw_error_scale is not None:
        yaw_scale = np.where(stopping, config.stop_yaw_error_scale, yaw_scale)
    vx, vy, yaw = command.T
    moving = ((command / COMMAND_LIMITS) ** 2).sum(axis=-1) > 0.04
    fl, fr, rl, rr = contact.T
    diagonal = (fl == rr) & (fr == rl) & (fl != fr)
    straight = (np.abs(vx) >= 0.3) & (np.abs(vy) < 0.25) & (np.abs(yaw) < 0.25)
    target = np.array(
        [
            control.standing_height_target_m if s.cmd_base_height_m is None else s.cmd_base_height_m
            for s in samples
        ]
    )
    height = np.array(
        [s.base_z_m if s.meas_base_height_m is None else s.meas_base_height_m for s in samples]
    )
    nominal = np.abs(target - control.standing_height_target_m) <= 0.025
    height_scale = np.ones(len(samples))
    if config.sprint_min_forward_m_s is not None:
        sprint = (vx >= config.sprint_min_forward_m_s) & nominal
        height_scale = np.where(sprint, config.sprint_base_height_scale, 1.0)
    gravity_z = np.array([s.proj_gravity_z for s in samples])
    settled = _settled_flags(stopping, period_s)
    unsupported = (~contact).mean(axis=-1)
    joint_speed_sq = np.array([(m.joint_speed_rms_rad_s / 4.0) ** 2 for m in motion])
    torque = np.array([m.actuator_torque_nm for m in motion]) / torque_limit_nm
    hip_names = [name for name in control.joint_names if name.endswith("_hip_joint")]
    nominal_hip = np.asarray(control.nominal_joint_pos_rad)[
        [control.joint_names.index(name) for name in hip_names]
    ]
    hip_error = np.array([m.hip_abduction_rad for m in motion]) - nominal_hip
    hip_cost = (
        moving_hip_position_cost(
            torch.as_tensor(hip_error, dtype=torch.float64),
            torch.as_tensor(command, dtype=torch.float64),
            config.hip_pos_lateral_scale,
        ).numpy()
        if config.hip_pos
        else np.zeros(len(samples))
    )
    vertical_velocity = np.gradient(height, period_s)
    body_rate_sq = np.array([(m.roll_rate_rad_s, m.pitch_rate_rad_s) for m in motion]) ** 2
    return {
        "tracking_linear": config.tracking_linear
        * np.exp(-error_sq[:, :2].sum(axis=-1) / linear_scale),
        "tracking_yaw": config.tracking_yaw * np.exp(-error_sq[:, 2] / yaw_scale),
        "foot_air_time": config.foot_air_time * touchdown_credit(contact, period_s) * moving,
        "diagonal_contact": config.diagonal_contact * (diagonal & straight),
        "base_height": -config.base_height * height_scale * (height - target) ** 2,
        "upright": -config.upright * (1.0 - gravity_z**2),
        "stand_still": -config.stand_still * settled * (unsupported + joint_speed_sq),
        "torque": -config.torque * (torque**2).sum(axis=-1),
        "hip_pos": -config.hip_pos * hip_cost,
        "roll_pitch_rate": -config.roll_pitch_rate * body_rate_sq.sum(axis=-1),
        "vertical_velocity": -config.vertical_velocity * vertical_velocity**2,
    }


def gait_metrics(contact: np.ndarray, clearance_m: np.ndarray, period_s: float) -> dict:
    """Describe contact timing over a window: step rate, duty, swing time and height.

    ``contact`` and ``clearance_m`` are ``(steps, 4)`` arrays in ``FEET`` order. Only
    swings that start and end inside the window contribute swing time and height.
    """
    steps = len(contact)
    swings, heights = [], []
    for foot in range(contact.shape[1]):
        down = contact[:, foot]
        start = None
        for index in range(steps):
            if not down[index] and start is None:
                start = index
            elif down[index] and start is not None:
                swings.append((index - start) * period_s)
                heights.extend(
                    value for value in clearance_m[start:index, foot] if value == value
                )  # NaN marks steps without a measured ground height
                start = None
    touchdowns = int((contact[1:] & ~contact[:-1]).sum())
    duration_s = steps * period_s
    return {
        "touchdowns_per_foot_hz": touchdowns / (contact.shape[1] * duration_s) if steps else 0.0,
        "duty_fraction": float(contact.mean()) if steps else 0.0,
        "swing_s": float(np.mean(swings)) if swings else 0.0,
        "swing_clearance_mm": float(np.mean(heights)) * 1e3 if heights else 0.0,
        "four_foot_air_fraction": float((~contact).all(axis=-1).mean()) if steps else 0.0,
    }


def joint_torque_limits_nm(control: ControlConfig) -> np.ndarray:
    """Return the MuJoCo motor range of each policy joint, as Genesis reads it."""
    model = Go2MuJoCoSim().model
    actuator_by_joint = dict(zip(model.actuator_trnid[:, 0], range(model.nu), strict=True))
    actuators = [actuator_by_joint[model.joint(name).id] for name in control.joint_names]
    return np.abs(model.actuator_ctrlrange[actuators]).max(axis=-1)


def _contact_arrays(feet: list[FootSample]) -> tuple[np.ndarray, np.ndarray]:
    """Group the per-step foot samples into ``(steps, 4)`` contact and clearance arrays.

    The evaluator appends one sample per foot in ``FEET`` order at every control step.
    """
    if len(feet) % len(FEET):
        raise ValueError("Expected four foot samples per control step")
    rows = [feet[start : start + len(FEET)] for start in range(0, len(feet), len(FEET))]
    if any([sample.foot for sample in row] != list(FEET) for row in rows):
        raise ValueError("Foot samples are not in FL, FR, RL, RR order")
    contact = np.array([[sample.contact for sample in row] for row in rows], dtype=bool)
    clearance = np.array(
        [
            [np.nan if sample.clearance_m is None else sample.clearance_m for sample in row]
            for row in rows
        ]
    )
    return contact, clearance


def run_sweep(
    checkpoint: Path,
    config: VelocityTrackingConfig,
    output: Path,
    *,
    commands: tuple[float, ...] = DEFAULT_COMMANDS,
    lateral_m_s: float = 0.0,
    yaw_rad_s: float = 0.0,
    target_height_m: float | None = None,
    settle_s: float = 2.0,
    hold_s: float = 4.0,
) -> dict:
    """Replay every forward command from rest and write one row per command and window."""
    policy, control = load_mujoco_policy(checkpoint)
    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    torque_limit_nm = joint_torque_limits_nm(control)
    output.mkdir(parents=True, exist_ok=False)
    settle_steps = round(settle_s / control.period_s)
    rest = CommandSegment(settle_s, 0.0, 0.0, 0.0, target_height_m)
    stop = CommandSegment(1.0, 0.0, 0.0, 0.0, target_height_m)
    rows = []
    for vx in commands:
        name = f"vx{vx:+.2f}"
        motion_segment = CommandSegment(hold_s, vx, lateral_m_s, yaw_rad_s, target_height_m)
        feet: list[FootSample] = []
        motion: list[MotionSample] = []
        summary, samples = evaluate_policy_in_mujoco(
            policy,
            control,
            schedule=(rest, motion_segment, stop),
            foot_samples=feet,
            motion_samples=motion,
        )
        save_trajectory_csv(output / f"{name}-speed.csv", samples)
        save_foot_trajectory_csv(output / f"{name}-feet.csv", feet)
        save_motion_trajectory_csv(output / f"{name}-motion.csv", motion)
        if not samples:
            continue
        contact, clearance = _contact_arrays(feet)
        terms = reward_terms(samples, contact, motion, config, control, torque_limit_nm)
        for start_s, end_s in WINDOWS_S:
            if start_s >= hold_s:
                continue
            first = settle_steps + round(start_s / control.period_s)
            last = min(settle_steps + round(end_s / control.period_s), len(samples))
            if last <= first:
                continue
            window = samples[first:last]
            errors = np.array([s.meas_vx_m_s - s.cmd_vx_m_s for s in window])
            heights = [s.meas_base_height_m for s in window if s.meas_base_height_m is not None]
            rows.append(
                {
                    "run": name,
                    "vx_cmd_m_s": vx,
                    "vy_cmd_m_s": lateral_m_s,
                    "wz_cmd_rad_s": yaw_rad_s,
                    "height_cmd_m": target_height_m or control.standing_height_target_m,
                    "window_start_s": start_s,
                    "window_end_s": end_s,
                    "steps": len(window),
                    "fell": summary.fell,
                    "vx_mean_m_s": float(np.mean([s.meas_vx_m_s for s in window])),
                    "vx_rmse_m_s": float(np.sqrt(np.mean(errors**2))),
                    "height_mean_m": float(np.mean(heights)) if heights else float("nan"),
                    **{
                        f"term_{key}": float(value[first:last].mean())
                        for key, value in terms.items()
                    },
                    **gait_metrics(contact[first:last], clearance[first:last], control.period_s),
                }
            )
    with (output / "sweep.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "checkpoint_sha256": checkpoint_sha256,
        "forward_speed_limit_m_s": control.forward_speed_limit_m_s,
        "base_height_range_m": control.base_height_range_m,
        "standing_height_target_m": control.standing_height_target_m,
        "commands_m_s": list(commands),
        "lateral_m_s": lateral_m_s,
        "yaw_rad_s": yaw_rad_s,
        "target_height_m": target_height_m or control.standing_height_target_m,
        "settle_s": settle_s,
        "hold_s": hold_s,
        "windows_s": [list(window) for window in WINDOWS_S],
        "reward_terms": list(TERM_NAMES),
        "omitted_terms": list(OMITTED_TERMS),
        "rows": len(rows),
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path, help="Training TOML or a run's config.json")
    parser.add_argument("output", type=Path, help="New result directory")
    parser.add_argument(
        "--vx", help="Comma-separated forward commands in m/s (default: -0.6 to 1.2 m/s)"
    )
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral command in every run")
    parser.add_argument("--wz", type=float, default=0.0, help="Yaw command in every run")
    parser.add_argument("--height", type=float, help="Height command in every run")
    args = parser.parse_args(argv)
    commands = tuple(float(value) for value in args.vx.split(",")) if args.vx else DEFAULT_COMMANDS
    report = run_sweep(
        args.checkpoint,
        load_reward_config(args.config),
        args.output,
        commands=commands,
        lateral_m_s=args.vy,
        yaw_rad_s=args.wz,
        target_height_m=args.height,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
