"""Summarize per-term reward magnitudes from an acceptance trajectory window."""

import argparse
import ast
import json
import tomllib
from pathlib import Path

import numpy as np

from go2_stride.mujoco.sim import Go2MuJoCoSim


def _rows(path: Path) -> list[dict]:
    import csv

    with path.open() as stream:
        return list(csv.DictReader(stream))


def _torque_limits() -> np.ndarray:
    model = Go2MuJoCoSim().model
    return np.maximum(np.abs(model.actuator_ctrlrange[:, 0]), model.actuator_ctrlrange[:, 1])


def summarize(
    output: Path,
    configuration: Path,
    *,
    start_s: float,
    end_s: float,
    period_s: float = 0.02,
) -> dict:
    with configuration.open("rb") as stream:
        config = tomllib.load(stream)["environment"]
    weights = {
        "tracking_linear": 2.0,
        "tracking_linear_error_scale": 0.25,
        "tracking_yaw": 1.0,
        "upright": 0.5,
        "base_height": 6.0,
        "base_height_loss": "absolute",
        "vertical_velocity": 0.4,
        "roll_pitch_rate": 0.03,
        "torque": 0.01,
        "mechanical_power": 0.01,
        "dof_acc": 0.05,
        **config,
    }
    velocity_rows = _rows(output / "velocity.csv")
    body_rows = _rows(output / "body.csv")
    if len(velocity_rows) != len(body_rows):
        raise ValueError("Velocity and body logs must have the same number of rows")
    indices = [
        index
        for index, row in enumerate(velocity_rows)
        if start_s <= float(row["sim_time_s"]) <= end_s
    ]
    if not indices:
        raise ValueError("The requested window does not overlap the trajectory")
    torque_limits = _torque_limits()
    velocity_reference = 1.0 / 0.05
    terms = {
        name: []
        for name in (
            "tracking_linear",
            "tracking_yaw",
            "upright",
            "base_height",
            "vertical_velocity",
            "roll_pitch_rate",
            "torque",
            "mechanical_power",
            "dof_acc",
        )
    }
    previous_speed_rms = None
    previous_height = None
    for index in indices:
        row = velocity_rows[index]
        body = body_rows[index]
        vx, vy, wz = (
            float(row[f"meas_{axis}_m_s"] if axis != "wz" else row["meas_wz_rad_s"])
            for axis in ("vx", "vy", "wz")
        )
        cmd = (float(row["cmd_vx_m_s"]), float(row["cmd_vy_m_s"]), float(row["cmd_wz_rad_s"]))
        error = np.square(np.subtract((vx, vy, wz), cmd))
        terms["tracking_linear"].append(
            weights["tracking_linear"]
            * np.exp(-error[:2].sum() / weights["tracking_linear_error_scale"])
        )
        terms["tracking_yaw"].append(weights["tracking_yaw"] * np.exp(-error[2] / 0.25))
        gravity_z = float(row["proj_gravity_z"])
        terms["upright"].append(-weights["upright"] * max(0.0, 1.0 - gravity_z * gravity_z))
        height = float(row["meas_base_height_m"])
        target = float(row["cmd_base_height_m"])
        if weights["base_height_loss"] == "absolute":
            height_error = abs(height - target)
        else:
            height_error = (height - target) ** 2
        terms["base_height"].append(-weights["base_height"] * height_error)
        if previous_height is None:
            vertical_speed = 0.0
        else:
            vertical_speed = (height - previous_height) / period_s
        terms["vertical_velocity"].append(-weights["vertical_velocity"] * vertical_speed**2)
        previous_height = height
        base_velocity = np.array(
            [float(body["roll_rate_rad_s"]), float(body["pitch_rate_rad_s"])]
        )
        terms["roll_pitch_rate"].append(
            -weights["roll_pitch_rate"] * np.square(base_velocity).sum()
        )
        torques = np.array(ast.literal_eval(body["actuator_torque_nm"]))
        normalized = np.divide(
            torques,
            torque_limits,
            out=np.zeros_like(torques),
            where=torque_limits > 0,
        )
        terms["torque"].append(-weights["torque"] * np.square(normalized).sum())
        speed_rms = float(body["joint_speed_rms_rad_s"])
        torque_rms = float(np.sqrt(np.mean(normalized**2)))
        terms["mechanical_power"].append(
            -weights["mechanical_power"] * 12.0 * torque_rms * speed_rms / velocity_reference
        )
        if previous_speed_rms is None:
            acceleration_sq = 0.0
        else:
            acceleration_sq = (speed_rms - previous_speed_rms) / period_s
        scaled_acceleration = acceleration_sq / velocity_reference
        terms["dof_acc"].append(-weights["dof_acc"] * 12.0 * scaled_acceleration**2)
        previous_speed_rms = speed_rms

    summary = {}
    for name, values in terms.items():
        array = np.array(values)
        summary[name] = {
            "mean": float(array.mean()),
            "p95_abs": float(np.percentile(np.abs(array), 95)),
            "min": float(array.min()),
            "max": float(array.max()),
        }
    tracking = np.array(terms["tracking_linear"]) + np.array(terms["tracking_yaw"])
    penalties = sum(
        np.array(terms[name])
        for name in (
            "upright",
            "base_height",
            "vertical_velocity",
            "roll_pitch_rate",
            "torque",
            "mechanical_power",
            "dof_acc",
        )
    )
    summary["window"] = {
        "start_s": start_s,
        "end_s": end_s,
        "steps": len(indices),
        "mean_tracking_reward": float(tracking.mean()),
        "mean_penalty_reward": float(penalties.mean()),
    }
    note = {
        "mechanical_power": "approximated by the 12 * torque_rms * speed_rms upper bound",
        "dof_acc": "approximated from the change in joint-speed RMS",
        "vertical_velocity": "finite difference of the logged base height",
        "action_rate": "not logged (requires policy actions); omitted",
    }
    summary["approximations"] = note
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    summary = summarize(args.output, args.configuration, start_s=args.start, end_s=args.end)
    for name, values in summary.items():
        if name in ("window", "approximations"):
            continue
        print(f"{name:20s} mean={values['mean']:+.4f} p95|x|={values['p95_abs']:.4f}")
    print(json.dumps(summary["window"], indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
