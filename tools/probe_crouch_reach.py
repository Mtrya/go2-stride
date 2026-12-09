"""Probe the static crouch height reachable with the current action limits and PD gains."""

import argparse
import json
from pathlib import Path

import numpy as np

from go2_stride.interface import ControlConfig, joint_targets_numpy
from go2_stride.mujoco.sim import Go2MuJoCoSim


def _upright_z(base_quat_wxyz: np.ndarray) -> float:
    w, x, y, z = base_quat_wxyz
    return float(1.0 - 2.0 * (x * x + y * y))


def _action(thigh: float, calf: float, hip: float = 0.0) -> np.ndarray:
    return np.tile(np.array([hip, thigh, calf]), 4)


def probe(
    output: Path,
    *,
    seconds: float = 3.0,
    kp_nm_per_rad: float = 40.0,
    kd_nms_per_rad: float = 1.0,
) -> dict:
    control = ControlConfig(
        nominal_joint_pos_rad=(0.0, 0.72, -1.42) * 4,
        action_scale_rad=0.5,
    )
    sim = Go2MuJoCoSim()
    settle_steps = max(1, round(seconds / control.period_s))
    window_steps = max(1, round(0.5 / control.period_s))
    patterns = [
        (f"thigh_{thigh:+.2f}_calf_{calf:+.2f}", _action(thigh, calf))
        for thigh in (-1.0, -0.5, 0.0, 0.5, 1.0)
        for calf in (-1.0, -0.75, -0.5, -0.25, 0.0)
    ]
    patterns.append(("all_min", np.full(12, -1.0)))

    cases = {}
    for name, action in patterns:
        sim.reset_to_standing()
        heights = []
        for _ in range(settle_steps):
            telemetry = sim.step_joint_targets(
                dict(
                    zip(
                        control.joint_names,
                        joint_targets_numpy(action, control),
                        strict=True,
                    )
                ),
                n_substeps=10,
                kp_nm_per_rad=kp_nm_per_rad,
                kd_nms_per_rad=kd_nms_per_rad,
            )
            heights.append(
                (telemetry.base_pos_m[2], _upright_z(telemetry.base_quat_wxyz))
            )
        window = heights[-window_steps:]
        heights_m = [height for height, _ in window]
        upright = [upright for _, upright in window]
        cases[name] = {
            "action": {
                "hip": float(action[0]),
                "thigh": float(action[1]),
                "calf": float(action[2]),
            },
            "final_base_height_m": float(np.mean(heights_m)),
            "min_base_height_m": float(np.min(heights_m)),
            "max_base_height_m": float(np.max(heights_m)),
            "mean_upright_z": float(np.mean(upright)),
            "stable": bool(np.mean(upright) >= 0.95),
        }

    report = {
        "action_scale_rad": control.action_scale_rad,
        "kp_nm_per_rad": kp_nm_per_rad,
        "kd_nms_per_rad": kd_nms_per_rad,
        "settle_s": settle_steps * control.period_s,
        "window_s": window_steps * control.period_s,
        "cases": cases,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--kp", type=float, default=40.0)
    parser.add_argument("--kd", type=float, default=1.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = probe(
        args.output,
        seconds=args.seconds,
        kp_nm_per_rad=args.kp,
        kd_nms_per_rad=args.kd,
    )
    for name, case in report["cases"].items():
        print(f"{name}: height={case['final_base_height_m']:.4f} stable={case['stable']}")


if __name__ == "__main__":
    main()
