"""Measure how close the deployed policy runs to its normalized action limits."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np

from go2_stride.interface import world_to_base_numpy
from go2_stride.mujoco.control import MuJoCoPolicy
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.rl.policy import load_policy

SATURATION_LEVEL = 0.95


def _upright_z(quat_wxyz: np.ndarray) -> float:
    _, x, y, _ = quat_wxyz
    return float(1.0 - 2.0 * (x * x + y * y))


def probe(
    checkpoint: Path,
    output: Path,
    *,
    speed: float,
    settle_s: float = 1.0,
    hold_s: float = 3.0,
) -> dict:
    policy, control = load_policy(checkpoint)
    sim = Go2MuJoCoSim()
    controller = MuJoCoPolicy(sim, policy, control)
    period_s = control.period_s
    settle_steps = round(settle_s / period_s)
    hold_steps = round(hold_s / period_s)
    actions = []
    speeds_measured = []
    fell = False
    for step in range(settle_steps + hold_steps):
        command = np.zeros(3) if step < settle_steps else np.array([speed, 0.0, 0.0])
        telemetry = controller.step(command)
        upright = _upright_z(telemetry.base_quat_wxyz)
        if upright < 0.5 or not telemetry.is_finite:
            fell = True
            break
        if step >= settle_steps + settle_steps // 2:
            actions.append(controller.last_action.copy())
            body_velocity = world_to_base_numpy(
                telemetry.base_quat_wxyz, telemetry.base_linear_vel_world_m_s
            )
            speeds_measured.append(float(body_velocity[0]))
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    matrix = np.array(actions) if actions else np.empty((0, len(control.joint_names)))
    saturated = np.abs(matrix) > SATURATION_LEVEL
    per_joint = {
        name: {
            "mean_abs": float(np.mean(np.abs(matrix[:, index]))) if matrix.size else None,
            "saturation_fraction": (float(np.mean(saturated[:, index])) if matrix.size else None),
        }
        for index, name in enumerate(control.joint_names)
    }
    report = {
        "checkpoint_sha256": digest,
        "command_m_s": speed,
        "action_scale_rad": control.action_scale_rad,
        "saturation_level": SATURATION_LEVEL,
        "steps": len(actions),
        "fell": fell,
        "measured_vx_mean_m_s": float(np.mean(speeds_measured)) if speeds_measured else None,
        "max_abs_action": float(np.max(np.abs(matrix))) if matrix.size else None,
        "p95_abs_action": float(np.percentile(np.abs(matrix), 95)) if matrix.size else None,
        "mean_abs_action": float(np.mean(np.abs(matrix))) if matrix.size else None,
        "saturation_fraction": float(np.mean(saturated)) if matrix.size else None,
        "per_joint": per_joint,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speed", type=float, default=2.8)
    parser.add_argument("--settle-s", type=float, default=1.0)
    parser.add_argument("--hold-s", type=float, default=3.0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = probe(
        args.checkpoint,
        args.output,
        speed=args.speed,
        settle_s=args.settle_s,
        hold_s=args.hold_s,
    )
    print(
        f"vx={report['measured_vx_mean_m_s']} "
        f"max|a|={report['max_abs_action']} p95={report['p95_abs_action']} "
        f"sat={report['saturation_fraction']} fell={report['fell']}"
    )


if __name__ == "__main__":
    main()
