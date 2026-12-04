"""Measure same-state action changes when only the current height sample is masked."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from go2_stride.interface import joint_targets_numpy, observation_numpy
from go2_stride.mujoco.control import MuJoCoPolicy
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.perception import scale_height_contrast
from go2_stride.rl.policy import load_policy


def probe(root, checkpoint, case, contact_s):
    policy, control = load_policy(checkpoint)
    assert policy.config.forward_height_probes_m
    scene = root / "generated" / case / "scene.xml"
    sim = Go2MuJoCoSim(scene_path=scene)
    controller = MuJoCoPolicy(sim, policy, control)
    schedule = [
        CommandSegment(**row) for row in json.loads((root / "scenes/cross.json").read_text())
    ]
    diffs = []
    heights_hit = 0
    with torch.inference_mode():
        for segment in schedule:
            cmd = np.asarray((segment.vx_m_s, segment.vy_m_s, segment.wz_rad_s))
            for _ in range(round(segment.duration_s / control.period_s)):
                state = controller.telemetry
                if state.sim_time_s >= contact_s - 1e-9:
                    break
                if segment.vx_m_s != 0:
                    obs = observation_numpy(
                        cmd,
                        state.base_quat_wxyz,
                        state.base_angular_vel_rad_s,
                        np.array([state.joint_pos_rad[name] for name in control.joint_names]),
                        np.array([state.joint_vel_rad_s[name] for name in control.joint_names]),
                        controller._previous_action,
                        control,
                    )
                    reading = controller._height_sensor.measure(state)
                    plane = np.full_like(reading, state.base_pos_m[2])
                    heights_hit += np.any(plane - reading > 1e-6)
                    mixed = []
                    for values in (reading, plane):
                        encoded = scale_height_contrast(
                            values, policy.config.forward_height_contrast_scale
                        )
                        frame = torch.as_tensor(np.concatenate((obs, encoded)), dtype=torch.float32)
                        mu, _ = policy.actor_step(frame, controller._actor_state)
                        mixed.append(joint_targets_numpy(mu.tanh().numpy(), control))
                    diffs.append(np.sqrt(np.mean((mixed[0] - mixed[1]) ** 2)))
                controller.step(cmd)
    return {
        "motion_ticks": len(diffs),
        "nonflat_ticks": int(heights_hit),
        "median_joint_target_rms_rad": float(np.median(diffs)) if diffs else None,
        "max_joint_target_rms_rad": float(np.max(diffs)) if diffs else None,
    }


def main():
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    results = {}
    for arg in sys.argv[2:]:
        label, checkpoint = arg.split("=", 1)
        results[label] = {}
        for case in ("stairs-0", "stairs-1", "obstacles-0", "obstacles-1", "obstacles-longer"):
            record = json.loads((root / "replay" / label / f"{case}.json").read_text())
            contact = record["first_obstacle_contact"]
            cutoff = contact["sim_time_s"] if contact else record["survival_time_s"]
            results[label][case] = probe(root, Path(checkpoint), case, cutoff)
    (root / "same-state-actions.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
