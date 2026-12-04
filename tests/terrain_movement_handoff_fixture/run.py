"""Check movement teachers from identical terrain-student states."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import MOTIONS, STOP, score_segments  # noqa: E402


class MovementHandoff(torch.nn.Module):
    def __init__(self, student, teacher, teacher_command):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.config = student.config
        self.teacher_command = teacher_command
        self.teacher_ticks = 0

    def initial_actor_state(self):
        return self.student.initial_actor_state()

    def actor_step(self, obs, state):
        use_teacher = torch.equal(obs[:3], self.teacher_command)
        self.teacher_ticks += use_teacher
        policy = self.teacher if use_teacher else self.student
        return policy.actor_step(obs, state)


def cases():
    for name, lower in (
        ("backward", CommandSegment(6.0, -0.30, 0, 0)),
        ("left", CommandSegment(6.0, 0, 0.18, 0)),
    ):
        target = MOTIONS[name]
        yield name, (STOP, target, STOP), target
        yield f"{name}-lower", (STOP, lower, STOP), lower
        yield f"{name}-after-forward", (STOP, MOTIONS["forward"], STOP, target, STOP), target


def main(fixture, output):
    torch.set_num_threads(4)
    student, control = load_policy(fixture / "terrain-student.pt")
    assert control.period_s == 0.02
    teachers = {"original": student}
    for label in ("flat-four", "flat-three"):
        teacher, teacher_control = load_policy(fixture / f"{label}.pt")
        assert teacher_control == control
        assert student.config.actor_obs_size == teacher.config.actor_obs_size
        teachers[label] = teacher
    for policy in teachers.values():
        assert policy.config.actor_history == "none" and not policy.config.forward_height_probes_m
    summary = {}
    for label, teacher in teachers.items():
        folder = output / label
        folder.mkdir(parents=True)
        summary[label] = {}
        for name, schedule, target in cases():
            command = torch.tensor(
                (target.vx_m_s, target.vy_m_s, target.wz_rad_s), dtype=torch.float64
            )
            command = (
                command * torch.tensor(control.observation_scales.command, dtype=torch.float64)
            ).float()
            policy = MovementHandoff(student, teacher, command)
            feet = []
            rollout, samples = evaluate_policy_in_mujoco(
                policy, control, schedule, foot_samples=feet
            )
            complete = rollout.finite and not rollout.fell and len(samples) == rollout.total_steps
            assert len(feet) == 4 * len(samples)
            if complete:
                assert policy.teacher_ticks == 300
            segments = score_segments(samples, feet, schedule, control.period_s, complete)
            save_trajectory_csv(folder / f"{name}.csv", samples)
            save_foot_trajectory_csv(folder / f"{name}-feet.csv", feet)
            summary[label][name] = {
                "rollout": asdict(rollout),
                "teacher_ticks": policy.teacher_ticks,
                "segments": segments,
                "pass": all(segment["pass"] for segment in segments),
            }
            print(f"GO2_TERRAIN_MOVEMENT_HANDOFF {label} {name} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
