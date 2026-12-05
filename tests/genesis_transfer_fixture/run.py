"""Compare the Genesis distillation teacher and students in both simulators."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import transfer_replay
from yaw_replay import YawBlend

from go2_stride.mujoco.policy import ReverseBlendPolicy
from go2_stride.rl.policy import load_policy

COMMANDS = (
    (0, 0, 0),
    (0.50, 0, 0),
    (-0.50, 0, 0),
    (-0.30, 0, 0),
    (0, 0, -0.40),
    (0, 0, -0.25),
    (0, 0, 0.40),
)
CASES = (
    "zero",
    "forward",
    "backward",
    "backward-low",
    "right-040",
    "right-025",
    "left-040",
    "nominal",
)
LEG_NAMES = ("FL", "FR", "RL", "RR")


class Teacher(YawBlend):
    def forward(self, observations):
        actions = torch.stack([self.actor_step(obs, None)[0].tanh() for obs in observations])
        self.trace.clear()
        self.previous_action = None
        return actions


def load(fixture):
    terrain, control = load_policy(fixture / "terrain.pt")
    actors = {}
    names = ("reverse", "turn-left", "turn-right", "fixed-2", "student-2")
    for name in names:
        actor, actor_control = load_policy(fixture / f"{name}.pt")
        assert actor_control == control
        assert actor.config.actor_obs_size == terrain.config.actor_obs_size
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
        actors[name] = actor
    scales = control.observation_scales.command
    base = ReverseBlendPolicy(terrain, actors["reverse"], scales[0]).eval()
    teacher = Teacher(base, actors["turn-left"], actors["turn-right"], scales, 0.20)
    return {
        "teacher": teacher,
        "fixed-2": actors["fixed-2"],
        "student-2": actors["student-2"],
    }, control


def swings(contacts):
    floor = [index for index, contact in enumerate(contacts) if contact]
    return sum(nxt - prev >= 3 for prev, nxt in zip(floor, floor[1:]))


def summarize(rows, command):
    moving = rows[50:350]
    late = rows[200:350]
    stop = rows[375:400]
    axes = list(zip(*(sample["velocity"] for sample in late)))
    errors = [median(abs(value - target) for value in axis) for axis, target in zip(axes, command)]
    steps = len(rows)
    motion = [median(axis) for axis in axes]
    feet = {
        leg: swings([sample["foot_contact"][index] for sample in moving])
        for index, leg in enumerate(LEG_NAMES)
    }
    stop_speed = (
        median((x * x + y * y) ** 0.5 for x, y, _ in (row["velocity"] for row in stop))
        if stop
        else None
    )
    stop_yaw = median(abs(row["velocity"][2]) for row in stop) if stop else None
    pass_motion = bool(
        any(command)
        and steps == 400
        and rows[-1]["failure"] is None
        and len(late) == 150
        and errors[0] <= (0.15 if command[0] else 0.10)
        and errors[1] <= 0.10
        and errors[2] <= 0.20
        and min(feet.values()) >= 2
    )
    return {
        "steps": steps,
        "failure": rows[-1]["failure"],
        "motion_median": motion,
        "motion_abs_error": errors,
        "complete_swings": feet,
        "stop_planar_speed": stop_speed,
        "stop_yaw_abs": stop_yaw,
        "pass_motion": pass_motion,
        "pass_stop": (
            steps == 400
            and rows[-1]["failure"] is None
            and stop_speed <= 0.08
            and stop_yaw <= 0.10
        ),
    }


def trace_action_gap(rows, teacher, students, control):
    inputs = torch.tensor([sample["observation"] for sample in rows])
    target = teacher(inputs)
    deltas = []
    for actor in students:
        error = (actor(inputs) - target).square().mean(dim=-1).sqrt() * control.action_scale_rad
        deltas.append(error.tolist())
    for row, first, second in zip(rows, *deltas, strict=True):
        row["fixed_target_rms_rad"] = first
        row["student_target_rms_rad"] = second


@torch.no_grad()
def main(fixture, output, smoke=False):
    torch.set_num_threads(4)
    actors, control = load(fixture)
    transfer_replay.COMMANDS = COMMANDS
    transfer_replay.CASES = CASES
    if smoke:
        transfer_replay.COMMANDS = COMMANDS[4:5]
        transfer_replay.CASES = CASES[4:5] + ("nominal",)
    output.mkdir()
    summary = {}
    for label, actor in actors.items():
        genesis, genesis_obs = transfer_replay.genesis_replay(actor, control)
        mujoco, mujoco_obs = transfer_replay.mujoco_replay(actor, control)
        assert max(abs(a - b) for a, b in zip(genesis_obs, mujoco_obs, strict=True)) < 1e-6
        summary[label] = {}
        for sim, replays in (("genesis", genesis), ("mujoco", mujoco)):
            summary[label][sim] = {}
            commands = (*transfer_replay.COMMANDS, (0, 0, 0))
            for (name, rows), command in zip(replays.items(), commands, strict=True):
                for tick, sample in enumerate(rows):
                    sample["command"] = command if 50 <= tick < 350 else (0, 0, 0)
                if not smoke and name != "nominal":
                    trace_action_gap(
                        rows, actors["teacher"], (actors["fixed-2"], actors["student-2"]), control
                    )
                summary[label][sim][name] = summarize(rows, command)
                (output / f"{label}-{sim}-{name}.json").write_text(
                    json.dumps(rows, separators=(",", ":"), allow_nan=False) + "\n"
                )
        for name in transfer_replay.CASES:
            g = torch.tensor(genesis[name][0]["targets_rad"])
            m = torch.tensor(mujoco[name][0]["targets_rad"])
            torch.testing.assert_close(g, m, atol=2e-6, rtol=0)
        print(f"GO2_GENESIS_TRANSFER {label}: {len(genesis) + len(mujoco)} replays", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.smoke)
