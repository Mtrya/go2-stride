"""Compare frozen flat locomotion checkpoints for combined motion and reversal."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import torch
from collection import evaluate
from local_replay import extra_cases, load_bundle
from run_scaled_flat_ppo import MOTIONS, STOP
from startup_replay import StartupStopActor
from stop_replay import LONG_STOP, ReplayVideo
from yaw_range import RangeYaw
from yaw_replay import smoothstep

from go2_stride.mujoco.eval import CommandSegment
from go2_stride.rl.policy import load_policy

OPTIONS = ("base", "source-200", "source-300")


def movement_weight(vx, vy, wz):
    if vx < 0:
        return smoothstep((-vx - 0.10) / 0.20)
    return smoothstep((vx - 0.24) / 0.11) * smoothstep(abs(vy) / 0.18) * smoothstep(abs(wz) / 0.35)


class CombinedActor(torch.nn.Module):
    def __init__(self, base, specialist, control):
        super().__init__()
        self.base, self.specialist = base, specialist
        self.config = base.config
        self.scales = control.observation_scales.command

    def initial_actor_state(self):
        return self.base.initial_actor_state()

    def actor_step(self, obs, state):
        base, state = self.base.actor_step(obs, state)
        vx, vy, wz = (
            value / scale for value, scale in zip(obs[:3].tolist(), self.scales, strict=True)
        )
        weight = movement_weight(vx, vy, wz)
        if weight == 0:
            return base, state
        target, _ = self.specialist.actor_step(obs, None)
        if weight == 1:
            return target, state
        bounded = base.tanh().lerp(target.tanh(), weight)
        limit = 1 - torch.finfo(bounded.dtype).eps
        return bounded.clamp(-limit, limit).atanh(), state


def combination_cases(smoke):
    cases = {}
    prefixes = ("backward",) if smoke else ("forward", "backward")
    for preceding in prefixes:
        prefix = (STOP, MOTIONS[preceding], STOP)
        for target in ("combined-forward", "combined-backward"):
            cases[f"{target}-after-{preceding}"] = (*prefix, MOTIONS[target], LONG_STOP)
    if not smoke:
        cases["combined-direct-reversal"] = (
            STOP,
            MOTIONS["combined-forward"],
            MOTIONS["combined-backward"],
            LONG_STOP,
        )
        cases["combined-low-backward-same-sign"] = (
            STOP,
            CommandSegment(6, -0.20, -0.15, -0.25),
            LONG_STOP,
        )
    return cases


def save_weights(output, active_arms):
    for arm in active_arms:
        for replay in (output / arm).glob("*.csv"):
            if replay.stem.endswith(("-feet", "-actions")):
                continue
            path = replay.with_name(f"{replay.stem}-weights.csv")
            with (
                replay.open(newline="", encoding="utf-8") as source,
                path.open("w", newline="", encoding="utf-8") as target,
            ):
                writer = csv.writer(target)
                writer.writerow(("sim_time_s", "combined_weight"))
                for row in csv.DictReader(source):
                    weight = movement_weight(
                        float(row["cmd_vx_m_s"]),
                        float(row["cmd_vy_m_s"]),
                        float(row["cmd_wz_rad_s"]),
                    )
                    writer.writerow((row["sim_time_s"], weight if arm != "base" else 0.0))


def main(fixture, output, onset, smoke):
    torch.set_num_threads(4)
    policy, control = load_bundle(fixture / "narrow.pt")
    actors = {}
    for label in ("turn-left", "turn-right", "source-200", "source-300"):
        actor, checkpoint_control = load_policy(fixture / f"{label}.pt")
        assert checkpoint_control == control
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
        actors[label] = actor
    standing = StartupStopActor(policy, control.period_s, 0.0).eval()
    yaw = RangeYaw(standing, actors["turn-left"], actors["turn-right"], control, onset).eval()
    models = {"base": yaw}
    models.update({key: CombinedActor(yaw, actors[key], control).eval() for key in OPTIONS[1:]})
    output.mkdir()
    configuration = {"yaw_onset_rad_s": onset, "period_s": control.period_s, "arms": OPTIONS}
    (output / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    records = () if smoke else {(arm, "combined-backward-after-backward") for arm in models}
    with patch("go2_stride.mujoco.eval.FollowVideo", ReplayVideo):
        evaluate(
            models,
            control,
            output,
            smoke,
            extra_flat=extra_cases(smoke) | combination_cases(smoke),
            record_routes=records,
        )
    save_weights(output, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--onset", type=float, required=True, choices=(0.0, 0.25, 0.30))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.onset, args.smoke)
