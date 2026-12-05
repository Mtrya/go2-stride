"""Replay continuous right-yaw onset schedules and intermediate commands."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from collection import evaluate
from local_replay import extra_cases, load_bundle
from run_scaled_flat_ppo import MOTIONS, STOP
from startup_replay import StartupStopActor
from stop_replay import LONG_STOP, ReplayVideo
from yaw_replay import TRANSLATION_LIMITS, smoothstep, yaw_weight
from yaw_source import YawCorrection

from go2_stride.mujoco.eval import CommandSegment
from go2_stride.rl.policy import load_policy

ONSETS = {"direct-yaw": 0.0, "onset-025": 0.25, "onset-030": 0.30}
MIDPOINTS = (0.275, 0.30, 0.325, 0.35, 0.375)
SATURATION = 0.40


class RangeYaw(YawCorrection):
    def __init__(self, base, left, right, control, onset):
        super().__init__(base, left, right, control)
        self.onset = onset

    def blend_weight(self, vx, vy, wz):
        weight = yaw_weight(vx, vy, wz, TRANSLATION_LIMITS["narrow"])
        if wz >= 0 or self.onset == 0 or weight == 0 or wz <= -SATURATION:
            return weight
        progress = (-wz - self.onset) / (SATURATION - self.onset)
        return weight * smoothstep(progress) / smoothstep(-wz / SATURATION)


def stepped_yaw(values, frame_duration):
    return tuple(CommandSegment(frame_duration, 0, 0, value / 1000) for value in values)


def range_cases(smoke):
    prefixes = {
        "standing": (STOP,),
        "after-forward": (STOP, MOTIONS["forward"], STOP),
        "after-backward": (STOP, MOTIONS["backward"], STOP),
    }
    if smoke:
        prefixes = {"after-backward": prefixes["after-backward"]}
    amplitudes = (0.35,) if smoke else MIDPOINTS
    cases = {
        f"pure-{start}-right-{round(1000 * magnitude):03d}": (
            *prefix,
            CommandSegment(6.0, 0, 0, -magnitude),
            LONG_STOP,
        )
        for start, prefix in prefixes.items()
        for magnitude in amplitudes
    }
    for name, sign, duration in (("right-slow", -1, 0.12), ("right-fast", -1, 0.04)):
        if smoke and name == "right-slow":
            continue
        ramp = tuple(sign * level for level in range(25, 425, 25))
        cases[f"ramp-{name}"] = (
            STOP,
            *stepped_yaw(ramp, duration),
            CommandSegment(2.0, 0, 0, -0.40),
            *stepped_yaw(reversed(ramp[:-1]), duration),
            LONG_STOP,
        )
    if not smoke:
        cases["ramp-left-through-right"] = (
            STOP,
            CommandSegment(2.0, 0, 0, 0.40),
            *stepped_yaw(range(375, -400, -25), 0.08),
            CommandSegment(2.0, 0, 0, -0.40),
            LONG_STOP,
        )
    return cases


def main(fixture, output, smoke=False):
    torch.set_num_threads(4)
    policy, control = load_bundle(fixture / "narrow.pt")
    left, left_control = load_policy(fixture / "turn-left.pt")
    right, right_control = load_policy(fixture / "turn-right.pt")
    assert left_control == right_control == control
    assert policy.band == 0.04 and control.period_s == 0.02
    base = StartupStopActor(policy, control.period_s, 0.0).eval()
    models = {
        key: RangeYaw(base, left, right, control, onset).eval() for key, onset in ONSETS.items()
    }
    output.mkdir()
    specs = {"onsets_rad_s": ONSETS, "saturation_rad_s": SATURATION, "midpoints_rad_s": MIDPOINTS}
    (output / "config.json").write_text(json.dumps(specs, indent=2) + "\n")
    videos = (
        ()
        if smoke
        else {
            (arm, route)
            for arm in models
            for route in ("pure-after-backward-right-350", "ramp-left-through-right")
        }
    )
    with patch("go2_stride.mujoco.eval.FollowVideo", ReplayVideo):
        evaluate(
            models,
            control,
            output,
            smoke,
            extra_flat=extra_cases(smoke) | range_cases(smoke),
            record_routes=videos,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.smoke)
