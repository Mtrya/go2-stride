"""Replay learned standing corrections while preserving initial motion states."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from collection import evaluate
from local_replay import StopActor, extra_cases, load_bundle
from stop_replay import ReplayVideo

from go2_stride.mujoco.control import step_count

ARMS = ("base", "always", "after-motion", "after-motion-delay")


class StartupStopActor(torch.nn.Module):
    """Make the stop correction available after the first movement command."""

    def __init__(self, policy, period, delay_s):
        super().__init__()
        self.policy = policy
        self.config = policy.config
        self.delay_steps = step_count(delay_s, period) if delay_s else 0
        self.ramp_steps = step_count(0.24, period)

    def initial_actor_state(self):
        return False, 0

    def actor_step(self, obs, state):
        armed, ticks_inside = state
        fraction = (obs[:3] / self.policy.scaled_limits).abs().amax().item()
        base_mean, _ = self.policy.base.actor_step(obs, None)
        if fraction >= self.policy.band:
            return base_mean, (True, 0)
        if not armed:
            return base_mean, state
        next_state = (True, ticks_inside + 1)
        progress = min(max((ticks_inside - self.delay_steps) / self.ramp_steps, 0), 1)
        if progress == 0:
            return base_mean, next_state
        modified, _ = self.policy.actor_step(obs, None)
        if progress == 1:
            return modified, next_state
        weight = progress * progress * (3 - 2 * progress)
        target = base_mean.tanh().lerp(modified.tanh(), weight)
        limit = 1 - torch.finfo(target.dtype).eps
        return target.clamp(-limit, limit).atanh(), next_state


def main(fixture, output, smoke=False, video=False):
    torch.set_num_threads(4)
    policy, control = load_bundle(fixture / "narrow.pt")
    assert policy.band == 0.04 and control.period_s == 0.02
    models = {
        "base": StopActor(policy.base, policy.standing, control, 0.0).eval(),
        "always": policy,
        "after-motion": StartupStopActor(policy, control.period_s, 0.0).eval(),
        "after-motion-delay": StartupStopActor(policy, control.period_s, 1.0).eval(),
    }
    assert tuple(models) == ARMS
    output.mkdir()
    with patch("go2_stride.mujoco.eval.FollowVideo", ReplayVideo):
        evaluate(
            models,
            control,
            output,
            smoke,
            extra_flat=extra_cases(smoke),
            record_routes=(
                {("base", "terrain-obstacles-55mm"), ("after-motion", "terrain-obstacles-55mm")}
                if video
                else ()
            ),
        )
    spec = {"band": policy.band, "ramp_s": 0.24, "delay_s": 1.0, "period_s": control.period_s}
    (output / "config.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.smoke, args.video)
