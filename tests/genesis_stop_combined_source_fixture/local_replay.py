"""Fit a standing branch and test continuous action mixing near zero command."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from collection import BATCH_SIZE, LEARNING_RATE, SEED, collect_pool, evaluate, load_actors
from stop_replay import LONG_STOP, MOTIONS, STOP

from go2_stride.interface import COMMAND_LIMITS
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.rl.policy import load_policy, policy_checkpoint, policy_from_checkpoint

FORMAT = "go2-continuous-stop-v1"
BANDS = {"base": 0.0, "narrow": 0.04, "wide": 0.08}
BASE_NAME = "anchor-32-4.pt"


class StopActor(torch.nn.Module):
    """Mix bounded joint actions while forwarding the original command."""

    def __init__(self, base, standing, control, band):
        super().__init__()
        self.base, self.standing = base, standing
        self.config = base.config
        self.band = band
        self.register_buffer(
            "scaled_limits",
            torch.tensor(
                [
                    bound * scale
                    for bound, scale in zip(
                        COMMAND_LIMITS, control.observation_scales.command, strict=True
                    )
                ]
            ),
        )

    def initial_actor_state(self):
        return None

    def actor_step(self, obs, state):
        base_mean, _ = self.base.actor_step(obs, state)
        normalized = (obs[..., :3] / self.scaled_limits).abs().amax(-1, keepdim=True)
        if not self.band or bool((normalized >= self.band).all()):
            return base_mean, None
        left = (1 - normalized / self.band).clamp(0, 1)
        weight = left.square() * (3 - 2 * left)
        stand_mean, _ = self.standing.actor_step(obs, state)
        target = base_mean.tanh().lerp(stand_mean.tanh(), weight)
        limit = 1 - torch.finfo(target.dtype).eps
        mean = target.clamp(-limit, limit).atanh()
        return torch.where(weight > 0, mean, base_mean), None


def fit_standing(base, control, batches, smoke):
    model = deepcopy(base).train()
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(SEED)
    report = []
    for step in range(1, len(batches) + 1):
        pool = batches[:step]
        ages = torch.cat([row[2] for row in pool])
        obs = torch.cat([row[0] for row in pool])
        target = torch.cat([row[1]["nominal"] for row in pool])
        active = (ages > 0).nonzero().flatten()
        early = ((ages > 0) & (ages <= 50)).nonzero().flatten()
        assert len(early) and (obs[active, :3] == 0).all()
        for _ in range(2 if smoke else 300):
            half = BATCH_SIZE // 2
            early_idx = early[torch.randint(len(early), (half,), generator=generator)]
            any_idx = active[torch.randint(len(active), (half,), generator=generator)]
            idx = torch.cat((early_idx, any_idx))
            loss = (model(obs[idx]) - target[idx]).square().mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            error = (model(obs[active]) - target[active]).square().mean(-1)
            report.append(
                {
                    "round": step,
                    "pool": len(active),
                    "target_rmse_rad": error.mean().sqrt().item() * control.action_scale_rad,
                }
            )
    return model.eval(), report


def save_bundle(path, model, control):
    torch.save(
        {
            "format": FORMAT,
            "band": model.band,
            "base": policy_checkpoint(model.base, control),
            "standing": policy_checkpoint(model.standing, control),
        },
        path,
    )


def load_bundle(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["format"] == FORMAT
    base, control = policy_from_checkpoint(payload["base"])
    standing, other = policy_from_checkpoint(payload["standing"])
    assert control == other and base.config == standing.config
    return StopActor(base, standing, control, payload["band"]).eval(), control


def extra_cases(smoke):
    cases = {"right-direct-long-stop": (MOTIONS["turn-right"], LONG_STOP)}
    axes = ("vx", "vy", "wz")
    for index, (label, limit) in enumerate(zip(axes, COMMAND_LIMITS, strict=True)):
        steps = []
        magnitudes = (-0.10, -0.06, -0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.10)
        for fraction in magnitudes:
            command = [0.0] * 3
            command[index] = fraction * limit
            steps.append(CommandSegment(0.40 if smoke else 2.0, *command))
        cases[f"near-zero-{label}"] = (STOP, *steps, LONG_STOP)
    if not smoke:
        for sign, label in ((1, "positive"), (-1, "negative")):
            cases[f"full-yaw-{label}"] = (
                STOP,
                CommandSegment(3, 0, 0, sign * COMMAND_LIMITS[2]),
                STOP,
            )
            cases[f"full-three-axis-{label}"] = (
                STOP,
                CommandSegment(1.2, sign * COMMAND_LIMITS[0], 0, 0),
                CommandSegment(3, *(sign * limit for limit in COMMAND_LIMITS)),
                STOP,
            )
    return cases


@torch.no_grad()
def verify_commands(models):
    out = {}
    for label, policy in models.items():
        base = policy.base
        limit = policy.scaled_limits
        obs = torch.zeros((1201, base.config.actor_obs_size))
        fractions = torch.linspace(-0.12, 0.12, len(obs))
        maximum_jump = []
        for axis in range(3):
            obs.zero_()
            obs[:, axis] = fractions * limit[axis]
            mean, _ = policy.actor_step(obs, None)
            baseline, _ = base.actor_step(obs, None)
            outside = (obs[:, axis] / limit[axis]).abs() >= policy.band
            assert torch.equal(mean[outside], baseline[outside])
            assert torch.isfinite(mean).all()
            eps = 1e-5
            for point in (-policy.band, 0.0, policy.band):
                boundary = obs[:2].clone()
                boundary[:, axis] = torch.tensor([point - eps, point + eps]) * limit[axis]
                around, _ = policy.actor_step(boundary, None)
                assert (around[0].tanh() - around[1].tanh()).abs().max() <= 0.002
            maximum_jump.append(mean.tanh().diff(dim=0).abs().max().item())
        out[label] = maximum_jump
    return out


def main(fixture, output, smoke):
    torch.set_num_threads(4)
    teacher, control = load_actors(fixture)
    base, base_control = load_policy(fixture / BASE_NAME)
    assert control == base_control
    assert base.config.actor_history == "none" and not base.config.forward_height_probes_m
    output.mkdir()
    batches = collect_pool(teacher, control, output, 2 if smoke else 4, smoke)
    standing, fit = fit_standing(base, control, batches, smoke)
    models = {}
    for label, band in BANDS.items():
        path = output / f"{label}.pt"
        model = StopActor(base, standing, control, band).eval()
        save_bundle(path, model, control)
        models[label], restored_control = load_bundle(path)
        assert control == restored_control
    checks = {"bands": BANDS, "fit": fit, "maximum_action_steps": verify_commands(models)}
    (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    evaluate(models, control, output, smoke, extra_flat=extra_cases(smoke))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.smoke)
