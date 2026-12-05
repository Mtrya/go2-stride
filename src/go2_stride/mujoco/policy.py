"""Load ordinary policy checkpoints or a fixed continuous reverse-action blend."""

import argparse
from pathlib import Path

import torch

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE, ControlConfig
from go2_stride.rl.policy import (
    ActorCritic,
    load_policy,
    policy_checkpoint,
    policy_from_checkpoint,
    write_checkpoint,
)

REVERSE_BLEND_FORMAT = "reverse-action-blend-v1"


class ReverseBlendPolicy(torch.nn.Module):
    """Combine two proprioceptive actors in bounded action space."""

    def __init__(self, base: ActorCritic, reverse: ActorCritic, command_scale: float) -> None:
        super().__init__()
        for actor in (base, reverse):
            config = actor.config
            if (
                config.actor_history != "none"
                or config.forward_height_probes_m
                or config.actor_obs_size != OBSERVATION_SIZE
                or config.action_size != ACTION_SIZE
            ):
                raise ValueError("A reverse blend requires stateless proprioceptive Go2 actors")
        self.base = base
        self.reverse = reverse
        self.config = base.config
        self.command_scale = command_scale

    def initial_actor_state(self) -> None:
        return None

    def actor_step(self, observation: torch.Tensor, state: None) -> tuple[torch.Tensor, None]:
        longitudinal_m_s = observation[0] / self.command_scale
        progress = (-longitudinal_m_s / 0.30).clamp(0.0, 1.0)
        weight = (progress.square() * (3.0 - 2.0 * progress)).item()
        if weight == 1.0:
            return self.reverse.actor_step(observation, state)
        base, _ = self.base.actor_step(observation, state)
        if weight == 0.0:
            return base, None
        reverse, _ = self.reverse.actor_step(observation, state)
        action = base.tanh().lerp(reverse.tanh(), weight)
        epsilon = torch.finfo(action.dtype).eps
        return action.clamp(-1.0 + epsilon, 1.0 - epsilon).atanh(), None


def _reverse_blend(
    base: ActorCritic, reverse: ActorCritic, control: ControlConfig, alternate: ControlConfig
) -> ReverseBlendPolicy:
    if control != alternate:
        raise ValueError("Reverse blend checkpoints must use the same Go2 control configuration")
    return ReverseBlendPolicy(base, reverse, control.observation_scales.command[0]).eval()


def save_reverse_blend(path: Path, base_path: Path, reverse_path: Path) -> None:
    base, control = load_policy(base_path)
    reverse, alternate = load_policy(reverse_path)
    _reverse_blend(base, reverse, control, alternate)
    write_checkpoint(
        path,
        {
            "mujoco_policy_format": REVERSE_BLEND_FORMAT,
            "base": policy_checkpoint(base, control),
            "reverse": policy_checkpoint(reverse, alternate),
        },
    )


def load_mujoco_policy(path: str | Path) -> tuple[ActorCritic | ReverseBlendPolicy, ControlConfig]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    kind = payload.get("mujoco_policy_format")
    if kind is None:
        return policy_from_checkpoint(payload)
    if kind != REVERSE_BLEND_FORMAT:
        raise ValueError(f"Unsupported MuJoCo policy format: {kind!r}")
    base, control = policy_from_checkpoint(payload["base"])
    reverse, alternate = policy_from_checkpoint(payload["reverse"])
    return _reverse_blend(base, reverse, control, alternate), control


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package a fixed Go2 reverse-action blend.")
    parser.add_argument("base", type=Path, help="Base actor checkpoint")
    parser.add_argument("reverse", type=Path, help="Reverse actor checkpoint")
    parser.add_argument("output", type=Path, help="New MuJoCo checkpoint path")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new checkpoint path")
    save_reverse_blend(args.output, args.base, args.reverse)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
