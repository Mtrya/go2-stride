"""Load ordinary policy checkpoints and command-conditioned action blends."""

import argparse
from dataclasses import replace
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
FORWARD_SPEED_BLEND_FORMAT = "forward-speed-blend-v1"


class ActionBlendPolicy(torch.nn.Module):
    """Combine two proprioceptive actors in bounded action space."""

    def __init__(
        self,
        base: ActorCritic,
        alternate: ActorCritic,
        command_scale: float,
        blend_range_m_s: tuple[float, float],
    ) -> None:
        super().__init__()
        for actor in (base, alternate):
            config = actor.config
            if (
                config.actor_history != "none"
                or config.forward_height_probes_m
                or config.actor_obs_size != OBSERVATION_SIZE
                or config.action_size != ACTION_SIZE
            ):
                raise ValueError("An action blend requires stateless proprioceptive Go2 actors")
        self.base = base
        self.alternate = alternate
        self.config = base.config
        self.command_scale = command_scale
        self.blend_range_m_s = blend_range_m_s

    def initial_actor_state(self) -> None:
        return None

    def actor_step(self, observation: torch.Tensor, state: None) -> tuple[torch.Tensor, None]:
        longitudinal_m_s = observation[0] / self.command_scale
        start, end = self.blend_range_m_s
        progress = ((longitudinal_m_s - start) / (end - start)).clamp(0.0, 1.0)
        weight = (progress.square() * (3.0 - 2.0 * progress)).item()
        if weight == 1.0:
            return self.alternate.actor_step(observation, state)
        base, _ = self.base.actor_step(observation, state)
        if weight == 0.0:
            return base, None
        alternate, _ = self.alternate.actor_step(observation, state)
        action = base.tanh().lerp(alternate.tanh(), weight)
        epsilon = torch.finfo(action.dtype).eps
        return action.clamp(-1.0 + epsilon, 1.0 - epsilon).atanh(), None


class ReverseBlendPolicy(ActionBlendPolicy):
    def __init__(self, base: ActorCritic, reverse: ActorCritic, command_scale: float) -> None:
        super().__init__(base, reverse, command_scale, (0.0, -0.30))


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


def _forward_speed_blend(
    base: ActorCritic, fast: ActorCritic, control: ControlConfig, fast_control: ControlConfig
) -> ActionBlendPolicy:
    fast_limit = fast_control.forward_speed_limit_m_s
    if (
        fast_limit <= control.forward_speed_limit_m_s
        or replace(control, forward_speed_limit_m_s=fast_limit) != fast_control
    ):
        raise ValueError(
            "The fast actor needs a higher forward limit and matching control settings"
        )
    return ActionBlendPolicy(base, fast, control.observation_scales.command[0], (0.35, 0.60)).eval()


def save_forward_speed_blend(path: Path, base_path: Path, fast_path: Path) -> None:
    base, control = load_policy(base_path)
    fast, fast_control = load_policy(fast_path)
    _forward_speed_blend(base, fast, control, fast_control)
    write_checkpoint(
        path,
        {
            "mujoco_policy_format": FORWARD_SPEED_BLEND_FORMAT,
            "base": policy_checkpoint(base, control),
            "fast": policy_checkpoint(fast, fast_control),
        },
    )


def load_mujoco_policy(path: str | Path) -> tuple[ActorCritic | ActionBlendPolicy, ControlConfig]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    kind = payload.get("mujoco_policy_format")
    if kind is None:
        return policy_from_checkpoint(payload)
    if kind == REVERSE_BLEND_FORMAT:
        base, control = policy_from_checkpoint(payload["base"])
        reverse, alternate = policy_from_checkpoint(payload["reverse"])
        return _reverse_blend(base, reverse, control, alternate), control
    if kind == FORWARD_SPEED_BLEND_FORMAT:
        base, control = policy_from_checkpoint(payload["base"])
        fast, fast_control = policy_from_checkpoint(payload["fast"])
        return _forward_speed_blend(base, fast, control, fast_control), fast_control
    raise ValueError(f"Unsupported MuJoCo policy format: {kind!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package a continuous Go2 action blend.")
    parser.add_argument("base", type=Path, help="Base actor checkpoint")
    parser.add_argument("alternate", type=Path, help="Reverse or fast actor checkpoint")
    parser.add_argument("output", type=Path, help="New MuJoCo checkpoint path")
    parser.add_argument("--forward-speed", action="store_true", help="Blend using forward speed")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new checkpoint path")
    save = save_forward_speed_blend if args.forward_speed else save_reverse_blend
    save(args.output, args.base, args.alternate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
