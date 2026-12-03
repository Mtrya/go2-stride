"""Actor-critic networks and portable Go2 policy checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import isfinite, log
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus

from go2_stride.interface import ACTION_SIZE, COMMAND_LIMITS, OBSERVATION_SIZE, ControlConfig


@dataclass(frozen=True)
class PolicyConfig:
    actor_obs_size: int = OBSERVATION_SIZE
    critic_obs_size: int = OBSERVATION_SIZE
    action_size: int = ACTION_SIZE
    hidden_sizes: tuple[int, ...] = (128, 128)
    initial_std: float = 0.5
    actor_history: str = "none"
    history_size: int = 0
    forward_height_probes_m: tuple[tuple[float, float], ...] = ()
    window_hidden_sizes: tuple[int, ...] = (52, 96)

    def __post_init__(self) -> None:
        if min(self.actor_obs_size, self.critic_obs_size, self.action_size, *self.hidden_sizes) < 1:
            raise ValueError("Network dimensions must be positive")
        if not isfinite(self.initial_std) or self.initial_std <= 0:
            raise ValueError("initial_std must be finite and positive")
        probes = tuple(tuple(probe) for probe in self.forward_height_probes_m)
        if probes:
            if self.actor_obs_size != OBSERVATION_SIZE + len(probes):
                raise ValueError("The actor input must have one height per forward probe")
            if any(
                len(probe) != 2 or not all(map(isfinite, probe)) or probe[0] <= 0
                for probe in probes
            ):
                raise ValueError(
                    "Height probes must have finite forward and left offsets with x > 0"
                )
        object.__setattr__(self, "forward_height_probes_m", probes)
        window_hidden_sizes = tuple(self.window_hidden_sizes)
        if not window_hidden_sizes or any(
            type(width) is not int or width < 1 for width in window_hidden_sizes
        ):
            raise ValueError("Window layer widths must be positive integers")
        object.__setattr__(self, "window_hidden_sizes", window_hidden_sizes)
        if type(self.history_size) is not int:
            raise ValueError("Actor history size must be an integer")
        if self.actor_history == "none" and self.history_size == 0:
            return
        if self.actor_history == "window" and self.history_size > 1:
            return
        if self.actor_history == "gru" and self.history_size > 0:
            return
        raise ValueError("Use no history, a window of at least two frames, or a positive GRU width")


def _mlp(input_size: int, hidden_sizes: tuple[int, ...], output_size: int) -> nn.Sequential:
    layers = []
    for hidden_size in hidden_sizes:
        layers.extend((nn.Linear(input_size, hidden_size), nn.ELU()))
        input_size = hidden_size
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


class WindowActor(nn.Module):
    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.state_shape = (config.history_size - 1, config.actor_obs_size)
        self.network = _mlp(
            config.history_size * config.actor_obs_size,
            config.window_hidden_sizes,
            config.action_size,
        )

    def forward(
        self, observation: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        window = torch.cat((state, observation.unsqueeze(-2)), dim=-2)
        return self.network(window.flatten(-2)), window[..., 1:, :]


class RecurrentActor(nn.Module):
    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.state_shape = (config.history_size,)
        self.cell = nn.GRUCell(config.actor_obs_size, config.history_size)
        self.network = _mlp(config.history_size, (96,), config.action_size)

    def forward(
        self, observation: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.cell(observation, state)
        return self.network(state), state


@torch.no_grad()
def initialize_window_from_mlp(target: WindowActor, source: nn.Sequential) -> None:
    """Copy the MLP and zero the columns for all frames before the current frame."""
    target_input = target.network[0]
    source_input = source[0]
    target_input.weight.zero_()
    target_input.weight[:, -source_input.in_features :].copy_(source_input.weight)
    target_input.bias.copy_(source_input.bias)
    for target_layer, source_layer in zip(target.network[1:], source[1:], strict=True):
        target_layer.load_state_dict(source_layer.state_dict())


def proprioceptive_window_config(config: PolicyConfig) -> PolicyConfig:
    """Return the matching checkpoint configuration without forward probes."""
    num_probes = len(config.forward_height_probes_m)
    if not num_probes or config.actor_history != "window":
        raise ValueError("Expected a window with forward-height observations")
    return replace(
        config,
        actor_obs_size=config.actor_obs_size - num_probes,
        critic_obs_size=config.critic_obs_size - num_probes,
        forward_height_probes_m=(),
    )


@torch.no_grad()
def initialize_window_with_forward_height(target: ActorCritic, source: ActorCritic) -> None:
    """Keep the source actor and critic functions with their new probe weights at zero."""
    config = target.config
    if source.config != proprioceptive_window_config(config):
        raise ValueError("Forward-height initialization requires a matching proprioceptive window")

    target_actor = target.actor.network
    source_actor = source.actor.network
    target_frames = target_actor[0].weight.unflatten(
        1, (config.history_size, config.actor_obs_size)
    )
    source_frames = source_actor[0].weight.unflatten(
        1, (config.history_size, source.config.actor_obs_size)
    )
    target_frames.zero_()
    target_frames[..., : source.config.actor_obs_size].copy_(source_frames)
    target_actor[0].bias.copy_(source_actor[0].bias)
    target_actor[1:].load_state_dict(source_actor[1:].state_dict())

    # The critic receives the actor frame, followed by its privileged channels.
    target_critic = target.critic[0]
    source_critic = source.critic[0]
    old_obs_size = source.config.actor_obs_size
    target_critic.weight.zero_()
    target_critic.weight[:, :old_obs_size].copy_(source_critic.weight[:, :old_obs_size])
    target_critic.weight[:, config.actor_obs_size :].copy_(source_critic.weight[:, old_obs_size:])
    target_critic.bias.copy_(source_critic.bias)
    target.critic[1:].load_state_dict(source.critic[1:].state_dict())
    target.log_std.copy_(source.log_std)


class ActorCritic(nn.Module):
    """The actor sees proprioception, and the critic can take privileged inputs."""

    def __init__(self, config: PolicyConfig = PolicyConfig()) -> None:
        super().__init__()
        self.config = config
        if config.actor_history == "window":
            self.actor = WindowActor(config)
        elif config.actor_history == "gru":
            self.actor = RecurrentActor(config)
        else:
            self.actor = _mlp(config.actor_obs_size, config.hidden_sizes, config.action_size)
        self.critic = _mlp(config.critic_obs_size, config.hidden_sizes, 1)
        self.log_std = nn.Parameter(torch.full((config.action_size,), log(config.initial_std)))

    def initial_actor_state(self, batch_shape: tuple[int, ...] = ()) -> torch.Tensor | None:
        if self.config.actor_history == "none":
            return None
        return self.log_std.new_zeros((*batch_shape, *self.actor.state_shape))

    @staticmethod
    def reset_actor_state(state: torch.Tensor | None, done: torch.Tensor) -> torch.Tensor | None:
        if state is None:
            return None
        batch_mask = done.reshape((*done.shape, *(1,) * (state.ndim - done.ndim)))
        return state.masked_fill(batch_mask, 0)

    def actor_step(
        self, actor_obs: torch.Tensor, state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.config.actor_history == "none":
            return self.actor(actor_obs), None
        if state is None:
            raise ValueError("Initialize the actor state before evaluating a history policy")
        return self.actor(actor_obs, state)

    def _distribution(self, mean: torch.Tensor) -> Normal:
        std = self.log_std.clamp(-8, 2).exp().expand_as(mean)
        return Normal(mean, std, validate_args=False)

    def distribution(self, actor_obs: torch.Tensor) -> Normal:
        """Return the Gaussian for one frame from the initial actor state."""
        mean, _ = self.actor_step(actor_obs, self.initial_actor_state(actor_obs.shape[:-1]))
        return self._distribution(mean)

    def distribution_step(
        self, actor_obs: torch.Tensor, state: torch.Tensor | None
    ) -> tuple[Normal, torch.Tensor | None]:
        mean, state = self.actor_step(actor_obs, state)
        return self._distribution(mean), state

    def sequence_distribution(
        self, actor_obs: torch.Tensor, state: torch.Tensor, done: torch.Tensor
    ) -> Normal:
        """Run time-major observations with the same update and reset as deployment."""
        means = []
        for frame, reset in zip(actor_obs, done, strict=True):
            mean, state = self.actor_step(frame, state)
            means.append(mean)
            state = self.reset_actor_state(state, reset)
        return self._distribution(torch.stack(means))

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Deterministic bounded actions from the initial actor state."""
        mean, _ = self.actor_step(actor_obs, self.initial_actor_state(actor_obs.shape[:-1]))
        return mean.tanh()

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)


def squashed_entropy(distribution: Normal) -> torch.Tensor:
    """Estimate the entropy after tanh using a reparameterized Jacobian sample."""
    sample = distribution.rsample()
    log_jacobian = 2 * (log(2) - sample - softplus(-2 * sample))
    return (distribution.entropy() + log_jacobian).sum(dim=-1)


def save_policy(path: str | Path, policy: ActorCritic, control: ControlConfig) -> None:
    """Write weights and the settings needed to reconstruct deployment behavior."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        torch.save(
            {
                "policy_config": asdict(policy.config),
                "control_config": asdict(control),
                "joint_names": control.joint_names,
                "command_limits": COMMAND_LIMITS,
                "state_dict": policy.state_dict(),
            },
            temporary,
        )
        temporary.close()
        Path(temporary.name).replace(path)


def load_policy(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[ActorCritic, ControlConfig]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload["joint_names"] != ControlConfig.joint_names:
        raise ValueError("Policy checkpoint uses a different Go2 joint order")
    if payload["command_limits"] != COMMAND_LIMITS:
        raise ValueError("Policy checkpoint uses different command bounds")
    policy = ActorCritic(PolicyConfig(**payload["policy_config"])).to(device)
    policy.load_state_dict(payload["state_dict"])
    return policy.eval(), ControlConfig(**payload["control_config"])
