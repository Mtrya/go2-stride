"""Actor-critic networks and portable Go2 policy checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import isfinite, log
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE, ControlConfig
from go2_stride.perception import height_grid_shape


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
    normalize_observations: bool = False
    forward_height_contrast_scale: float = 1.0
    forward_height_encoder_sizes: tuple[int, ...] = ()
    forward_height_encoder: str = "mlp"

    def __post_init__(self) -> None:
        if min(self.actor_obs_size, self.critic_obs_size, self.action_size) < 1:
            raise ValueError("Network dimensions must be positive")
        hidden_sizes = tuple(self.hidden_sizes)
        if any(type(width) is not int or width < 1 for width in hidden_sizes):
            raise ValueError("Hidden layer widths must be positive integers")
        object.__setattr__(self, "hidden_sizes", hidden_sizes)
        if type(self.normalize_observations) is not bool:
            raise ValueError("normalize_observations must be a boolean")
        if not isfinite(self.initial_std) or self.initial_std <= 0:
            raise ValueError("initial_std must be finite and positive")
        probes = tuple(tuple(probe) for probe in self.forward_height_probes_m)
        scale = self.forward_height_contrast_scale
        if not isfinite(scale) or scale <= 0:
            raise ValueError("Forward height contrast scale must be finite and positive")
        if scale != 1.0 and len(probes) < 2:
            raise ValueError("Forward height contrast requires at least two probes")
        if probes:
            if self.proprioceptive_size not in (OBSERVATION_SIZE, OBSERVATION_SIZE + 1):
                raise ValueError("The actor input must have one height per forward probe")
            if any(len(probe) != 2 or not all(map(isfinite, probe)) for probe in probes):
                raise ValueError("Height probes must have finite forward and left offsets")
        object.__setattr__(self, "forward_height_probes_m", probes)
        encoder_sizes = tuple(self.forward_height_encoder_sizes)
        if any(type(width) is not int or width < 1 for width in encoder_sizes):
            raise ValueError("Forward height encoder layer widths must be positive integers")
        if encoder_sizes and (not probes or self.actor_history not in ("none", "gru")):
            raise ValueError("The forward height encoder requires probes and an MLP or GRU actor")
        if self.forward_height_encoder not in ("mlp", "cnn"):
            raise ValueError("The forward height encoder must be mlp or cnn")
        if self.forward_height_encoder == "cnn":
            if len(encoder_sizes) < 2:
                raise ValueError("The CNN needs convolution channels and an output feature width")
            height_grid_shape(probes)
        object.__setattr__(self, "forward_height_encoder_sizes", encoder_sizes)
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
        if self.actor_history in ("gru", "ssm") and self.history_size > 0:
            return
        raise ValueError(
            "Use no history, a window of at least two frames, or a positive GRU/SSM width"
        )

    @property
    def proprioceptive_size(self) -> int:
        return self.actor_obs_size - len(self.forward_height_probes_m)


def _mlp(input_size: int, hidden_sizes: tuple[int, ...], output_size: int) -> nn.Sequential:
    layers = []
    for hidden_size in hidden_sizes:
        layers.extend((nn.Linear(input_size, hidden_size), nn.ELU()))
        input_size = hidden_size
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


def _encode_forward_height(
    observations: torch.Tensor, proprioceptive_size: int, height_encoder: nn.Module
) -> torch.Tensor:
    proprioception = observations[..., :proprioceptive_size]
    height_features = height_encoder(observations[..., proprioceptive_size:])
    return torch.cat((proprioception, height_features), dim=-1)


class HeightGridEncoder(nn.Module):
    """Extract local terrain features and retain their position relative to the body."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.grid_shape = height_grid_shape(config.forward_height_probes_m)
        *channels, self.output_size = config.forward_height_encoder_sizes
        layers = []
        in_channels = 1
        for out_channels in channels:
            layers.extend((nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ELU()))
            in_channels = out_channels
        rows, columns = self.grid_shape
        self.network = nn.Sequential(
            *layers,
            nn.AvgPool2d(2, ceil_mode=True),
            nn.Flatten(),
            nn.Linear(in_channels * ((rows + 1) // 2) * ((columns + 1) // 2), self.output_size),
        )

    def forward(self, heights: torch.Tensor) -> torch.Tensor:
        features = self.network(heights.reshape(-1, 1, *self.grid_shape))
        return features.reshape(*heights.shape[:-1], self.output_size)


def _forward_height_encoder(config: PolicyConfig) -> nn.Module:
    if config.forward_height_encoder == "cnn":
        return HeightGridEncoder(config)
    sizes = config.forward_height_encoder_sizes
    return _mlp(len(config.forward_height_probes_m), sizes[:-1], sizes[-1])


class RunningMeanStd(nn.Module):
    """Merge per-feature moments from whole batches of collected observations."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("variance", torch.ones(width))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return (observations - self.mean) * self.variance.clamp_min(1e-4).rsqrt()

    @torch.no_grad()
    def update(self, observations: torch.Tensor) -> None:
        if not self.training:
            return
        batch = observations.reshape(-1, self.mean.numel())
        batch_count = batch.shape[0]
        if not batch_count:
            return
        variance, mean = torch.var_mean(batch, dim=0, correction=0)
        new_count = self.count + batch_count
        fraction = batch_count / new_count.to(self.mean.dtype)
        delta = mean - self.mean
        self.variance.lerp_(variance, fraction)
        self.variance.add_(delta.square() * fraction * (1 - fraction))
        self.mean.add_(delta * fraction)
        self.count.copy_(new_count)


class ForwardProbeActor(nn.Module):
    """Encode the height probes before combining them with the proprioceptive frame."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.proprioceptive_size = config.proprioceptive_size
        sizes = config.forward_height_encoder_sizes
        self.height_encoder = _forward_height_encoder(config)
        self.network = _mlp(
            self.proprioceptive_size + sizes[-1], config.hidden_sizes, config.action_size
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(
            _encode_forward_height(observations, self.proprioceptive_size, self.height_encoder)
        )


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
        self,
        observation: torch.Tensor,
        state: torch.Tensor,
        normalizer: RunningMeanStd | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        window = torch.cat((state, observation.unsqueeze(-2)), dim=-2)
        network_input = window if normalizer is None else normalizer(window)
        return self.network(network_input.flatten(-2)), window[..., 1:, :]


class RecurrentActor(nn.Module):
    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.state_shape = (config.history_size,)
        self.proprioceptive_size = config.proprioceptive_size
        sizes = config.forward_height_encoder_sizes
        input_size = config.actor_obs_size
        self.height_encoder = None
        if sizes:
            self.height_encoder = _forward_height_encoder(config)
            input_size = self.proprioceptive_size + sizes[-1]
        self.cell = nn.GRUCell(input_size, config.history_size)
        self.network = _mlp(config.history_size, (96,), config.action_size)

    def forward(
        self, observation: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.height_encoder is not None:
            observation = _encode_forward_height(
                observation, self.proprioceptive_size, self.height_encoder
            )
        state = self.cell(observation, state)
        return self.network(state), state


class DiagonalStateActor(nn.Module):
    """Keep a fixed-size state with input-dependent discretization at each tick."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        width = config.history_size
        self.state_shape = (width,)
        self.input = nn.Linear(config.actor_obs_size, 3 * width)
        self.log_rates = nn.Parameter(torch.linspace(log(0.015), log(0.45), width))
        self.network = _mlp(2 * width, (192,), config.action_size)

    def forward(
        self, observation: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        proposal, step_size, gate = self.input(observation).chunk(3, dim=-1)
        proposal = proposal.tanh()
        # Integrate a stable diagonal system toward the input-conditioned
        # equilibrium over a positive step. expm1 keeps small updates accurate.
        update = -torch.expm1(-softplus(self.log_rates) * softplus(step_size))
        state = torch.lerp(state, proposal, update)
        readout = torch.cat((proposal, gate.sigmoid() * state), dim=-1)
        return self.network(readout), state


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
        forward_height_contrast_scale=1.0,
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
    if config.normalize_observations:
        actor_columns = slice(0, old_obs_size)
        for target_stats, source_stats in (
            (target.actor_normalizer, source.actor_normalizer),
            (target.critic_normalizer, source.critic_normalizer),
        ):
            target_stats.count.copy_(source_stats.count)
            target_stats.mean[actor_columns].copy_(source_stats.mean[actor_columns])
            target_stats.variance[actor_columns].copy_(source_stats.variance[actor_columns])
        target.critic_normalizer.mean[config.actor_obs_size :].copy_(
            source.critic_normalizer.mean[old_obs_size:]
        )
        target.critic_normalizer.variance[config.actor_obs_size :].copy_(
            source.critic_normalizer.variance[old_obs_size:]
        )


def forward_grid_config(
    config: PolicyConfig, probes: tuple[tuple[float, float], ...]
) -> PolicyConfig:
    """Return ``config`` with a different forward-height probe grid."""
    if (
        config.actor_history != "none"
        or config.forward_height_encoder != "mlp"
        or not config.forward_height_encoder_sizes
    ):
        raise ValueError("Re-gridding requires an MLP actor with a forward-height encoder")
    count = len(probes)
    return replace(
        config,
        actor_obs_size=config.proprioceptive_size + count,
        critic_obs_size=config.critic_obs_size - len(config.forward_height_probes_m) + count,
        forward_height_probes_m=tuple(tuple(probe) for probe in probes),
    )


def _probe_interpolation_matrix(
    probes: tuple[tuple[float, float], ...],
    source_probes: tuple[tuple[float, float], ...],
) -> torch.Tensor:
    """Bilinear weights reconstructing each source probe from the new grid."""
    new_xs = sorted({x for x, _ in probes})
    new_ys = sorted({y for _, y in probes})
    index = {probe: column for column, probe in enumerate(probes)}
    matrix = torch.zeros(len(source_probes), len(probes), dtype=torch.float64)
    for row, (px, py) in enumerate(source_probes):
        brackets = []
        for values, position in ((new_xs, px), (new_ys, py)):
            lower = max((value for value in values if value <= position), default=None)
            upper = min((value for value in values if value >= position), default=None)
            if lower is None or upper is None:
                raise ValueError(
                    "Forward-grid initialization requires the new grid to enclose the source probes"
                )
            brackets.append((lower, upper))
        (x_lower, x_upper), (y_lower, y_upper) = brackets
        x_fraction = 0.0 if x_upper == x_lower else (px - x_lower) / (x_upper - x_lower)
        y_fraction = 0.0 if y_upper == y_lower else (py - y_lower) / (y_upper - y_lower)
        for x, x_weight in ((x_lower, 1 - x_fraction), (x_upper, x_fraction)):
            for y, y_weight in ((y_lower, 1 - y_fraction), (y_upper, y_fraction)):
                weight = x_weight * y_weight
                if not weight:
                    continue
                if (x, y) not in index:
                    raise ValueError(
                        "Forward-grid initialization requires a full grid around each source probe"
                    )
                matrix[row, index[(x, y)]] += weight
    return matrix


@torch.no_grad()
def initialize_forward_grid(target: ActorCritic, source: ActorCritic) -> None:
    """Re-grid a probe encoder by interpolating the source grid from the new probes.

    The new encoder first layer applies the source first layer to a bilinear
    reconstruction of the old probe heights, so the initialized policy matches the
    source on height fields the interpolation reproduces exactly. The affine change
    of the probe normalization is absorbed into the first-layer weights and biases:
    the new probe statistics start at zero mean and unit variance. Probes outside
    the source coverage start with zero input columns, so the extended coverage is
    first ignored. The actor network, encoder trunk, critic trunk and log_std keep
    their source weights.
    """
    config = target.config
    if source.config != forward_grid_config(config, source.config.forward_height_probes_m):
        raise ValueError("Forward-grid initialization requires a matching probe-encoder policy")
    device = target.critic[0].weight.device
    dtype = target.critic[0].weight.dtype
    num_probes = len(config.forward_height_probes_m)
    old_num = len(source.config.forward_height_probes_m)
    proprio = config.proprioceptive_size

    interpolation = _probe_interpolation_matrix(
        config.forward_height_probes_m, source.config.forward_height_probes_m
    ).to(device=device, dtype=dtype)

    def source_probe_stats(stats) -> tuple[torch.Tensor, torch.Tensor]:
        if stats is None:
            return torch.zeros(old_num), torch.ones(old_num)
        mean = stats.mean[proprio : proprio + old_num].to(device=device, dtype=dtype)
        inverse_std = (stats.variance[proprio : proprio + old_num].clamp_min(1e-4).rsqrt()).to(
            device=device, dtype=dtype
        )
        return mean, inverse_std

    # Each source probe column reads (height - mean) / std of that source probe,
    # using the statistics of the normalizer that fed the consuming network.
    encoder_mean, encoder_inverse_std = source_probe_stats(source.actor_normalizer)
    encoder_scaled = interpolation * encoder_inverse_std.unsqueeze(-1)

    new_encoder_input = target.actor.height_encoder[0]
    old_encoder_input = source.actor.height_encoder[0]
    old_encoder_weight = old_encoder_input.weight.to(device=device, dtype=dtype)
    new_encoder_input.weight.copy_(old_encoder_weight @ encoder_scaled)
    new_encoder_input.bias.copy_(
        old_encoder_input.bias.to(device=device, dtype=dtype)
        - old_encoder_weight @ (encoder_mean * encoder_inverse_std)
    )
    target.actor.height_encoder[1:].load_state_dict(source.actor.height_encoder[1:].state_dict())
    target.actor.network.load_state_dict(source.actor.network.state_dict())

    # The critic sees the raw probe block between the proprioceptive frame and its
    # privileged channels, so its input columns are re-gridded with its own mapping.
    critic_mean, critic_inverse_std = source_probe_stats(source.critic_normalizer)
    critic_scaled = interpolation * critic_inverse_std.unsqueeze(-1)
    new_critic_input = target.critic[0]
    old_critic_input = source.critic[0]
    old_critic_weight = old_critic_input.weight[:, proprio : proprio + old_num].to(
        device=device, dtype=dtype
    )
    new_critic_input.weight[:, :proprio].copy_(old_critic_input.weight[:, :proprio])
    new_critic_input.weight[:, proprio : proprio + num_probes].copy_(
        old_critic_weight @ critic_scaled
    )
    new_critic_input.weight[:, proprio + num_probes :].copy_(
        old_critic_input.weight[:, proprio + old_num :]
    )
    new_critic_input.bias.copy_(
        old_critic_input.bias.to(device=device, dtype=dtype)
        - old_critic_weight @ (critic_mean * critic_inverse_std)
    )
    target.critic[1:].load_state_dict(source.critic[1:].state_dict())
    target.log_std.copy_(source.log_std)

    if config.normalize_observations:
        for target_stats, source_stats in (
            (target.actor_normalizer, source.actor_normalizer),
            (target.critic_normalizer, source.critic_normalizer),
        ):
            target_stats.count.copy_(source_stats.count)
            target_stats.mean[:proprio].copy_(source_stats.mean[:proprio])
            target_stats.variance[:proprio].copy_(source_stats.variance[:proprio])
            target_stats.mean[proprio : proprio + num_probes].zero_()
            target_stats.variance[proprio : proprio + num_probes].fill_(1.0)
            target_stats.mean[proprio + num_probes :].copy_(source_stats.mean[proprio + old_num :])
            target_stats.variance[proprio + num_probes :].copy_(
                source_stats.variance[proprio + old_num :]
            )


class ActorCritic(nn.Module):
    """The actor sees proprioception, and the critic can take privileged inputs."""

    def __init__(self, config: PolicyConfig = PolicyConfig()) -> None:
        super().__init__()
        self.config = config
        if config.actor_history == "window":
            self.actor = WindowActor(config)
        elif config.actor_history == "gru":
            self.actor = RecurrentActor(config)
        elif config.actor_history == "ssm":
            self.actor = DiagonalStateActor(config)
        elif config.forward_height_encoder_sizes:
            self.actor = ForwardProbeActor(config)
        else:
            self.actor = _mlp(config.actor_obs_size, config.hidden_sizes, config.action_size)
        self.critic = _mlp(config.critic_obs_size, config.hidden_sizes, 1)
        self.log_std = nn.Parameter(torch.full((config.action_size,), log(config.initial_std)))
        self.actor_normalizer = (
            RunningMeanStd(config.actor_obs_size) if config.normalize_observations else None
        )
        self.critic_normalizer = (
            RunningMeanStd(config.critic_obs_size) if config.normalize_observations else None
        )

    def update_observation_stats(
        self, actor_obs: torch.Tensor, critic_obs: torch.Tensor, *, freeze_actor: bool = False
    ) -> None:
        if self.actor_normalizer is not None and not freeze_actor:
            self.actor_normalizer.update(actor_obs)
        if self.critic_normalizer is not None:
            self.critic_normalizer.update(critic_obs)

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
        if self.config.actor_history != "none" and state is None:
            raise ValueError("Initialize the actor state before evaluating a history policy")
        if self.config.actor_history == "window":
            return self.actor(actor_obs, state, self.actor_normalizer)
        if self.actor_normalizer is not None:
            actor_obs = self.actor_normalizer(actor_obs)
        if self.config.actor_history == "none":
            return self.actor(actor_obs), None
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
        if self.critic_normalizer is not None:
            critic_obs = self.critic_normalizer(critic_obs)
        return self.critic(critic_obs).squeeze(-1)


def squashed_entropy(distribution: Normal) -> torch.Tensor:
    """Estimate the entropy after tanh using a reparameterized Jacobian sample."""
    sample = distribution.rsample()
    log_jacobian = 2 * (log(2) - sample - softplus(-2 * sample))
    return (distribution.entropy() + log_jacobian).sum(dim=-1)


def policy_checkpoint(policy: ActorCritic, control: ControlConfig) -> dict:
    return {
        "policy_config": asdict(policy.config),
        "control_config": asdict(control),
        "joint_names": control.joint_names,
        "command_limits": control.command_max,
        "state_dict": policy.state_dict(),
    }


def write_checkpoint(path: str | Path, payload: dict) -> None:
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        torch.save(payload, temporary)
        temporary.close()
        Path(temporary.name).replace(path)


def save_policy(path: str | Path, policy: ActorCritic, control: ControlConfig) -> None:
    """Write weights and the settings needed to reconstruct deployment behavior."""
    write_checkpoint(path, policy_checkpoint(policy, control))


def policy_from_checkpoint(
    payload: dict, device: str | torch.device = "cpu"
) -> tuple[ActorCritic, ControlConfig]:
    if payload["joint_names"] != ControlConfig.joint_names:
        raise ValueError("Policy checkpoint uses a different Go2 joint order")
    control = ControlConfig(**payload["control_config"])
    if payload["command_limits"] != control.command_max:
        raise ValueError("Policy checkpoint uses different command bounds")
    policy = ActorCritic(PolicyConfig(**payload["policy_config"])).to(device)
    policy.load_state_dict(payload["state_dict"])
    return policy.eval(), control


def load_policy(
    path: str | Path | BinaryIO, device: str | torch.device = "cpu"
) -> tuple[ActorCritic, ControlConfig]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if "mujoco_policy_format" in payload:
        raise ValueError("A MuJoCo policy bundle cannot initialize a Genesis actor-critic")
    return policy_from_checkpoint(payload, device)
