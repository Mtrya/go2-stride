"""Actor-critic networks and portable Go2 policy checkpoints."""

from dataclasses import asdict, dataclass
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

    def __post_init__(self) -> None:
        if min(self.actor_obs_size, self.critic_obs_size, self.action_size, *self.hidden_sizes) < 1:
            raise ValueError("Network dimensions must be positive")
        if not isfinite(self.initial_std) or self.initial_std <= 0:
            raise ValueError("initial_std must be finite and positive")


def _mlp(input_size: int, hidden_sizes: tuple[int, ...], output_size: int) -> nn.Sequential:
    layers = []
    for hidden_size in hidden_sizes:
        layers.extend((nn.Linear(input_size, hidden_size), nn.ELU()))
        input_size = hidden_size
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """The actor sees proprioception, and the critic can take privileged inputs."""

    def __init__(self, config: PolicyConfig = PolicyConfig()) -> None:
        super().__init__()
        self.config = config
        self.actor = _mlp(config.actor_obs_size, config.hidden_sizes, config.action_size)
        self.critic = _mlp(config.critic_obs_size, config.hidden_sizes, 1)
        self.log_std = nn.Parameter(torch.full((config.action_size,), log(config.initial_std)))

    def distribution(self, actor_obs: torch.Tensor) -> Normal:
        """Return the Gaussian before squashing to the joint-action bounds."""
        mean = self.actor(actor_obs)
        std = self.log_std.clamp(-8, 2).exp().expand_as(mean)
        return Normal(mean, std, validate_args=False)

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Deterministic bounded actions for deployment."""
        return self.actor(actor_obs).tanh()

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
