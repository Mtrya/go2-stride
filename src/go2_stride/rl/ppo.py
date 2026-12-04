"""Vectorized on-policy sampling and PPO updates for continuous actions."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch.distributions import Normal, kl_divergence

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE
from go2_stride.rl.lateral_mirror import reflect_joints, reflect_observations
from go2_stride.rl.policy import ActorCritic, PolicyConfig, squashed_entropy


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-5
    max_learning_rate: float = 1e-3
    target_kl: float = 0.01
    max_grad_norm: float = 1.0
    epochs: int = 4
    minibatch_size: int = 256
    actor_learning_rate_multiplier: float = 1.0
    lateral_mirror_coef: float = 0.0

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.minibatch_size < 1:
            raise ValueError("PPO epochs and minibatch_size must be positive")
        if not 0 < self.min_learning_rate <= self.learning_rate <= self.max_learning_rate:
            raise ValueError("Initial PPO learning rate must be within the configured bounds")
        multiplier = self.actor_learning_rate_multiplier
        if not isfinite(multiplier) or multiplier <= 0:
            raise ValueError("Actor learning rate multiplier must be finite and positive")
        if not isfinite(self.lateral_mirror_coef) or self.lateral_mirror_coef < 0:
            raise ValueError("Lateral mirror coefficient must be finite and nonnegative")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if not 0 < self.clip_ratio < 1 or not self.target_kl > 0 or not self.max_grad_norm > 0:
            raise ValueError("Invalid PPO clip ratio, target KL, or gradient norm")


def generalized_advantage_estimate(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute advantages and return targets on time-major rollout tensors.

    A timeout bootstraps from its final observation. Both termination and timeout
    stop the recursion before it can include rewards from the next episode.
    """
    deltas = rewards + gamma * next_values.masked_fill(terminated, 0) - values
    continues = ~(terminated | truncated)
    advantages = torch.empty_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for step in range(rewards.shape[0] - 1, -1, -1):
        carry = deltas[step] + gamma * gae_lambda * carry.masked_fill(~continues[step], 0)
        advantages[step] = carry
    return advantages, advantages + values


@dataclass(frozen=True)
class PolicyStep:
    raw_action: torch.Tensor
    log_prob: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    value: torch.Tensor
    next_actor_state: torch.Tensor | None = None

    @property
    def action(self) -> torch.Tensor:
        return self.raw_action.tanh()


class RolloutBuffer:
    """Fixed-horizon storage, with one batch of parallel environments per step."""

    def __init__(
        self,
        steps: int,
        num_envs: int,
        policy: PolicyConfig,
        device: str | torch.device = "cpu",
    ) -> None:
        if steps < 1 or num_envs < 1:
            raise ValueError("Rollout steps and num_envs must be positive")
        self.steps = steps
        self.position = 0
        self.initial_actor_state: torch.Tensor | None = None
        shape = (steps, num_envs)
        self.actor_obs = torch.empty(*shape, policy.actor_obs_size, device=device)
        self.critic_obs = torch.empty(*shape, policy.critic_obs_size, device=device)
        self.raw_actions = torch.empty(*shape, policy.action_size, device=device)
        self.means = torch.empty_like(self.raw_actions)
        self.stds = torch.empty_like(self.raw_actions)
        self.log_probs = torch.empty(shape, device=device)
        self.values = torch.empty_like(self.log_probs)
        self.next_values = torch.empty_like(self.log_probs)
        self.rewards = torch.empty_like(self.log_probs)
        self.terminated = torch.empty(shape, dtype=torch.bool, device=device)
        self.truncated = torch.empty_like(self.terminated)

    @torch.no_grad()
    def add(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        sampled: PolicyStep,
        rewards: torch.Tensor,
        next_values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        """Record a transition, including pre-reset next values for truncated environments."""
        index = self.position
        self.actor_obs[index].copy_(actor_obs)
        self.critic_obs[index].copy_(critic_obs)
        self.raw_actions[index].copy_(sampled.raw_action)
        self.log_probs[index].copy_(sampled.log_prob)
        self.means[index].copy_(sampled.mean)
        self.stds[index].copy_(sampled.std)
        self.values[index].copy_(sampled.value)
        self.next_values[index].copy_(next_values)
        self.rewards[index].copy_(rewards)
        self.terminated[index].copy_(terminated)
        self.truncated[index].copy_(truncated)
        self.position += 1

    def clear(self) -> None:
        self.position = 0
        self.initial_actor_state = None


class PPO:
    def __init__(self, policy: ActorCritic, config: PPOConfig = PPOConfig()) -> None:
        if config.lateral_mirror_coef and (
            policy.config.actor_history != "none"
            or policy.config.actor_obs_size != OBSERVATION_SIZE
            or policy.config.action_size != ACTION_SIZE
        ):
            raise ValueError("Lateral mirror loss requires a stateless Go2 proprioceptive actor")
        self.policy = policy
        self.config = config
        groups = [{"params": policy.parameters()}]
        if config.actor_learning_rate_multiplier != 1.0:
            groups = [
                {"params": [policy.log_std, *policy.critic.parameters()]},
                {
                    "params": policy.actor.parameters(),
                    "lr": config.learning_rate * config.actor_learning_rate_multiplier,
                },
            ]
        self.optimizer = torch.optim.Adam(groups, lr=config.learning_rate)

    @torch.no_grad()
    def sample(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actor_state: torch.Tensor | None = None,
    ) -> PolicyStep:
        distribution, next_actor_state = self.policy.distribution_step(actor_obs, actor_state)
        raw_action = distribution.sample()
        return PolicyStep(
            raw_action,
            distribution.log_prob(raw_action).sum(dim=-1),
            distribution.loc,
            distribution.scale,
            self.policy.value(critic_obs),
            next_actor_state,
        )

    def update(self, rollout: RolloutBuffer) -> dict[str, float]:
        if rollout.position != rollout.steps:
            raise ValueError("Fill the rollout buffer before updating PPO")
        config = self.config
        advantages, returns = generalized_advantage_estimate(
            rollout.rewards,
            rollout.values,
            rollout.next_values,
            rollout.terminated,
            rollout.truncated,
            config.gamma,
            config.gae_lambda,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        state = rollout.initial_actor_state
        done = rollout.terminated | rollout.truncated
        sequence_batch = state is not None
        if sequence_batch != (self.policy.config.actor_history != "none"):
            raise ValueError("Rollout actor state must match the policy history")

        def samples(tensor: torch.Tensor) -> torch.Tensor:
            return tensor if sequence_batch else tensor.flatten(0, 1)

        actor_obs = samples(rollout.actor_obs)
        critic_obs = samples(rollout.critic_obs)
        raw_actions = samples(rollout.raw_actions)
        old_log_probs = samples(rollout.log_probs)
        advantages = samples(advantages)
        returns = samples(returns)
        batch_size = advantages.shape[1] if sequence_batch else advantages.numel()
        minibatch_size = (
            max(1, config.minibatch_size // rollout.steps)
            if sequence_batch
            else config.minibatch_size
        )

        def distribution_for(indices: torch.Tensor | slice) -> Normal:
            if state is None:
                return self.policy.distribution(actor_obs[indices])
            return self.policy.sequence_distribution(
                actor_obs[:, indices], state[indices], done[:, indices]
            )

        totals = torch.zeros(3, device=actor_obs.device)
        if config.lateral_mirror_coef:
            mirror_totals = torch.zeros(2, device=actor_obs.device)
        sample_count = 0
        for _ in range(config.epochs):
            permutation = torch.randperm(batch_size, device=advantages.device)
            for indices in permutation.split(minibatch_size):
                batch = (slice(None), indices) if sequence_batch else indices
                distribution = distribution_for(indices)
                # The tanh Jacobian cancels in the ratio at a fixed sampled action.
                log_probs = distribution.log_prob(raw_actions[batch]).sum(dim=-1)
                ratio = (log_probs - old_log_probs[batch]).exp()
                clipped = ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
                advantage = advantages[batch]
                policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                value_loss = (self.policy.value(critic_obs[batch]) - returns[batch]).square()
                value_loss = value_loss.mean()
                entropy = squashed_entropy(distribution).mean()
                loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
                if config.lateral_mirror_coef:
                    observations = actor_obs[batch]
                    vx, vy, yaw = observations[:, :3].unbind(-1)
                    lateral = (vx == 0) & (vy != 0) & (yaw == 0)
                    target = reflect_joints(distribution.loc.detach().tanh())
                    reflected_actions = self.policy(reflect_observations(observations))
                    errors = (reflected_actions - target).square().mean(dim=-1)
                    error_sum = errors.masked_fill(~lateral, 0).sum()
                    lateral_count = lateral.sum()
                    mirror_mse = error_sum / lateral_count.clamp_min(1)
                    loss = loss + config.lateral_mirror_coef * mirror_mse
                    mirror_totals += torch.stack((error_sum.detach(), lateral_count))

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config.max_grad_norm)
                self.optimizer.step()

                totals += (
                    torch.stack((policy_loss, value_loss, entropy)).detach() * advantage.numel()
                )
                sample_count += advantage.numel()

        with torch.no_grad():
            old_distribution = Normal(
                samples(rollout.means), samples(rollout.stds), validate_args=False
            )
            new_distribution = distribution_for(slice(None))
            # A bijective tanh preserves the KL between the two action distributions.
            kl = kl_divergence(old_distribution, new_distribution).sum(dim=-1).mean().item()

        group = self.optimizer.param_groups[0]
        if kl > 2 * config.target_kl:
            group["lr"] = max(config.min_learning_rate, group["lr"] / 1.5)
        elif kl < config.target_kl / 2:
            group["lr"] = min(config.max_learning_rate, group["lr"] * 1.5)

        actor_learning_rate = group["lr"] * config.actor_learning_rate_multiplier
        for actor_group in self.optimizer.param_groups[1:]:
            actor_group["lr"] = actor_learning_rate

        # Sampling, value bootstraps and PPO ratios all use the same moments for a rollout.
        self.policy.update_observation_stats(rollout.actor_obs, rollout.critic_obs)
        policy_loss, value_loss, entropy = (totals / sample_count).tolist()
        metrics = {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "kl": kl,
            "learning_rate": group["lr"],
            "actor_learning_rate": actor_learning_rate,
        }
        if config.lateral_mirror_coef:
            error_sum, lateral_count = mirror_totals.tolist()
            metrics["lateral_mirror_mse"] = error_sum / max(lateral_count, 1)
        return metrics
