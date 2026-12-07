import numpy as np
import pytest
import torch

from go2_stride.interface import ControlConfig
from go2_stride.mujoco.control import MuJoCoPolicy
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.rl.policy import (
    ActorCritic,
    PolicyConfig,
    initialize_window_from_mlp,
    initialize_window_with_forward_height,
    load_policy,
    save_policy,
)
from go2_stride.rl.ppo import PPO, PPOConfig, RolloutBuffer


def test_forward_height_initialization_preserves_window_and_critic_functions() -> None:
    torch.manual_seed(37)
    source = ActorCritic(PolicyConfig(critic_obs_size=60, actor_history="window", history_size=6))
    target = ActorCritic(
        PolicyConfig(
            actor_obs_size=47,
            critic_obs_size=62,
            actor_history="window",
            history_size=6,
            forward_height_probes_m=((0.25, 0.0), (0.70, 0.0)),
        )
    )
    initialize_window_with_forward_height(target, source)
    frames = torch.randn(3, 6, 45)
    augmented = torch.cat((frames, torch.randn(3, 6, 2)), dim=-1)
    privileged = torch.randn(3, 15)
    source_mean, _ = source.actor_step(frames[:, -1], frames[:, :-1])
    target_mean, _ = target.actor_step(augmented[:, -1], augmented[:, :-1])
    torch.testing.assert_close(source_mean, target_mean)
    source_values = source.value(torch.cat((frames[:, -1], privileged), dim=-1))
    target_values = target.value(torch.cat((augmented[:, -1], privileged), dim=-1))
    torch.testing.assert_close(source_values, target_values)
    torch.testing.assert_close(source.log_std, target.log_std)

    (target_mean.sum() + target_values.sum()).backward()
    grads = target.actor.network[0].weight.grad.unflatten(1, (6, 47))
    assert torch.count_nonzero(grads[..., 45:]) > 0
    assert torch.count_nonzero(target.critic[0].weight.grad[:, 45:47]) > 0


def test_window_initialized_from_mlp_preserves_actions_and_can_learn_history(tmp_path) -> None:
    torch.manual_seed(21)
    source = ActorCritic()
    target = ActorCritic(
        PolicyConfig(actor_history="window", history_size=6, window_hidden_sizes=(128, 128))
    )
    initialize_window_from_mlp(target.actor, source.actor)
    state = torch.randn(2, 5, source.config.actor_obs_size)
    observation = torch.randn(2, source.config.actor_obs_size)
    mean, updated = target.actor_step(observation, state)
    torch.testing.assert_close(mean, source.actor(observation))
    torch.testing.assert_close(updated[:, -1], observation)

    mean.sum().backward()
    layer = target.actor.network[0]
    assert torch.count_nonzero(layer.weight.grad[:, : -source.config.actor_obs_size]) > 0

    path = tmp_path / "window.pt"
    save_policy(path, target, ControlConfig())
    loaded, _ = load_policy(path)
    assert loaded.config == target.config
    torch.testing.assert_close(loaded.actor_step(observation, state)[0], mean)


@pytest.mark.parametrize(("history", "size"), [("window", 8), ("gru", 56), ("ssm", 96)])
def test_sequence_matches_streaming_with_episode_resets_and_live_checkpoint(
    tmp_path, history, size
) -> None:
    torch.manual_seed(9)
    config = PolicyConfig(actor_history=history, history_size=size)
    policy = ActorCritic(config)
    observations = torch.randn(7, 2, config.actor_obs_size)
    done = torch.zeros(7, 2, dtype=torch.bool)
    done[2, 0] = True
    done[4, 1] = True
    ppo = PPO(policy, PPOConfig(epochs=1, minibatch_size=7))
    rollout = RolloutBuffer(7, 2, config)
    initial_state = policy.initial_actor_state((2,))
    state = initial_state
    rollout.initial_actor_state = initial_state
    with torch.no_grad():
        for observation, reset in zip(observations, done, strict=True):
            sample = ppo.sample(observation, observation, state)
            state = policy.reset_actor_state(sample.next_actor_state, reset)
            rollout.add(
                observation,
                observation,
                sample,
                torch.ones(2),
                policy.value(observation),
                reset,
                torch.zeros_like(reset),
            )
        sequence = policy.sequence_distribution(observations, initial_state, done)
        torch.testing.assert_close(sequence.loc, rollout.means)
        torch.testing.assert_close(sequence.loc[3, 0], policy.distribution(observations[3, 0]).loc)
        torch.testing.assert_close(sequence.loc[5, 1], policy.distribution(observations[5, 1]).loc)

    actor_weight_before = next(policy.actor.parameters()).detach().clone()
    metrics = ppo.update(rollout)
    assert not torch.equal(actor_weight_before, next(policy.actor.parameters()))
    assert np.isfinite(list(metrics.values())).all()

    path = tmp_path / "stateful.pt"
    save_policy(path, policy, ControlConfig())
    loaded, control = load_policy(path)
    driver = MuJoCoPolicy(Go2MuJoCoSim(), loaded, control)
    command = np.array((0.4, 0.1, -0.15))
    first_episode = [driver.step(command).base_pos_m.copy() for _ in range(10)]
    driver.reset()
    second_episode = [driver.step(command).base_pos_m.copy() for _ in range(10)]
    np.testing.assert_array_equal(first_episode, second_episode)
