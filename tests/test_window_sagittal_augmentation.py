"""Sagittal augmentation for the sliding-window actor (#594).

The window actor keeps its state in observation coordinates, so the reflection
can mirror every history frame directly. These tests pin down that mechanism and
make sure the no-augmentation path is untouched.
"""

import json

import numpy as np
import pytest
import torch

from go2_stride.interface import ControlConfig
from go2_stride.rl.policy import ActorCritic, PolicyConfig
from go2_stride.rl.ppo import PPO, PPOConfig, RolloutBuffer
from go2_stride.rl.symmetry import Go2SagittalReflection


def window_setup(seed: int = 19):
    torch.manual_seed(seed)
    config = PolicyConfig(actor_history="window", history_size=6, critic_obs_size=48)
    policy = ActorCritic(config)
    reflection = Go2SagittalReflection(ControlConfig(), policy.log_std)
    return config, policy, reflection


def test_window_state_reflection_mirrors_each_history_frame() -> None:
    _, policy, reflection = window_setup()
    state = torch.randn(3, policy.config.history_size - 1, policy.config.actor_obs_size)
    mirrored = reflection.actor(state)

    assert mirrored.shape == state.shape
    # Each history frame is reflected in observation coordinates.
    for env in range(state.shape[0]):
        for frame in range(state.shape[1]):
            torch.testing.assert_close(mirrored[env, frame], reflection.actor(state[env, frame]))
    # Reflection is an involution on the whole window buffer.
    torch.testing.assert_close(reflection.actor(mirrored), state, atol=1e-6, rtol=0)

    # A reflected observation sequence driven from the reflected carry runs on the
    # same (augmentation-free) network and matches frame-by-frame streaming. This
    # is what the mirrored half of an augmented minibatch relies on.
    observations = torch.randn(4, 3, policy.config.actor_obs_size)
    reflected_observations = reflection.actor(observations)
    done = torch.zeros(4, 3, dtype=torch.bool)
    sequence = policy.sequence_distribution(reflected_observations, mirrored, done)
    carry = mirrored
    streamed = []
    with torch.no_grad():
        for frame in reflected_observations:
            mean, carry = policy.actor_step(frame, carry)
            streamed.append(mean)
    torch.testing.assert_close(sequence.loc, torch.stack(streamed))


def test_window_ppo_mirrors_whole_sequences_with_their_own_carry(monkeypatch) -> None:
    config, policy, reflection = window_setup()
    learner = PPO(policy, PPOConfig(epochs=1, minibatch_size=6), reflection=reflection)
    rollout = RolloutBuffer(3, 2, config)
    prior = torch.randn(2, config.actor_obs_size)
    observations = torch.randn_like(rollout.actor_obs)
    # The first command identifies the two lanes and survives sagittal reflection.
    observations[0, :, 0] = torch.tensor([0.0, 1.0])
    done = torch.tensor([[False, False], [True, False], [False, True]])
    with torch.no_grad():
        initial = policy.initial_actor_state((2,))
        _, state = policy.actor_step(prior, initial)
        # Mirrored carry is the reflected initial window, matching the training entry.
        mirrored_state = reflection.actor(initial)
        _, mirrored_state = policy.actor_step(reflection.actor(prior), mirrored_state)
        rollout.initial_actor_state = state
        rollout.initial_mirrored_actor_state = mirrored_state
        for step, observation in enumerate(observations):
            critic = torch.cat((observation, torch.zeros(2, 3)), dim=-1)
            sample = learner.sample(observation, critic, state)
            rollout.add(
                observation,
                critic,
                sample,
                torch.tensor([0.5, 1.0]),
                sample.value,
                done[step] & torch.tensor([True, False]),
                done[step] & torch.tensor([False, True]),
            )
            state = policy.reset_actor_state(sample.next_actor_state, done[step])

    sequence_distribution = policy.sequence_distribution
    seen_batch_sizes = []

    def check_batch(batch, carry, reset):
        seen_batch_sizes.append(batch.shape[1])
        if batch.shape[1] == 4:
            order = batch[0, :2, 0].long()
            torch.testing.assert_close(batch[:, 2:], reflection.actor(observations[:, order]))
            torch.testing.assert_close(carry[:2], rollout.initial_actor_state[order])
            torch.testing.assert_close(carry[2:], mirrored_state[order])
            torch.testing.assert_close(reset, torch.cat((done[:, order], done[:, order]), dim=1))
        return sequence_distribution(batch, carry, reset)

    monkeypatch.setattr(policy, "sequence_distribution", check_batch)
    weight = next(policy.actor.network.parameters())
    old_weight = weight.detach().clone()
    metrics = learner.update(rollout)
    assert seen_batch_sizes == [4, 2]
    assert metrics["mirrored_samples_per_epoch"] == 6
    assert not torch.equal(weight, old_weight)
    rollout.clear()
    assert rollout.initial_mirrored_actor_state is None


def test_window_without_augmentation_matches_streaming_and_updates() -> None:
    config, policy, _ = window_setup(seed=7)
    learner = PPO(policy, PPOConfig(epochs=1, minibatch_size=6))
    rollout = RolloutBuffer(3, 2, config)
    observations = torch.randn_like(rollout.actor_obs)
    done = torch.zeros(3, 2, dtype=torch.bool)
    with torch.no_grad():
        initial = policy.initial_actor_state((2,))
        state = initial
        rollout.initial_actor_state = initial
        assert rollout.initial_mirrored_actor_state is None
        for step, observation in enumerate(observations):
            critic = torch.cat((observation, torch.zeros(2, 3)), dim=-1)
            sample = learner.sample(observation, critic, state)
            rollout.add(
                observation,
                critic,
                sample,
                torch.ones(2),
                sample.value,
                done[step],
                torch.zeros_like(done[step]),
            )
            state = policy.reset_actor_state(sample.next_actor_state, done[step])
        sequence = policy.sequence_distribution(observations, initial, done)
        torch.testing.assert_close(sequence.loc, rollout.means)

    weight = next(policy.actor.network.parameters())
    old_weight = weight.detach().clone()
    metrics = learner.update(rollout)
    assert not torch.equal(weight, old_weight)
    assert np.isfinite(list(metrics.values())).all()
    assert "mirrored_samples_per_epoch" not in metrics


def test_window_training_entry_runs_with_sagittal_augmentation(tmp_path) -> None:
    pytest.importorskip("genesis")
    from go2_stride.genesis.train import main as train

    recipe = tmp_path / "window-aug.toml"
    recipe.write_text(
        """[training]
num_envs = 4
iterations = 1
rollout_steps = 8

[environment]
command_ranges = [[-0.5, 0.5], [0.0, 0.0], [0.0, 0.0]]

[policy]
hidden_sizes = [256, 128, 64]
initial_std = 0.8
window_hidden_sizes = [64, 64]

[ppo]
sagittal_augmentation = true
minibatch_size = 128
"""
    )
    output = tmp_path / "training"
    args = [
        "--device",
        "cpu",
        "--config",
        str(recipe),
        "--output",
        str(output),
        "--actor-history",
        "window",
        "--history-size",
        "5",
    ]
    assert train(args) == 0
    provenance = json.loads((output / "config.json").read_text())
    assert provenance["policy"]["actor_history"] == "window"
    assert provenance["ppo"]["sagittal_augmentation"] is True
    metrics = json.loads((output / "training.jsonl").read_text())
    # Original samples plus their sagittal mirrors for every PPO epoch.
    assert metrics["mirrored_samples_per_epoch"] == 4 * 8
