import pytest
import torch

from go2_stride.genesis.continuation import build_model_settings
from go2_stride.mujoco.policy import load_mujoco_policy
from go2_stride.perception import height_grid_probes
from go2_stride.rl.policy import (
    ActorCritic,
    forward_grid_config,
    load_policy,
    policy_checkpoint,
    save_policy,
    write_checkpoint,
)
from go2_stride.rl.ppo import PPO, PPOConfig, RolloutBuffer
from go2_stride.rl.symmetry import Go2SagittalReflection

GRID_X_M = tuple(i / 10 for i in range(-4, 12))
GRID_Y_M = tuple(i / 100 for i in range(-45, 46, 10))


def grid_model(actor_history="none", history_size=0):
    return build_model_settings(
        {
            "policy": {
                "forward_height_grid_m": {"x": GRID_X_M, "y": GRID_Y_M},
                "forward_height_encoder": "cnn",
                "forward_height_encoder_sizes": [8, 16, 24],
            },
        },
        actor_history=actor_history,
        history_size=history_size,
    )


def test_dense_grid_is_reflected_by_reversing_only_its_columns():
    model = grid_model()
    config = model.policy_config
    assert config.forward_height_probes_m[0] == (-0.4, -0.45)
    assert config.forward_height_probes_m[-1] == (1.1, 0.45)
    scan = torch.arange(160, dtype=torch.float32).reshape(16, 10)
    obs = torch.cat((torch.zeros(model.control.proprioceptive_size), scan.flatten()))
    reflection = Go2SagittalReflection(
        model.control, obs, actor_probes=config.forward_height_probes_m
    )
    mirrored = reflection.actor(obs)
    torch.testing.assert_close(mirrored[-160:], scan.flip(-1).flatten())
    torch.testing.assert_close(reflection.actor(mirrored), obs)


def test_gru_ppo_mirrors_whole_sequences_with_their_own_carry(monkeypatch):
    torch.manual_seed(19)
    model = grid_model("gru", 16)
    config = model.policy_config
    policy = ActorCritic(config)
    reflection = Go2SagittalReflection(
        model.control, policy.log_std, actor_probes=config.forward_height_probes_m
    )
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
        _, mirrored_state = policy.actor_step(reflection.actor(prior), initial)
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
    weight = next(policy.actor.height_encoder.parameters())
    old_weight = weight.detach().clone()
    metrics = learner.update(rollout)
    assert seen_batch_sizes == [4, 2]  # PPO sees the paired sequences, adaptive KL the originals.
    assert metrics["mirrored_samples_per_epoch"] == 6
    assert not torch.equal(weight, old_weight)
    rollout.clear()
    assert rollout.initial_mirrored_actor_state is None


def test_mlp_warm_start_rejects_a_convolutional_encoder():
    config = grid_model().policy_config
    with pytest.raises(ValueError, match="requires an MLP actor"):
        forward_grid_config(config, height_grid_probes((0.2, 0.4), (-0.1, 0.1)))


@pytest.mark.parametrize(
    ("x_m", "y_m", "message"),
    (
        ((0, 1, 3), (-1, 1), "regular intervals"),
        ((0, 1), (-1, 2), "paired left/right"),
    ),
)
def test_height_grid_rejects_invalid_axes(x_m, y_m, message):
    with pytest.raises(ValueError, match=message):
        height_grid_probes(x_m, y_m)


@pytest.mark.parametrize(("history", "width"), (("none", 0), ("gru", 16)))
def test_dense_height_encoder_gradient_and_checkpoint(tmp_path, history, width):
    model = grid_model(history, width)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        policy = ActorCritic(model.policy_config)
    observations = torch.zeros(2, model.policy_config.actor_obs_size)
    t = model.control.proprioceptive_size
    observations[1, t:] = torch.linspace(0.1, 0.6, 160)
    actions = policy(observations)
    assert (actions[0] - actions[1]).abs().max() > 1e-6
    (actions[0] - actions[1]).square().sum().backward()
    assert all(
        parameter.grad is not None and torch.count_nonzero(parameter.grad)
        for parameter in policy.actor.height_encoder.parameters()
    )
    checkpoint = tmp_path / "policy.pt"
    save_policy(checkpoint, policy, model.control)
    for loader in (load_policy, load_mujoco_policy):
        loaded, control = loader(checkpoint)
        assert control == model.control
        assert loaded.config == policy.config
        torch.testing.assert_close(loaded(observations), actions)
        torch.testing.assert_close(loaded(observations[1]), actions[1])


@pytest.mark.parametrize(("rows", "columns", "sizes"), ((4, 3, []), (7, 5, [8, 4])))
def test_legacy_probe_checkpoint_loads_without_encoder_type(tmp_path, rows, columns, sizes):
    probes = tuple(
        (x / 10, y / 10)
        for x in range(1, rows + 1)
        for y in range(-(columns // 2), columns // 2 + 1)
    )
    model = build_model_settings(
        {"policy": {"forward_height_probes_m": probes, "forward_height_encoder_sizes": sizes}}
    )
    policy = ActorCritic(model.policy_config)
    payload = policy_checkpoint(policy, model.control)
    del payload["policy_config"]["forward_height_encoder"]
    checkpoint = tmp_path / "legacy.pt"
    write_checkpoint(checkpoint, payload)
    loaded, _ = load_mujoco_policy(checkpoint)
    observations = torch.linspace(-1, 1, policy.config.actor_obs_size)
    torch.testing.assert_close(loaded(observations), policy(observations))
