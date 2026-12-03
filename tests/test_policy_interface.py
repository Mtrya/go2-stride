import numpy as np
import torch

from go2_stride.interface import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    ControlConfig,
    joint_targets_numpy,
    joint_targets_torch,
    observation_numpy,
    observation_torch,
    world_to_base_numpy,
    world_to_base_torch,
)
from go2_stride.rl.policy import ActorCritic, PolicyConfig, load_policy, save_policy


def test_quaternion_rotation_matches_known_base_axes() -> None:
    half = np.sqrt(0.5)
    quats = np.array([(half, 0, 0, half), (half, half, 0, 0), (-half, -half, 0, 0)])
    world_y = np.array([0.0, 1.0, 0.0])
    expected = np.array([(1, 0, 0), (0, 0, -1), (0, 0, -1)])
    np.testing.assert_allclose(world_to_base_numpy(quats, world_y), expected, atol=1e-12)
    torch.testing.assert_close(
        world_to_base_torch(torch.from_numpy(quats), torch.from_numpy(world_y)),
        torch.as_tensor(expected, dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )


def test_observation_and_action_match_between_training_and_evaluation() -> None:
    rng = np.random.default_rng(17)
    control = ControlConfig(action_scale_rad=0.4)
    command = np.array([[2.0, -2.0, 3.0], [-0.3, 0.4, -0.75]], dtype=np.float32)
    rotor = rng.normal(size=(2, 4)).astype(np.float32)
    rotor /= np.linalg.norm(rotor, axis=-1, keepdims=True)
    omega = rng.normal(size=(2, 3)).astype(np.float32)
    joints = rng.normal(size=(2, ACTION_SIZE)).astype(np.float32)
    speed = rng.normal(size=(2, ACTION_SIZE)).astype(np.float32)
    previous = rng.uniform(-1, 1, size=(2, ACTION_SIZE)).astype(np.float32)
    inputs = (command, rotor, omega, joints, speed, previous)
    observed = observation_numpy(*inputs, control)
    trained = observation_torch(*(torch.from_numpy(field) for field in inputs), control)

    assert observed.shape == (2, OBSERVATION_SIZE)
    assert trained.dtype == torch.float32
    np.testing.assert_allclose(trained.numpy(), observed, atol=1e-7)
    np.testing.assert_allclose(observed[0, :3], (1.0, -0.5, 1.5))
    np.testing.assert_array_equal(observed[:, 3:6], omega)
    nominal = np.asarray(control.nominal_joint_pos_rad, dtype=joints.dtype)
    np.testing.assert_array_equal(observed[:, 9:21], joints - nominal)
    np.testing.assert_array_equal(observed[:, 21:33], speed)
    np.testing.assert_array_equal(observed[:, 33:], previous)

    action = np.linspace(-2, 2, ACTION_SIZE, dtype=np.float32)
    targets = joint_targets_numpy(action, control)
    np.testing.assert_allclose(joint_targets_torch(torch.from_numpy(action), control), targets)
    np.testing.assert_allclose(
        targets[[0, -1]],
        np.asarray(control.nominal_joint_pos_rad)[[0, -1]] + np.array([-0.4, 0.4]),
    )


def test_checkpoint_recreates_asymmetric_policy_and_control(tmp_path) -> None:
    config = PolicyConfig(critic_obs_size=OBSERVATION_SIZE + 7, hidden_sizes=(16, 8))
    policy = ActorCritic(config)
    control = ControlConfig(period_s=0.01, kp_nm_per_rad=28.0, action_scale_rad=0.35)
    actor_obs = torch.linspace(-1, 1, config.actor_obs_size)
    critic_obs = torch.linspace(1, -1, config.critic_obs_size)
    path = tmp_path / "go2.pt"
    save_policy(path, policy, control)

    loaded, recovered_control = load_policy(path)

    assert loaded.config == config
    assert recovered_control == control
    torch.testing.assert_close(loaded(actor_obs), policy(actor_obs))
    torch.testing.assert_close(loaded.value(critic_obs), policy.value(critic_obs))
