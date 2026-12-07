import mujoco
import numpy as np
import pytest
import torch

from go2_stride.interface import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    ControlConfig,
    ObservationScales,
    joint_targets_numpy,
    joint_targets_torch,
    observation_numpy,
    observation_torch,
    world_to_base_numpy,
    world_to_base_torch,
)
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.rl.policy import ActorCritic, PolicyConfig, RunningMeanStd, load_policy, save_policy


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


@pytest.mark.parametrize(
    "scales",
    (ObservationScales(), ObservationScales((2.0, 2.0, 0.25), 0.25, 0.8, 0.05, 2.0)),
)
def test_observation_and_action_match_between_training_and_evaluation(scales) -> None:
    rng = np.random.default_rng(17)
    control = ControlConfig(action_scale_rad=0.4, observation_scales=scales)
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
    np.testing.assert_array_equal(
        observed[0, :3], np.array((1.0, -0.5, 1.5), dtype=np.float32) * scales.command
    )
    np.testing.assert_array_equal(observed[:, 3:6], omega * scales.ang_vel)
    nominal = np.asarray(control.nominal_joint_pos_rad, dtype=joints.dtype)
    np.testing.assert_array_equal(observed[:, 9:21], (joints - nominal) * scales.dof_pos)
    np.testing.assert_array_equal(observed[:, 21:33], speed * scales.dof_vel)
    np.testing.assert_array_equal(observed[:, 33:], previous)

    action = np.linspace(-2, 2, ACTION_SIZE, dtype=np.float32)
    targets = joint_targets_numpy(action, control)
    np.testing.assert_allclose(joint_targets_torch(torch.from_numpy(action), control), targets)
    np.testing.assert_allclose(
        targets[[0, -1]],
        np.asarray(control.nominal_joint_pos_rad)[[0, -1]] + np.array([-0.4, 0.4]),
    )


def test_height_command_extends_both_observation_packers() -> None:
    control = ControlConfig(forward_speed_limit_m_s=2.0, base_height_range_m=(0.16, 0.30))
    velocity = np.array([2.0, -0.5, 1.5], dtype=np.float32)
    quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    joints = np.asarray(control.nominal_joint_pos_rad, dtype=np.float32)
    zeros = np.zeros(ACTION_SIZE, dtype=np.float32)
    frame = (velocity, quaternion, np.zeros(3, dtype=np.float32), joints, zeros, zeros)
    observed = observation_numpy(*frame, control, target_base_height_m=0.16)
    trained = observation_torch(*(torch.from_numpy(x) for x in frame), control, 0.16)
    assert observed.dtype == np.float32
    assert observed.shape == (46,)
    np.testing.assert_array_equal(observed, trained.numpy())
    np.testing.assert_array_equal(observed[:3], velocity)
    assert observed[45] == pytest.approx(0.16)


def test_kinematic_height_error_matches_the_pinned_foot_geometry() -> None:
    control = ControlConfig(base_height_range_m=(0.16, 0.30), kinematic_height_error=True)
    sim = Go2MuJoCoSim()
    base_joint = sim.model.body_jntadr[sim.model.body("base").id]
    root = sim.model.jnt_qposadr[base_joint]
    feet = [sim.model.geom(name).id for name in ("FL", "FR", "RL", "RR")]
    raw_quaternions = np.array([[1.0, 0.0, 0.0, 0.0], [0.96, 0.2, -0.1, 0.12]])
    quaternions = raw_quaternions / np.linalg.norm(raw_quaternions, axis=-1, keepdims=True)
    nominal = np.asarray(control.nominal_joint_pos_rad)
    joint_positions = np.stack((nominal, nominal + np.linspace(-0.28, 0.27, ACTION_SIZE)))
    targets = np.array([0.16, 0.27])
    expected = []
    for quaternion, joints, target in zip(quaternions, joint_positions, targets, strict=True):
        sim.reset_to_standing(dict(zip(control.joint_names, joints, strict=True)))
        sim.data.qpos[root + 3 : root + 7] = quaternion
        mujoco.mj_kinematics(sim.model, sim.data)
        lowest_foot = (sim.data.geom_xpos[feet, 2] - sim.model.geom_size[feet, 0]).min()
        expected.append(target - (sim.data.qpos[root + 2] - lowest_foot))
    zeros = np.zeros((2, ACTION_SIZE))
    inputs = (np.zeros((2, 3)), quaternions, np.zeros((2, 3)), joint_positions, zeros, zeros)
    evaluated = observation_numpy(*inputs, control, targets)
    trained = observation_torch(
        *(torch.from_numpy(value) for value in inputs), control, torch.from_numpy(targets)
    )
    assert evaluated.shape == (2, OBSERVATION_SIZE + 2)
    np.testing.assert_allclose(evaluated[:, -1], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(trained.numpy(), evaluated, rtol=0, atol=1e-12)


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


def test_running_mean_std_merges_batches_and_freezes_in_eval() -> None:
    samples = torch.tensor([[2.0, 4.0], [4.0, 4.0], [-1.0, 4.0], [2.0, 4.0], [3.0, 4.0]])
    stats = RunningMeanStd(2)
    torch.testing.assert_close(stats(samples), samples)
    stats.update(samples[:1])
    stats.update(samples[1:])
    assert stats.count.item() == len(samples)
    torch.testing.assert_close(stats.mean, samples.mean(dim=0))
    torch.testing.assert_close(stats.variance, samples.var(dim=0, correction=0))
    expected = stats(samples)
    stats.eval().update(samples + 10)
    assert stats.count.item() == len(samples)
    torch.testing.assert_close(stats(samples), expected)


@pytest.mark.parametrize(("history", "width"), (("none", 0), ("window", 3), ("gru", 8)))
def test_normalized_checkpoint_preserves_actor_state_and_critic(tmp_path, history, width) -> None:
    control = ControlConfig(
        observation_scales=ObservationScales((2.0, 2.0, 0.25), 0.25, 1.0, 0.05, 2.0)
    )
    policy = ActorCritic(
        PolicyConfig(
            actor_history=history,
            history_size=width,
            normalize_observations=True,
            critic_obs_size=OBSERVATION_SIZE + 3,
            hidden_sizes=[256, 128, 64],
        )
    )
    frames = torch.randn(5, OBSERVATION_SIZE) + 0.25
    critic = torch.randn(5, OBSERVATION_SIZE + 3) - 0.25
    policy.update_observation_stats(frames, critic)
    path = tmp_path / "normalized.pt"
    save_policy(path, policy, control)
    loaded, recovered = load_policy(path)
    assert recovered == control
    assert loaded.config.hidden_sizes == (256, 128, 64)
    assert loaded.actor_normalizer.count.item() == 5
    assert loaded.critic_normalizer.count.item() == 5
    loaded.update_observation_stats(frames + 10, critic + 10)
    assert loaded.actor_normalizer.count.item() == 5
    assert loaded.critic_normalizer.count.item() == 5

    state = policy.initial_actor_state()
    loaded_state = loaded.initial_actor_state()
    for frame in frames:
        expected, state = policy.actor_step(frame, state)
        actual, loaded_state = loaded.actor_step(frame, loaded_state)
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(loaded.value(critic), policy.value(critic))


def test_original_checkpoint_fields_default_to_identity_observations(tmp_path) -> None:
    policy = ActorCritic()
    path = tmp_path / "original.pt"
    save_policy(path, policy, ControlConfig())
    payload = torch.load(path, weights_only=True)
    assert "kinematic_height_error" not in payload["control_config"]
    del payload["control_config"]["observation_scales"]
    del payload["policy_config"]["normalize_observations"]
    torch.save(payload, path)

    loaded, control = load_policy(path)
    assert control.observation_scales == ObservationScales()
    assert loaded.actor_normalizer is None and loaded.critic_normalizer is None
    sample = torch.linspace(-1, 1, OBSERVATION_SIZE)
    torch.testing.assert_close(loaded(sample), policy(sample), rtol=0, atol=0)


def test_checkpoint_keeps_an_enabled_kinematic_height_input(tmp_path) -> None:
    control = ControlConfig(base_height_range_m=(0.16, 0.30), kinematic_height_error=True)
    obs_size = control.proprioceptive_size
    config = PolicyConfig(actor_obs_size=obs_size, critic_obs_size=obs_size + 3)
    policy = ActorCritic(config)
    path = tmp_path / "kinematic-height.pt"
    save_policy(path, policy, control)
    restored, restored_control = load_policy(path)
    assert restored_control == control
    assert restored.config.actor_obs_size == control.proprioceptive_size
