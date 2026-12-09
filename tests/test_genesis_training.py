"""Exercise scaled and normalized checkpoints through both simulator entry points."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("actor_history", ("none", "ssm"))
def test_scaled_normalized_training_checkpoint_replays_in_mujoco(tmp_path, capsys, actor_history):
    pytest.importorskip("genesis")
    from go2_stride.genesis.train import main as train
    from go2_stride.mujoco.eval import main as replay
    from go2_stride.rl.policy import load_policy

    recipe = tmp_path / "observations.toml"
    recipe.write_text(
        """[training]
num_envs = 4
iterations = 1
rollout_steps = 8

[environment]
command_ranges = [[-0.5, 0.5], [0.0, 0.0], [0.0, 0.0]]
command_min_abs_vx_m_s = 0.5

[control.observation_scales]
command = [2.0, 2.0, 0.25]
ang_vel = 0.25
dof_pos = 1.0
dof_vel = 0.05
lin_vel = 2.0

[policy]
hidden_sizes = [256, 128, 64]
initial_std = 0.8
normalize_observations = true
"""
    )
    output = tmp_path / "training"
    args = ["--device", "cpu", "--config", str(recipe), "--output", str(output)]
    if actor_history == "ssm":
        args.extend(("--actor-history", "ssm", "--history-size", "96"))
    assert train(args) == 0
    provenance = json.loads((output / "config.json").read_text())
    assert "initial_checkpoint" not in provenance
    assert "initial_checkpoint_sha256" not in provenance
    metrics = json.loads((output / "training.jsonl").read_text())
    assert metrics["min_sampled_abs_vx_m_s"] == 0.5
    assert sum(metrics["command_step_counts"].values()) == 32

    checkpoint = output / "policy-0001.pt"
    policy, control = load_policy(checkpoint)
    assert control.observation_scales.command == (2.0, 2.0, 0.25)
    assert policy.config.hidden_sizes == (256, 128, 64)
    assert policy.config.actor_history == actor_history
    assert policy.config.initial_std == 0.8
    assert policy.actor_normalizer.count.item() == 32
    assert policy.critic_normalizer.count.item() == 32
    assert replay([str(checkpoint)]) == 0
    assert '"finite": true' in capsys.readouterr().out


def test_tall_nominal_stance_settles_at_normal_height_in_genesis() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ACTION_SIZE, ControlConfig

    # This pose settles at 0.318 m here and 0.314 m in MuJoCo at the 2 s horizon.
    control = ControlConfig(
        nominal_joint_pos_rad=(0, 0.72, -1.42) * 4,
        base_height_range_m=(0.16, 0.32),
        standing_height_target_m=0.315,
        standing_spawn_height_m=0.34,
    )
    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(1, control, VelocityTrackingConfig(friction_ratio=(1.0, 1.0)))
        env.commands.zero_()
        env._height_commands_m.fill_(control.standing_height_target_m)
        action = torch.zeros(1, ACTION_SIZE)
        for _ in range(100):
            transition = env.step(action)
            assert not transition.terminated.any()
        assert 0.31 < env.state.base_pos[0, 2].item() < 0.32
        contact_force = env.robot.get_links_net_contact_force()[0, list(env.feet), 2]
        assert (contact_force > 0).all()
    finally:
        gs.destroy()


def test_new_height_target_restarts_the_standing_settle_window() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            4,
            ControlConfig(base_height_range_m=(0.16, 0.30)),
            VelocityTrackingConfig(
                stand_still=0.9,
                command_mode_weights=(0, 0, 0, 1, 0),
                height_command_fraction=1.0,
            ),
        )
        previous_height = env.target_base_height_m.clone()
        env._zero_motion_steps.fill_(50)
        selected = torch.tensor([True, False, True, False])
        torch.manual_seed(17)
        env._sample_commands(selected)
        changed = env.target_base_height_m != previous_height
        torch.testing.assert_close(changed, torch.tensor([True, False, True, False]))
        torch.testing.assert_close(env._zero_motion_steps, torch.tensor([0, 50, 0, 50]))
        assert not env.commands.any()

        # The identical target does not interrupt a subsequent settled window.
        env._zero_motion_steps.fill_(50)
        torch.manual_seed(17)
        env._sample_commands(selected)
        torch.testing.assert_close(env._zero_motion_steps, torch.full((4,), 50))
    finally:
        gs.destroy()


@pytest.mark.parametrize("perceptive", (False, True))
def test_height_aware_actor_references_use_the_checkpoint_input_width(tmp_path, perceptive):
    pytest.importorskip("genesis")
    from go2_stride.genesis.actor_reference import read_actor_reference
    from go2_stride.genesis.continuation import build_model_settings, read_settings
    from go2_stride.genesis.train import main as train
    from go2_stride.mujoco.control import MuJoCoPolicy
    from go2_stride.mujoco.sim import Go2MuJoCoSim
    from go2_stride.rl.policy import ActorCritic, save_policy

    config_text = """[training]
num_envs = 4
iterations = 1
rollout_steps = 8

[control]
base_height_range_m = [0.16, 0.30]

[ppo]
minibatch_size = 16
"""
    if perceptive:
        config_text += """
[policy]
forward_height_probes_m = [[0.20, 0.0], [0.40, 0.0]]
forward_height_encoder_sizes = [8, 4]
"""
    recipe = tmp_path / "training.toml"
    recipe.write_text(config_text)
    settings = build_model_settings(
        read_settings(recipe), terrain_probe_count=0, actor_history=None, history_size=None
    )
    initial = ActorCritic(settings.policy_config)
    checkpoint = tmp_path / "initial.pt"
    save_policy(checkpoint, initial, settings.control)
    controller = MuJoCoPolicy(Go2MuJoCoSim(), initial, settings.control)
    observations = []
    capture = initial.actor.register_forward_pre_hook(
        lambda _module, args: observations.append(args[0].numpy().copy())
    )
    actions = []
    try:
        for height_m in (0.27, 0.27, 0.16, 0.16, 0.27, 0.27):
            controller.step(np.zeros(3), target_base_height_m=height_m)
            actions.append(controller._previous_action.copy())
    finally:
        capture.remove()
    reference_path = tmp_path / "sample.npz"
    np.savez(reference_path, observations=observations, actions=actions)
    with pytest.raises(ValueError, match="expected 45 inputs"):
        read_actor_reference(reference_path)
    reference_recipe = tmp_path / "references.json"
    reference_recipe.write_text(
        json.dumps({"posture": {"file": reference_path.name, "batch_size": 3, "weight": 0.2}})
    )
    output = tmp_path / "training"
    assert (
        train(
            [
                "--device",
                "cpu",
                "--config",
                str(recipe),
                "--output",
                str(output),
                "--init-policy",
                str(checkpoint),
                "--actor-reference-recipe",
                str(reference_recipe),
            ]
        )
        == 0
    )
    metrics = json.loads((output / "training.jsonl").read_text())
    assert np.isfinite(metrics["posture_reference_mse"])
    provenance = json.loads((output / "config.json").read_text())
    assert provenance["initial_checkpoint"] == checkpoint.name
    assert provenance["initial_checkpoint_sha256"] == sha256(checkpoint.read_bytes()).hexdigest()
    assert provenance["actor_reference"]["banks"]["posture"]["frames"] == len(observations)


def test_forward_grid_continuation_initializes_from_a_re_gridded_checkpoint(tmp_path):
    pytest.importorskip("genesis")
    from go2_stride.genesis.continuation import build_model_settings, read_settings
    from go2_stride.genesis.train import main as train
    from go2_stride.rl.policy import ActorCritic, load_policy, save_policy

    config_text = """[training]
num_envs = 4
iterations = 1
rollout_steps = 8

[control]
base_height_range_m = [0.16, 0.30]

[ppo]
minibatch_size = 16

[policy]
forward_height_probes_m = [[0.20, 0.0], [0.40, 0.0]]
forward_height_encoder_sizes = [8, 4]
normalize_observations = true
"""
    source_recipe = tmp_path / "source.toml"
    source_recipe.write_text(config_text)
    settings = build_model_settings(
        read_settings(source_recipe), terrain_probe_count=0, actor_history=None, history_size=None
    )
    source = ActorCritic(settings.policy_config)
    checkpoint = tmp_path / "source.pt"
    save_policy(checkpoint, source, settings.control)

    grid_recipe = tmp_path / "grid.toml"
    grid_recipe.write_text(
        config_text.replace(
            "forward_height_probes_m = [[0.20, 0.0], [0.40, 0.0]]",
            "forward_height_probes_m = [[-0.19, 0.0], [0.20, 0.0], [0.40, 0.0], [0.60, 0.0]]",
        )
    )
    output = tmp_path / "training"
    assert (
        train(
            [
                "--device",
                "cpu",
                "--config",
                str(grid_recipe),
                "--output",
                str(output),
                "--init-policy",
                str(checkpoint),
                "--init-forward-grid",
            ]
        )
        == 0
    )
    metrics = json.loads((output / "training.jsonl").read_text())
    assert np.isfinite(metrics["mean_reward"])
    policy, _ = load_policy(output / "policy-0001.pt")
    assert policy.config.forward_height_probes_m == (
        (-0.19, 0.0),
        (0.20, 0.0),
        (0.40, 0.0),
        (0.60, 0.0),
    )

    output = tmp_path / "rejected"
    with pytest.raises(SystemExit, match="2"):
        train(
            [
                "--device",
                "cpu",
                "--config",
                str(grid_recipe),
                "--output",
                str(output),
                "--init-policy",
                str(checkpoint),
            ]
        )


def test_actor_only_continuation_reinitializes_a_wider_critic(tmp_path):
    pytest.importorskip("genesis")
    from go2_stride.genesis.continuation import build_model_settings, read_settings
    from go2_stride.genesis.train import main as train
    from go2_stride.rl.policy import ActorCritic, load_policy, save_policy

    config_text = """[training]
num_envs = 4
iterations = 1
rollout_steps = 8

[control]
base_height_range_m = [0.16, 0.30]

[ppo]
minibatch_size = 16

[policy]
forward_height_probes_m = [[0.20, 0.0], [0.40, 0.0]]
forward_height_encoder_sizes = [8, 4]
normalize_observations = true
"""
    recipe = tmp_path / "training.toml"
    recipe.write_text(config_text)
    settings = build_model_settings(
        read_settings(recipe), terrain_probe_count=0, actor_history=None, history_size=None
    )
    wide = replace(
        settings.policy_config, critic_obs_size=settings.policy_config.critic_obs_size + 3
    )
    checkpoint = tmp_path / "wide-critic.pt"
    save_policy(checkpoint, ActorCritic(wide), settings.control)

    output = tmp_path / "training"
    assert (
        train(
            [
                "--device",
                "cpu",
                "--config",
                str(recipe),
                "--output",
                str(output),
                "--init-policy",
                str(checkpoint),
                "--init-actor-only",
            ]
        )
        == 0
    )
    policy, _ = load_policy(output / "policy-0001.pt")
    assert policy.config.critic_obs_size == settings.policy_config.critic_obs_size
    assert policy.config.forward_height_probes_m == settings.policy_config.forward_height_probes_m

    with pytest.raises(SystemExit, match="2"):
        train(
            [
                "--device",
                "cpu",
                "--config",
                str(recipe),
                "--output",
                str(tmp_path / "rejected"),
                "--init-policy",
                str(checkpoint),
            ]
        )


@pytest.mark.parametrize("forward_limit_m_s", (1.0, 2.0))
def test_slow_forward_touchdown_reward_is_independent_of_forward_limit(forward_limit_m_s):
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ACTION_SIZE, ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            4,
            ControlConfig(forward_speed_limit_m_s=forward_limit_m_s),
            VelocityTrackingConfig(
                tracking_linear=0.0,
                tracking_yaw=0.0,
                upright=0.0,
                base_height=0.0,
                vertical_velocity=0.0,
                roll_pitch_rate=0.0,
                action_rate=0.0,
                torque=0.0,
                diagonal_contact=0.0,
                foot_air_time=1.0,
                friction_ratio=(1.0, 1.0),
            ),
        )
        qpos = env.robot.get_qpos().clone()
        z = env.robot.get_link("base").joints[0].qs_idx_local[2]
        qpos[:, z] += 0.12
        env.robot.set_qpos(qpos, zero_velocity=True)
        env.commands.zero_()
        env.commands[:, 0] = torch.tensor((0.0, 0.10, 0.34, 0.50))
        reward = torch.zeros(env.num_envs)
        action = torch.zeros(env.num_envs, ACTION_SIZE)
        for _ in range(25):
            step = env.step(action)
            assert not step.terminated.any()
            reward += step.reward
        torch.testing.assert_close(reward[:2], torch.zeros(2))
        assert reward[3] > 0
        torch.testing.assert_close(reward[2], reward[3])
    finally:
        gs.destroy()


def test_flat_forward_gait_maximum_only_gates_the_extra_straight_rewards():
    gs = pytest.importorskip("genesis")
    from dataclasses import replace

    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            6,
            ControlConfig(forward_speed_limit_m_s=2.0),
            VelocityTrackingConfig(
                diagonal_contact=0.10,
                flat_forward_diagonal_bonus=0.35,
                flat_forward_front_hind_penalty=0.25,
                flat_forward_gait_max_m_s=1.10,
            ),
        )
        env.commands.zero_()
        env.commands[:, 0] = torch.tensor((0.90, 1.10, 1.80, 0.90, 1.80, -0.90))
        diagonal, front = (True, False, False, True), (True, True, False, False)
        contact = torch.tensor((diagonal, diagonal, diagonal, front, front, diagonal))
        torch.testing.assert_close(
            env._contact_gait_reward(contact),
            torch.tensor((0.45, 0.45, 0.10, -0.25, 0.0, 0.10)),
        )

        env.config = replace(env.config, flat_forward_gait_max_m_s=None)
        torch.testing.assert_close(
            env._contact_gait_reward(contact),
            torch.tensor((0.45, 0.45, 0.45, -0.25, -0.25, 0.10)),
        )
    finally:
        gs.destroy()


def test_sprint_tracking_penalizes_only_high_forward_commands_on_flat() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.interface import ACTION_SIZE, ControlConfig
    from go2_stride.mujoco.terrain import STANDARD_KINDS

    def first_step(weight: float):
        gs.init(backend=gs.cpu, seed=1, logging_level="error")
        try:
            env = Go2VelocityTracking(
                len(STANDARD_KINDS) + 4,
                ControlConfig(forward_speed_limit_m_s=2.0),
                VelocityTrackingConfig(flat_sprint_tracking=weight),
                TerrainCurriculumConfig(flat_envs_per_group=5),
            )
            env.commands[:] = torch.tensor([2.0, 0.0, 0.0])
            env.commands[:5] = torch.tensor(
                [
                    [2.0, 0.0, 0.0],
                    [1.8, 0.0, 0.0],
                    [0.9, 0.0, 0.0],
                    [2.0, 0.20, 0.0],
                    [2.0, 0.0, 0.40],
                ]
            )
            return env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        finally:
            gs.destroy()

    baseline, sprint = (first_step(weight) for weight in (0.0, 2.0))
    torch.testing.assert_close(baseline.tracking_error_sq, sprint.tracking_error_sq)
    expected_delta = torch.zeros_like(baseline.reward)
    expected_delta[:2] = 2.0 * baseline.tracking_error_sq[:2, 0]
    torch.testing.assert_close(baseline.reward - sprint.reward, expected_delta)


def test_genesis_step_with_hip_position_reward_remains_finite() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ACTION_SIZE, ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            3,
            ControlConfig(forward_speed_limit_m_s=2.0),
            VelocityTrackingConfig(hip_pos=0.3, hip_pos_lateral_scale=0.5),
        )
        assert env._hip_indices == (0, 3, 6, 9)
        env.commands.copy_(torch.tensor([[0.35, 0.0, 0.0], [2.0, 0.0, 0.0], [0.35, 0.2, 0.0]]))
        actions = torch.zeros(env.num_envs, ACTION_SIZE)
        actions[:, env._hip_indices] = 0.2
        transition = env.step(actions)
        assert torch.isfinite(transition.reward).all()
    finally:
        gs.destroy()


def test_absolute_height_loss_penalizes_large_height_errors_more_than_square() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ACTION_SIZE, ControlConfig

    def first_step(loss: str):
        gs.init(backend=gs.cpu, seed=1, logging_level="error")
        try:
            env = Go2VelocityTracking(
                1,
                ControlConfig(
                    base_height_range_m=(0.16, 0.32),
                    standing_height_target_m=0.315,
                    standing_spawn_height_m=0.34,
                ),
                VelocityTrackingConfig(base_height=6.0, base_height_loss=loss),
            )
            env.commands.zero_()
            env._height_commands_m.fill_(0.18)
            transition = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
            measured_height = env.state.base_pos[:, 2].clone()
        finally:
            gs.destroy()
        return measured_height, transition

    square_height, square = first_step("square")
    absolute_height, absolute = first_step("absolute")
    torch.testing.assert_close(square_height, absolute_height)
    error = square_height - 0.18
    torch.testing.assert_close(
        square.reward - absolute.reward,
        6.0 * (error.abs() - error.square()),
    )


def test_invalid_base_height_loss_is_rejected() -> None:
    from go2_stride.genesis.env import VelocityTrackingConfig

    with pytest.raises(ValueError, match="Base height loss"):
        VelocityTrackingConfig(base_height_loss="huber")
