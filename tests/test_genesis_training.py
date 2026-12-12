"""Exercise scaled and normalized checkpoints through both simulator entry points."""

import json
from dataclasses import replace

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


def test_moving_reference_uses_sampled_commands_and_stays_at_the_initial_policy(tmp_path):
    pytest.importorskip("genesis")
    from go2_stride.genesis.continuation import build_model_settings, read_settings
    from go2_stride.genesis.train import main as train
    from go2_stride.rl.policy import ActorCritic, load_policy, save_policy

    config = tmp_path / "motion.toml"
    config.write_text(
        """[training]
num_envs = 16
rollout_steps = 4
iterations = 2

[environment]
command_mode_weights = [1, 1, 1, 4, 1]

[ppo]
sagittal_augmentation = true
epochs = 1
minibatch_size = 64
"""
    )
    settings = build_model_settings(
        read_settings(config), terrain_probe_count=0, actor_history=None, history_size=None
    )
    start = tmp_path / "initial.pt"
    save_policy(start, ActorCritic(settings.policy_config), settings.control)
    output = tmp_path / "trained"
    args = ["--device", "cpu", "--config", str(config), "--output", str(output)]
    args.extend(("--moving-reference-weight", "8"))
    with pytest.raises(SystemExit):
        train(args)
    assert train([*args, "--init-policy", str(start)]) == 0
    first, second = [
        json.loads(row) for row in (output / "training.jsonl").read_text().splitlines()
    ]
    for row in (first, second):
        assert row["mirrored_samples_per_epoch"] == 64
        assert 0 < row["actor_supervision_samples"] < 64
        assert row["actor_supervision_samples"] + row["command_step_counts"]["stop"] == 64
    # One full minibatch per rollout measures the distance before each update.
    assert first["actor_supervision_mse"] < 1e-12
    assert second["actor_supervision_mse"] > 0
    trained, control = load_policy(output / "policy-0002.pt")
    assert trained.config == settings.policy_config
    assert control == settings.control


def test_crossing_labels_follow_each_sampled_command_and_terrain():
    from go2_stride.genesis.train import _crossing_reference_targets
    from go2_stride.interface import ACTION_SIZE

    commands = torch.tensor(
        [
            [[1.0, 0, 0], [0.9, 0, 0], [0.75, 0, 0], [1.0, 0.1, 0]],
            [[2.8, 0, 0], [0, 0, 0], [1.2, 0, 0.3], [1.2, 0, 0]],
        ]
    )
    terrain = torch.tensor([False, True, True, True])
    initial = torch.linspace(0.01, 0.99, 8 * ACTION_SIZE).view(2, 4, ACTION_SIZE)
    other = -initial
    targets, count = _crossing_reference_targets(commands, terrain, 0.9, initial, other)
    expected = initial.clone()
    expected[0, 1] = other[0, 1]
    expected[1, 3] = other[1, 3]
    assert count == 2
    torch.testing.assert_close(targets, expected)


def test_crossing_teacher_replaces_labels_in_the_original_motion_loss(tmp_path):
    pytest.importorskip("genesis")
    from go2_stride.demo import digest
    from go2_stride.genesis.continuation import build_model_settings, read_settings
    from go2_stride.genesis.train import main as train
    from go2_stride.perception import HEIGHT_PROBES_M
    from go2_stride.rl.policy import ActorCritic, save_policy

    config = tmp_path / "crossing.toml"
    config.write_text(
        """[training]
num_envs = 16
rollout_steps = 4
iterations = 1

[terrain]
stair_crossing_speeds_m_s = [0.5, 1.0]

[ppo]
epochs = 1
minibatch_size = 64
"""
    )
    settings = build_model_settings(read_settings(config), terrain_probe_count=len(HEIGHT_PROBES_M))
    start, other = tmp_path / "start.pt", tmp_path / "other.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        for path in (start, other):
            save_policy(path, ActorCritic(settings.policy_config), settings.control)
    output = tmp_path / "trained"
    args = ["--device", "cpu", "--config", str(config), "--output", str(output)]
    args.extend(("--init-policy", str(start), "--crossing-reference-min-speed-m-s", "0.9"))
    with pytest.raises(SystemExit):
        train(args)
    args.extend(("--moving-reference-weight", "8"))
    with pytest.raises(SystemExit):
        train(args)
    args.extend(("--auxiliary-reference-policy", str(other)))
    with pytest.raises(SystemExit):
        train([*args, "--crossing-reference-min-speed-m-s", "1.2"])
    assert train(args) == 0
    provenance = json.loads((output / "config.json").read_text())
    assert provenance["crossing_checkpoint_sha256"] == digest(other)
    assert "standing_checkpoint" not in provenance
    row = json.loads((output / "training.jsonl").read_text())
    stairs = row["terrain"]["crossing_speed"]["stairs"]
    assert row["crossing_reference_samples"] == stairs["command_steps"][1] == 8
    assert row["actor_supervision_samples"] + row["command_step_counts"]["stop"] == 64
    # Before the first update the initial teacher and student are identical.
    assert row["actor_supervision_mse"] > 0


def test_frozen_standing_teacher_waits_for_flat_nominal_stance(tmp_path):
    pytest.importorskip("genesis")
    from go2_stride.demo import digest
    from go2_stride.genesis.continuation import build_model_settings, read_settings
    from go2_stride.genesis.train import main as train
    from go2_stride.rl.policy import ActorCritic, save_policy

    config = tmp_path / "standing.toml"
    config.write_text(
        """[training]
num_envs = 16
rollout_steps = 10
iterations = 2
moving_reference_weight = 8.0
standing_reference_weight = 1.0

[environment]
command_mode_weights = [1, 1, 1, 4, 1]
stand_nominal_pose = 0.30
base_height_target_m = 0.315

[control]
nominal_joint_pos_rad = [0, 0.72, -1.42, 0, 0.72, -1.42, 0, 0.72, -1.42, 0, 0.72, -1.42]
standing_height_target_m = 0.315
standing_spawn_height_m = 0.34

[policy]
initial_std = 0.01

[ppo]
sagittal_augmentation = true
epochs = 1
minibatch_size = 160
"""
    )
    settings = build_model_settings(
        read_settings(config), terrain_probe_count=0, actor_history=None, history_size=None
    )
    start, standing = tmp_path / "start.pt", tmp_path / "standing.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        save_policy(start, ActorCritic(settings.policy_config), settings.control)
        teacher = ActorCritic(settings.policy_config)
    output = tmp_path / "trained"
    args = ["--device", "cpu", "--config", str(config), "--output", str(output)]
    args.extend(("--init-policy", str(start)))
    with pytest.raises(SystemExit):
        train(args)
    args.extend(("--standing-reference-policy", str(standing)))
    save_policy(standing, teacher, replace(settings.control, action_scale_rad=0.7))
    with pytest.raises(SystemExit):
        train(args)
    save_policy(standing, teacher, settings.control)
    fixed_height = config.read_text()
    config.write_text(fixed_height.replace("base_height_target_m = 0.315", ""))
    with pytest.raises(SystemExit):
        train(args)
    config.write_text(fixed_height)
    assert train(args) == 0
    provenance = json.loads((output / "config.json").read_text())
    assert provenance["standing_checkpoint_sha256"] == digest(standing)
    first, second = [
        json.loads(row) for row in (output / "training.jsonl").read_text().splitlines()
    ]
    assert first["standing_reference_samples"] == 0
    assert first["standing_reference_mse"] == 0
    assert 0 < second["standing_reference_samples"] < second["command_step_counts"]["stop"]
    assert second["standing_reference_samples"] == second["nominal_pose_steps"]
    assert second["standing_reference_mse"] > 0
    for row in (first, second):
        assert row["actor_supervision_samples"] + row["command_step_counts"]["stop"] == 160
        assert row["mirrored_samples_per_epoch"] == 160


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


def test_nominal_standing_pose_cost_only_applies_to_settled_standing() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ACTION_SIZE, ControlConfig

    control = ControlConfig(
        nominal_joint_pos_rad=(0, 0.72, -1.42) * 4,
        base_height_range_m=(0.16, 0.32),
        standing_height_target_m=0.315,
    )
    rewards = []
    for weight in (0.0, 0.30):
        gs.init(backend=gs.cpu, seed=1, logging_level="error")
        try:
            env = Go2VelocityTracking(
                5,
                control,
                VelocityTrackingConfig(
                    friction_ratio=(1.0, 1.0),
                    stand_still=0.8,
                    stand_nominal_pose=weight,
                ),
            )
            # Nominal standing, crouching, rising, moving, and just stopped.
            env.commands.zero_()
            env.commands[3, 0] = 0.50
            env._height_commands_m.fill_(control.standing_height_target_m)
            env._height_commands_m[1] = 0.22
            env._zero_motion_steps[:4] = env._stand_delay_steps

            qpos = env.robot.get_qpos().clone()
            z = env.base_qpos_xyz[2]
            qpos[:, z] = torch.tensor((0.315, 0.22, 0.255, 0.315, 0.315))
            for name in control.joint_names:
                if name.endswith("_thigh_joint"):
                    qpos[:, env.robot.get_joint(name).qs_idx_local[0]] += 0.15
            env.robot.set_qpos(qpos, zero_velocity=True)
            env.state = env._read_state()
            outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
            assert not outcome.terminated.any()
            rewards.append(outcome.reward.detach().clone())
            assert env.nominal_pose_steps() == (1 if weight else None)
            if weight:
                assert outcome.nominal_pose_eligible.tolist() == [True, False, False, False, False]
            else:
                assert outcome.nominal_pose_eligible is None
        finally:
            gs.destroy()

    difference = rewards[1] - rewards[0]
    assert difference[0] < -1e-4
    torch.testing.assert_close(difference[1:], torch.zeros(4))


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


def _isolated_foot_rewards(*, foot_air_time=0.0, foot_landing_speed_weight=0.0):
    from go2_stride.genesis.env import VelocityTrackingConfig

    return VelocityTrackingConfig(
        tracking_linear=0.0,
        tracking_yaw=0.0,
        upright=0.0,
        base_height=0.0,
        vertical_velocity=0.0,
        roll_pitch_rate=0.0,
        action_rate=0.0,
        torque=0.0,
        diagonal_contact=0.0,
        foot_air_time=foot_air_time,
        foot_landing_speed_weight=foot_landing_speed_weight,
        friction_ratio=(1.0, 1.0),
    )


@pytest.mark.parametrize("forward_limit_m_s", (1.0, 2.0))
def test_slow_forward_touchdown_reward_is_independent_of_forward_limit(forward_limit_m_s):
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking
    from go2_stride.interface import ACTION_SIZE, ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            4,
            ControlConfig(forward_speed_limit_m_s=forward_limit_m_s),
            _isolated_foot_rewards(foot_air_time=1.0),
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


def test_fast_landing_cost_applies_once_and_excludes_reset_motion():
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking
    from go2_stride.interface import ACTION_SIZE, ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            4, ControlConfig(), _isolated_foot_rewards(foot_landing_speed_weight=0.04)
        )
        # Drop one robot gently and two from the same greater height. Reset
        # the last one in midair while the other continues falling.
        qpos = env.robot.get_qpos().clone()
        qpos[:, env.base_qpos_xyz[2]] += torch.tensor([0.0, 0.025, 0.18, 0.18])
        env.robot.set_qpos(qpos, zero_velocity=True)
        action = torch.zeros(env.num_envs, ACTION_SIZE)
        rewards = []
        for step in range(25):
            if step == 6:
                assert (env.air_time_s[2:] > 0).all()
                env._reset(torch.tensor([False, False, False, True]))
            result = env.step(action)
            assert not result.terminated.any()
            rewards.append(result.reward)

        batch = torch.stack(rewards)
        assert torch.count_nonzero(batch[:, [0, 1, 3]]) == 0
        assert torch.count_nonzero(batch[:, 2]) == 1
        assert batch[:, 2].min() < 0
        metrics = env.foot_landing_metrics()
        assert metrics["touchdowns"] == 8
        assert metrics["penalized"] == 4
        assert metrics["penalty_sum"] == pytest.approx(-batch.sum().item())
    finally:
        gs.destroy()


@pytest.mark.parametrize("weight", (-0.1, float("inf"), float("nan")))
def test_invalid_foot_landing_weight_is_rejected(weight):
    with pytest.raises(ValueError):
        _isolated_foot_rewards(foot_landing_speed_weight=weight)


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


def test_sprint_upright_scale_stays_within_zero_and_one() -> None:
    from go2_stride.genesis.env import VelocityTrackingConfig

    VelocityTrackingConfig(sprint_upright_scale=0.2)
    with pytest.raises(ValueError, match="Sprint posture scales"):
        VelocityTrackingConfig(sprint_upright_scale=1.2)


def test_pd_variation_installs_independent_robot_gains_with_unchanged_motor_limits():
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ACTION_SIZE, ControlConfig

    control = ControlConfig()
    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(8, control, VelocityTrackingConfig(pd_gain_variation=0.1))
        kp = env.robot.get_dofs_kp(env.dofs) / control.kp_nm_per_rad
        kd = env.robot.get_dofs_kv(env.dofs) / control.kd_nms_per_rad
        for gains in (kp, kd):
            assert gains.shape == (8, ACTION_SIZE)
            assert ((gains >= 0.9) & (gains <= 1.1)).all()
            assert gains[:, 0].unique().numel() == 8
            torch.testing.assert_close(gains, gains[:, :1].expand_as(gains))
        assert not torch.allclose(kp, kd)
        limits = torch.stack(env.robot.get_dofs_force_range(env.dofs), dim=-1)
        expected = limits.new_tensor(env.physics["mujoco"]["joint_torque_bounds_nm"])
        torch.testing.assert_close(limits, expected.expand_as(limits))
        env.step(torch.zeros(8, ACTION_SIZE))
        env._reset(torch.ones(8, dtype=torch.bool))
        torch.testing.assert_close(kp, env.robot.get_dofs_kp(env.dofs) / control.kp_nm_per_rad)
        torch.testing.assert_close(kd, env.robot.get_dofs_kv(env.dofs) / control.kd_nms_per_rad)
    finally:
        gs.destroy()
