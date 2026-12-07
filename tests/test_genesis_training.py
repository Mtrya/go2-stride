"""Exercise scaled and normalized checkpoints through both simulator entry points."""

import json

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


def test_new_height_target_restarts_the_standing_settle_window() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            4,
            ControlConfig(base_height_range_m=(0.16, 0.30)),
            VelocityTrackingConfig(stand_still=0.9, command_mode_weights=(0, 0, 0, 1, 0)),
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
