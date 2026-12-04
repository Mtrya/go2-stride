"""Exercise scaled and normalized checkpoints through both simulator entry points."""

import json

import pytest


def test_scaled_normalized_training_checkpoint_replays_in_mujoco(tmp_path, capsys):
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
    assert train(["--device", "cpu", "--config", str(recipe), "--output", str(output)]) == 0
    metrics = json.loads((output / "training.jsonl").read_text())
    assert metrics["min_sampled_abs_vx_m_s"] == 0.5
    assert sum(metrics["command_step_counts"].values()) == 32

    checkpoint = output / "policy-0001.pt"
    policy, control = load_policy(checkpoint)
    assert control.observation_scales.command == (2.0, 2.0, 0.25)
    assert policy.config.hidden_sizes == (256, 128, 64)
    assert policy.config.initial_std == 0.8
    assert policy.actor_normalizer.count.item() == 32
    assert policy.critic_normalizer.count.item() == 32
    assert replay([str(checkpoint)]) == 0
    assert '"finite": true' in capsys.readouterr().out
