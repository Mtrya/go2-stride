"""Keep the 9-level terrain curriculum continuable from a scaled flat policy.

The reference settings below are copied verbatim from the published
``scaled-flat-foot-slip-cpu`` release (``slip-05/config.json``; checkpoint
``slip-05/policy-0030.pt``, SHA-256
286b793956f50713623e5123162eb19713a6ff815bfc64f3b773ea24c42b42ed). They are
also the settings of the #146 GPU anchor and its later CPU continuations.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from go2_stride.genesis.continuation import (
    build_model_settings,
    compatible_control,
    continuation_report,
    read_settings,
)
from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE, ControlConfig
from go2_stride.perception import HEIGHT_PROBES_M
from go2_stride.rl.policy import ActorCritic, PolicyConfig, load_policy, save_policy

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
SCALED_CONFIG = CONFIGS / "rough-terrain-scaled-curriculum.toml"
LEGACY_CONFIG = CONFIGS / "rough-terrain-curriculum.toml"
CHECK_TOOL = REPO / "tools" / "check_init_policy.py"

TERRAIN_PROBE_COUNT = len(HEIGHT_PROBES_M)


@pytest.fixture
def reference_checkpoint(tmp_path: Path) -> Path:
    """Write a checkpoint with the published scaled flat-ground settings."""
    control = ControlConfig(
        action_scale_rad=0.5,
        observation_scales={
            "command": [2.0, 2.0, 0.25],
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
            "lin_vel": 2.0,
        },
    )
    config = PolicyConfig(
        actor_obs_size=OBSERVATION_SIZE,
        critic_obs_size=OBSERVATION_SIZE + 3,
        action_size=ACTION_SIZE,
        hidden_sizes=(256, 128, 64),
        initial_std=0.8,
        normalize_observations=False,
    )
    path = tmp_path / "policy-0200.pt"
    save_policy(path, ActorCritic(config), control)
    return path


def test_scaled_terrain_config_accepts_published_checkpoint(reference_checkpoint):
    report = continuation_report(SCALED_CONFIG, reference_checkpoint)

    assert report["has_terrain"] is True
    assert report["compatible"] is True, report["mismatches"]
    assert report["mismatches"] == []
    assert report["control"]["action_scale_rad"] == 0.5
    assert report["control"]["observation_scales"]["command"] == (2.0, 2.0, 0.25)
    assert report["policy"]["hidden_sizes"] == (256, 128, 64)
    assert report["policy"]["initial_std"] == 0.8


def test_legacy_terrain_config_is_rejected(reference_checkpoint):
    """The pre-scaling configs cannot initialise from a #126-series checkpoint."""
    report = continuation_report(LEGACY_CONFIG, reference_checkpoint)

    assert report["compatible"] is False
    fields = {entry["field"] for entry in report["mismatches"]}
    assert "control.observation_scales" in fields
    assert "policy.hidden_sizes" in fields
    assert "policy.initial_std" in fields


def test_wider_height_command_range_stays_compatible():
    initial = ControlConfig(base_height_range_m=(0.17, 0.32))
    wider = ControlConfig(base_height_range_m=(0.16, 0.32))

    assert compatible_control(initial, wider)
    assert not compatible_control(wider, initial)
    assert not compatible_control(initial, ControlConfig(base_height_range_m=None))
    assert compatible_control(ControlConfig(), ControlConfig())


def test_action_scale_change_requires_explicit_opt_in():
    initial = ControlConfig(action_scale_rad=0.5)
    scaled = ControlConfig(action_scale_rad=0.7)

    assert not compatible_control(initial, scaled)
    assert compatible_control(initial, scaled, allow_action_scale=True)


def test_custom_stance_compares_angle_values_from_toml_and_checkpoint(tmp_path):
    angles = (0.0, 0.69, -1.38) * 4
    configured = tmp_path / "stance.toml"
    configured.write_text(f"[control]\nnominal_joint_pos_rad = {list(angles)}\n", encoding="utf-8")
    checkpoint = tmp_path / "stance.pt"
    model = build_model_settings(read_settings(configured))
    save_policy(
        checkpoint, ActorCritic(model.policy_config), ControlConfig(nominal_joint_pos_rad=angles)
    )

    assert continuation_report(configured, checkpoint)["compatible"]
    changed = list(angles)
    changed[0] = 0.1
    configured.write_text(f"[control]\nnominal_joint_pos_rad = {changed}\n", encoding="utf-8")
    report = continuation_report(configured, checkpoint)
    assert not report["compatible"]
    assert [field["field"] for field in report["mismatches"]] == ["control.nominal_joint_pos_rad"]


def test_terrain_critic_does_not_change_actor_compatibility(reference_checkpoint):
    """With terrain, the trainer accepts the checkpoint via its flat config."""
    settings = read_settings(SCALED_CONFIG)
    model = build_model_settings(settings, terrain_probe_count=TERRAIN_PROBE_COUNT)
    policy, control = load_policy(reference_checkpoint)

    assert policy.config == model.flat_policy_config
    assert policy.config != model.policy_config
    assert model.policy_config.critic_obs_size == (
        model.flat_policy_config.critic_obs_size + TERRAIN_PROBE_COUNT
    )
    assert control == model.control


def test_actor_only_resume_accepts_a_critic_input_width_mismatch(tmp_path: Path) -> None:
    settings = read_settings(SCALED_CONFIG)
    model = build_model_settings(settings, terrain_probe_count=TERRAIN_PROBE_COUNT)
    wide = replace(model.policy_config, critic_obs_size=model.policy_config.critic_obs_size + 3)
    checkpoint = tmp_path / "wide-critic.pt"
    save_policy(checkpoint, ActorCritic(wide), model.control)

    report = continuation_report(SCALED_CONFIG, checkpoint)
    assert report["compatible"] is False
    assert [entry["field"] for entry in report["mismatches"]] == ["policy.critic_obs_size"]

    report = continuation_report(SCALED_CONFIG, checkpoint, actor_only=True)
    assert report["compatible"] is True, report["mismatches"]
    assert report["actor_only"] is True
    assert report["mismatches"] == []

    wide_actor = replace(wide, actor_obs_size=wide.actor_obs_size + 1)
    save_policy(checkpoint, ActorCritic(wide_actor), model.control)
    report = continuation_report(SCALED_CONFIG, checkpoint, actor_only=True)
    assert report["compatible"] is False
    assert "policy.actor_obs_size" in {entry["field"] for entry in report["mismatches"]}


def _run_tool(config: Path, checkpoint: Path, *flags: str) -> tuple[int, dict]:
    result = subprocess.run(
        [sys.executable, str(CHECK_TOOL), str(config), str(checkpoint), *flags],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, json.loads(result.stdout)


def test_check_init_policy_cli(reference_checkpoint):
    status, report = _run_tool(SCALED_CONFIG, reference_checkpoint)
    assert status == 0
    assert report["compatible"] is True

    status, report = _run_tool(LEGACY_CONFIG, reference_checkpoint)
    assert status == 1
    assert report["compatible"] is False


def test_check_init_policy_cli_actor_only(tmp_path: Path) -> None:
    settings = read_settings(SCALED_CONFIG)
    model = build_model_settings(settings, terrain_probe_count=TERRAIN_PROBE_COUNT)
    wide = replace(model.policy_config, critic_obs_size=model.policy_config.critic_obs_size + 3)
    checkpoint = tmp_path / "wide-critic.pt"
    save_policy(checkpoint, ActorCritic(wide), model.control)

    status, report = _run_tool(SCALED_CONFIG, checkpoint)
    assert status == 1
    status, report = _run_tool(SCALED_CONFIG, checkpoint, "--init-actor-only")
    assert status == 0
    assert report["compatible"] is True


def test_check_init_policy_cli_accepts_a_terrain_checkpoint(tmp_path: Path) -> None:
    settings = read_settings(SCALED_CONFIG)
    model = build_model_settings(settings, terrain_probe_count=TERRAIN_PROBE_COUNT)
    checkpoint = tmp_path / "terrain.pt"
    save_policy(checkpoint, ActorCritic(model.policy_config), model.control)
    status, report = _run_tool(SCALED_CONFIG, checkpoint)
    assert status == 0
    assert report["compatible"]
    assert report["policy"]["critic_obs_size"] == model.policy_config.critic_obs_size
