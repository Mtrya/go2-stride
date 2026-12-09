"""Exercise real transition bookkeeping while holding physics deterministic."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from go2_stride.genesis.env import Go2VelocityTracking, State, VelocityTrackingConfig
from go2_stride.genesis.perception_noise import (
    HeightScanNoise,
    HeightScanNoiseConfig,
    TerrainEntryRandomization,
)
from go2_stride.genesis.terrain_commands import TerrainManeuvers, maneuver_step_counts
from go2_stride.genesis.terrain_rewards import climb_posture_scales, climb_terrain_mask
from go2_stride.interface import COMMAND_LIMITS, ControlConfig, ObservationScales


def _batch_task(
    *, terrain: bool, base_z: tuple[float, float, float, float] = (0.31, 0.32, 0.33, 0.35)
):
    task = Go2VelocityTracking.__new__(Go2VelocityTracking)
    task.num_envs = 4
    task.device = "cpu"
    task.control = ControlConfig(
        observation_scales=ObservationScales((2.0, 3.0, 0.25), 0.5, 1.3, 0.07, 2.5)
    )
    task.config = VelocityTrackingConfig(
        command_ranges=((-0.8, 0.8), (-0.3, 0.3), (-1.2, 1.2)),
        tracking_linear=1.0,
        tracking_yaw=0.0,
        upright=0.0,
        base_height=0.0,
        vertical_velocity=0.0,
        roll_pitch_rate=0.0,
        action_rate=0.0,
        torque=0.0,
        foot_air_time=0.0,
        diagonal_contact=0.0,
        fall=0.0,
    )
    task.max_episode_steps = 4
    task.command_steps = 2
    task.crossing_pause_steps = 0
    task.episode_steps = torch.tensor([1, 0, 3, 3])
    task.command_limits = torch.tensor(COMMAND_LIMITS)
    task._touchdown_command_scale = task.command_limits
    task.command_min = -task.command_limits
    task.command_low, task.command_high = torch.tensor(task.config.command_ranges).T
    task.commands = torch.tensor(
        [[-0.5, 0.2, 0.3], [0.4, -0.2, 0.3], [-0.4, 0.1, -0.3], [0.7, -0.4, 1.2]]
    )
    task.previous_action = torch.zeros(4, 12)
    task._height_command_crouch = torch.zeros(4, dtype=torch.bool)
    task._previous_joint_vel = torch.zeros(4, 12)
    task._velocity_reference = 1.0 / task.control.observation_scales.dof_vel
    task.air_time_s = torch.zeros(4, 4)
    task._lateral_stance_time_s = None
    task.down = torch.tensor([0.0, 0.0, -1.0])
    task.feet = (1, 2, 3, 4)
    task.base_idx = 0
    task.dofs = tuple(range(12))
    task.torque_limit = torch.ones(12)
    task._stair_indices = None
    task._forward_probes = torch.tensor([[0.25, 0.0]]) if terrain else None
    task._forward_height_contrast_scale = 1.0
    task._height_scan_noise = None
    task._terrain_entry = None
    task.base_qpos_xyz = (0, 1, 2)
    task.initial_qpos = torch.tensor(
        [0.0, 0.0, 0.27, 1.0, 0.0, 0.0, 0.0, *task.control.nominal_joint_pos_rad]
    )

    physical_state = State(
        base_pos=torch.tensor(
            [
                [0.05, 0.0, base_z[0]],
                [0.08, 0.0, base_z[1]],
                [1.5, 0.2, base_z[2]],
                [2.0, -0.1, base_z[3]],
            ]
        ),
        base_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1),
        base_velocity=torch.arange(12, dtype=torch.float32).reshape(4, 3) * 0.02,
        base_omega=torch.arange(12, dtype=torch.float32).reshape(4, 3) * 0.03,
        joint_pos=torch.tensor(task.control.nominal_joint_pos_rad).repeat(4, 1) + 0.02,
        joint_vel=torch.arange(48, dtype=torch.float32).reshape(4, 12) * 0.01,
    )

    def read_state():
        return State(**{name: value.clone() for name, value in vars(physical_state).items()})

    def set_qpos(qpos, *, envs_idx, zero_velocity):
        assert zero_velocity
        values = qpos.expand(4, -1) if qpos.ndim == 1 else qpos
        physical_state.base_pos[envs_idx] = values[envs_idx, :3]
        physical_state.base_quat[envs_idx] = values[envs_idx, 3:7]
        physical_state.joint_pos[envs_idx] = values[envs_idx, 7:]
        for name in ("base_velocity", "base_omega", "joint_vel"):
            getattr(physical_state, name)[envs_idx] = 0

    contact_force = torch.zeros(4, 5, 3)
    contact_force[3, task.base_idx, 2] = 2.0
    task.robot = SimpleNamespace(
        control_dofs_position=lambda *args: None,
        get_links_net_contact_force=lambda: contact_force,
        get_dofs_control_force=lambda *args: torch.zeros(4, 12),
        set_qpos=set_qpos,
    )
    task.scene = SimpleNamespace(
        step=lambda: None,
        get_error_envs_mask=lambda: torch.zeros(4, dtype=torch.bool),
    )
    task._read_state = read_state
    task.state = read_state()
    task.terrain = None
    if terrain:
        # Curriculum changes on ended rows make reset and pre-reset privileged
        # channels observably different without running a terrain simulator.
        levels = torch.zeros(4)

        def height_at(positions):
            return (0.1 * levels[:, None]).expand(positions.shape[:-1])

        def advance(done, _success, _outside):
            levels.add_(done)

        task.terrain = SimpleNamespace(
            crossing=torch.zeros(4, dtype=torch.bool),
            crossing_commands=torch.tensor([[0.6, 0.0, 0.0]]).repeat(4, 1),
            route_status=lambda positions: (
                torch.zeros(4, dtype=torch.bool),
                torch.zeros(4, dtype=torch.bool),
            ),
            height_at=height_at,
            critic_heights=lambda positions, quat: (
                positions[:, 2:3] - 0.1 * levels[:, None]
            ).expand(-1, 12),
            origin_y=lambda: 4 * levels,
            platform_start_xz=None,
            advance=advance,
        )
    return task


@pytest.mark.parametrize("upper", (1.0, 2.0, 2.8))
def test_command_floor_uses_each_direction_limit(monkeypatch, upper):
    task = _batch_task(terrain=False)
    task.config = replace(
        task.config,
        command_ranges=((-1.0, upper), (-0.3, 0.3), (-1.2, 1.2)),
        command_min_abs_vx_m_s=0.25,
        mix_command_axes=True,
        command_mode_weights=(1, 0, 0, 1, 0),
    )
    task._command_mode_boundaries = torch.tensor([1, 1, 1, 2, 2])
    task._command_mode_total = 2
    task.command_low, task.command_high = torch.tensor(task.config.command_ranges).T
    units = torch.tensor([[0.0, 0.5, 0.5], [0.25, 0.5, 0.5], [0.5, 0.5, 0.5], [0.9, 0.5, 0.5]])
    monkeypatch.setattr(torch, "rand_like", lambda _: units)
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.zeros(4, 1))
    task._sample_commands(torch.tensor([True, True, True, True]))
    torch.testing.assert_close(
        task.commands[:, 0], torch.tensor([-1.0, -0.625, 0.25, upper * 0.8 + 0.05])
    )
    torch.testing.assert_close(task.commands[:, 1:], torch.zeros(4, 2))
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.ones(4, 1))
    task._sample_commands(torch.ones(4, dtype=torch.bool))
    torch.testing.assert_close(task.commands, torch.zeros(4, 3))


def test_hip_position_cost_changes_only_the_moving_reward_rows():
    baseline = _batch_task(terrain=False)
    treatment = _batch_task(terrain=False)
    commands = torch.tensor([[0.35, 0, 0], [0.75, 0, 0], [0.35, 0.2, 0], [0, 0, 0]])
    for task in (baseline, treatment):
        task.commands.copy_(commands)
    treatment.config = replace(treatment.config, hip_pos=0.3)
    treatment._hip_indices = (0, 3, 6, 9)
    treatment._nominal_hip_pos = torch.zeros(4)
    errors = treatment.state.joint_pos[:, treatment._hip_indices]
    expected_cost = errors.square().sum(dim=-1) * torch.tensor([0.3, 0.3, 0.15, 0.0])
    action = torch.zeros(4, 12)
    expected = baseline.step(action).reward
    actual = treatment.step(action).reward
    torch.testing.assert_close(actual, expected - expected_cost)


def test_climb_reward_preserves_flat_when_foot_hits_a_wall():
    baseline = _batch_task(terrain=True)
    treatment = _batch_task(terrain=True)
    names = ("flat", "ramp", "obstacles", "rubble")
    mask = climb_terrain_mask(torch.arange(4), names, include_rough=True)
    treatment._climb_terrain_mask = mask
    treatment._climb_posture_scales = climb_posture_scales(mask, (0.0, 0.5, 0.5))
    treatment.config = replace(treatment.config, feet_stumble=0.1, feet_stumble_climb_only=True)
    for task in (baseline, treatment):
        force = task.robot.get_links_net_contact_force()
        force[:, task.feet[0], :2] = torch.tensor([3.0, 4.0])
        task.config = replace(task.config, base_height=1.0)
    action = torch.zeros(4, 12)
    expected = baseline.step(action).reward
    actual = treatment.step(action).reward
    torch.testing.assert_close(actual[:2], expected[:2], rtol=0, atol=0)
    assert (actual[2:] < expected[2:]).all()


def test_noise_changes_only_actor_heights():
    task = _batch_task(terrain=True)
    clean_actor, clean_critic = task.observations()
    task._height_scan_noise = HeightScanNoise(
        HeightScanNoiseConfig(large_std_m=0.12), task.num_envs, task.device, seed=1
    )
    task._height_scan_noise.mode.fill_(2)
    actor, critic = task.observations()
    width = task.control.proprioceptive_size
    torch.testing.assert_close(actor[:, :width], clean_actor[:, :width])
    assert not torch.equal(actor[:, width:], clean_actor[:, width:])
    torch.testing.assert_close(critic, clean_critic)
    torch.testing.assert_close(task.observations(perturb_actor=False)[0], clean_actor)


def test_delayed_crossing_starts_between_regular_command_updates():
    task = _batch_task(terrain=True)
    eligible = torch.tensor([True, True, False, False])
    task.terrain.crossing[:2] = True
    task._terrain_entry = TerrainEntryRandomization(eligible, 3, 0.1, seed=1)
    task._terrain_entry.wait_steps[:2] = torch.tensor([1, 3])
    task._terrain_entry.offset_m[:2] = torch.tensor([0.10, -0.05])
    task.episode_steps.copy_(torch.tensor([1, 1, 1, 1]))
    task._sample_commands(torch.zeros_like(eligible))
    torch.testing.assert_close(task.commands[0], task.terrain.crossing_commands[0])
    torch.testing.assert_close(task.commands[1], torch.zeros_like(task.commands[1]))
    task.episode_steps.fill_(3)
    task._sample_commands(torch.zeros_like(eligible))
    torch.testing.assert_close(task.commands[1], task.terrain.crossing_commands[1])


def test_height_targets_stay_nominal_on_terrain_and_fast_commands():
    task = _batch_task(terrain=True)
    task.control = replace(
        task.control,
        base_height_range_m=(0.16, 0.32),
        standing_height_target_m=0.315,
    )
    task.config = replace(task.config, height_command_fraction=1.0)
    task._height_commands_m = torch.full((4,), 0.315)
    task._height_curriculum = None
    task.terrain.crossing[:2] = True
    task.commands.copy_(torch.tensor([[2.0, 0, 0], [0.2, 0, 0], [2.0, 0, 0], [0.2, 0, 0]]))
    task._sample_height_targets(torch.ones(4, dtype=torch.bool))
    torch.testing.assert_close(task.target_base_height_m[:3], torch.full((3,), 0.315))
    assert 0.16 <= task.target_base_height_m[3] <= 0.32
    assert task.target_base_height_m[3] != 0.315


def test_height_targets_mix_nominal_and_crouch_on_flat_slow_commands():
    task = _batch_task(terrain=False)
    task.control = replace(
        task.control,
        base_height_range_m=(0.16, 0.32),
        standing_height_target_m=0.315,
    )
    task.config = replace(task.config, height_command_fraction=0.5)
    task._height_commands_m = torch.full((4,), 0.315)
    task._height_curriculum = None
    task.commands.fill_(0.2)
    samples = []
    for _ in range(40):
        task._height_commands_m.fill_(0.315)
        task._sample_height_targets(torch.ones(4, dtype=torch.bool))
        samples.append(task._height_commands_m.clone())
    values = torch.cat(samples)
    assert (values == 0.315).any()
    assert (values < 0.315).any()
    assert ((values >= 0.16) & (values <= 0.32)).all()


def test_stand_still_cost_skips_joint_speed_during_height_transition():
    task = _batch_task(terrain=False)
    contact = torch.ones(4, 4, dtype=torch.bool)
    joint_vel = torch.ones(4, 12)
    base_height = torch.tensor([0.20, 0.20, 0.30, 0.31])
    target_height = torch.full((4,), 0.315)
    cost = task._stand_still_cost(contact, joint_vel, base_height, target_height)
    torch.testing.assert_close(cost[:2], torch.zeros(2))
    torch.testing.assert_close(cost[2:], torch.full((2,), 1 / 16))
    contact[0, 0] = False
    cost = task._stand_still_cost(contact, joint_vel, base_height, target_height)
    torch.testing.assert_close(cost[0], torch.tensor(0.25))


def test_invalid_height_command_selection_is_rejected():
    with pytest.raises(ValueError, match="Height command fraction"):
        VelocityTrackingConfig(height_command_fraction=1.1)
    with pytest.raises(ValueError, match="Height command speed limit"):
        VelocityTrackingConfig(height_command_max_speed_m_s=0.0)


def test_climb_reward_only_changes_fast_forward_motion_at_nominal_height():
    baseline = _batch_task(terrain=True)
    treatment = _batch_task(terrain=True)
    mask = climb_terrain_mask(torch.arange(4), ("stairs",) * 4, include_rough=True)
    treatment._climb_terrain_mask = mask
    treatment._climb_posture_scales = climb_posture_scales(mask, (1.0, 0.5, 1.0))
    treatment.config = replace(
        treatment.config,
        climb_min_forward_m_s=0.4,
        feet_stumble=0.1,
        feet_stumble_climb_only=True,
    )
    for task in (baseline, treatment):
        task.control = replace(task.control, base_height_range_m=(0.16, 0.30))
        task._height_commands_m = torch.tensor([0.27, 0.27, 0.18, 0.27])
        task.commands[:] = torch.tensor([[0.0, 0, 0], [0.4, 0, 0], [0.5, 0, 0], [0.5, 0, 0]])
        task.config = replace(task.config, base_height=1.0)
        task.robot.get_links_net_contact_force()[:, task.feet[0], 0] = 5.0
    action = torch.zeros(4, 12)
    delta = treatment.step(action).reward - baseline.step(action).reward
    expected = 0.5 * (0.35 - 0.27) ** 2 - 0.1
    torch.testing.assert_close(delta[:3], torch.zeros(3), rtol=0, atol=0)
    torch.testing.assert_close(delta[3], torch.tensor(expected))


def test_sprint_posture_cost_only_relaxes_fast_flat_motion_at_standing_height():
    baseline = _batch_task(terrain=True)
    treatment = _batch_task(terrain=True)
    for task in (baseline, treatment):
        task.control = replace(
            task.control, standing_height_target_m=0.32, base_height_range_m=(0.18, 0.32)
        )
        task._height_commands_m = torch.tensor([0.32, 0.32, 0.18, 0.32])
        task.config = replace(task.config, base_height=2.0, vertical_velocity=0.4)
        task.commands[:, 0] = torch.tensor([0.0, 1.6, 2.8, 2.8])
        task.terrain.crossing[3] = True
    treatment.config = replace(
        treatment.config,
        sprint_min_forward_m_s=1.6,
        sprint_base_height_scale=0.5,
        sprint_vertical_velocity_scale=0.25,
    )
    baseline.config = replace(baseline.config, command_hold_s=4.0)
    treatment.config = replace(treatment.config, command_hold_s=4.0)
    for task in (baseline, treatment):
        task.episode_steps.zero_()
        task.command_steps = 20
        task.robot.get_links_net_contact_force().zero_()
    state = baseline.state
    action = torch.zeros(4, 12)
    delta = treatment.step(action).reward - baseline.step(action).reward
    expected = torch.zeros(4)
    expected[1] = (state.base_pos[1, 2] - 0.32) ** 2 + 0.3 * state.base_velocity[1, 2] ** 2
    assert expected[1] > 0
    torch.testing.assert_close(delta, expected)
    for task in (baseline, treatment):
        task.commands[:, 0] = 1.0
    torch.testing.assert_close(treatment.step(action).reward, baseline.step(action).reward)


def test_mechanical_power_penalty_charges_torque_times_joint_velocity():
    baseline = _batch_task(terrain=False)
    treatment = _batch_task(terrain=False)
    forces = torch.arange(48, dtype=torch.float32).reshape(4, 12) * 0.1 - 2.0
    for task in (baseline, treatment):
        task.robot.get_dofs_control_force = lambda *args, values=forces: values
        task.robot.get_links_net_contact_force = lambda: torch.zeros(4, 5, 3)
        task.episode_steps.zero_()
        task.command_steps = 20
    treatment.config = replace(treatment.config, mechanical_power=0.5)
    action = torch.zeros(4, 12)
    joint_vel = baseline.state.joint_vel.clone()
    delta = treatment.step(action).reward - baseline.step(action).reward
    expected = (
        -0.5 * (forces * joint_vel).abs().sum(dim=-1) / baseline._velocity_reference
    )
    torch.testing.assert_close(delta, expected)


def test_joint_acceleration_penalty_charges_velocity_change():
    baseline = _batch_task(terrain=False)
    treatment = _batch_task(terrain=False)
    previous = torch.full((4, 12), 0.7)
    for task in (baseline, treatment):
        task._previous_joint_vel = previous.clone()
        task.robot.get_links_net_contact_force = lambda: torch.zeros(4, 5, 3)
        task.episode_steps.zero_()
        task.command_steps = 20
    treatment.config = replace(treatment.config, dof_acc=0.25)
    action = torch.zeros(4, 12)
    joint_vel = baseline.state.joint_vel.clone()
    delta = treatment.step(action).reward - baseline.step(action).reward
    expected = -0.25 * (
        (joint_vel - previous) / baseline._velocity_reference
    ).square().sum(dim=-1)
    torch.testing.assert_close(delta, expected)
    torch.testing.assert_close(treatment._previous_joint_vel, joint_vel)


def test_zero_diagonal_contact_disables_the_contact_bonus():
    task = _batch_task(terrain=False)
    task.commands[:] = torch.tensor([0.4, 0.0, 0.0])
    contact = torch.tensor([[True, False, False, True]]).repeat(4, 1)
    torch.testing.assert_close(task._contact_gait_reward(contact), torch.zeros(4))


def test_stall_termination_ends_a_persistent_slow_forward_row():
    task = _batch_task(terrain=False)
    task.config = replace(
        task.config,
        stall_termination_s=0.06,
        stall_speed_m_s=0.08,
        stall_min_command_m_s=0.3,
    )
    task._stall_steps = torch.zeros(4, dtype=torch.long)
    task._stall_step_limit = 3
    task._stall_terminated_count = 0
    task.commands[:] = torch.tensor([0.4, 0.0, 0.0])
    task.robot.get_links_net_contact_force = lambda: torch.zeros(4, 5, 3)
    task.episode_steps.zero_()
    task.command_steps = 20
    action = torch.zeros(4, 12)
    terminated = [task.step(action).terminated.clone() for _ in range(3)]
    assert terminated[-1][0]
    assert not terminated[-1][1:].any()
    assert task._stall_terminated_count == 1


def test_stall_termination_ignores_pure_yaw_and_stop_commands():
    for command in ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)):
        task = _batch_task(terrain=False)
        task.config = replace(
            task.config,
            stall_termination_s=0.06,
            stall_speed_m_s=0.08,
            stall_min_command_m_s=0.3,
        )
        task._stall_steps = torch.zeros(4, dtype=torch.long)
        task._stall_step_limit = 3
        task._stall_terminated_count = 0
        task.commands[:] = torch.tensor(command)
        task.robot.get_links_net_contact_force = lambda: torch.zeros(4, 5, 3)
        task.episode_steps.zero_()
        task.command_steps = 20
        action = torch.zeros(4, 12)
        for _ in range(4):
            transition = task.step(action)
        assert not transition.terminated.any()
        assert task._stall_terminated_count == 0


def test_sprint_height_relax_can_apply_only_above_the_target():
    baseline = _batch_task(terrain=False, base_z=(0.30, 0.36, 0.31, 0.35))
    relaxed = _batch_task(terrain=False, base_z=(0.30, 0.36, 0.31, 0.35))
    upward = _batch_task(terrain=False, base_z=(0.30, 0.36, 0.31, 0.35))
    for task in (baseline, relaxed, upward):
        task.control = replace(
            task.control, standing_height_target_m=0.32, base_height_range_m=(0.18, 0.32)
        )
        task._height_commands_m = torch.full((4,), 0.32)
        task.config = replace(task.config, base_height=2.0, vertical_velocity=0.0)
        task.commands[:, 0] = torch.tensor([0.0, 1.6, 2.8, 2.8])
        task.robot.get_links_net_contact_force = lambda: torch.zeros(4, 5, 3)
        task.episode_steps.zero_()
        task.command_steps = 20
    for task in (relaxed, upward):
        task.config = replace(
            task.config, sprint_min_forward_m_s=1.6, sprint_base_height_scale=0.5
        )
    upward.config = replace(upward.config, sprint_base_height_upward_only=True)
    action = torch.zeros(4, 12)
    base_reward = baseline.step(action).reward
    relaxed_delta = relaxed.step(action).reward - base_reward
    upward_delta = upward.step(action).reward - base_reward
    above = torch.tensor([False, True, False, True])
    below = torch.tensor([False, False, True, False])
    torch.testing.assert_close(upward_delta[above], relaxed_delta[above])
    torch.testing.assert_close(upward_delta[below], torch.zeros(1))
    assert relaxed_delta[below].item() > 0


def test_maneuver_honors_terrain_entry_and_updates_bootstrap_commands():
    task = _batch_task(terrain=True)
    eligible = torch.tensor([True, False, False, False])
    task.terrain.crossing[:2] = True
    task.terrain.crossing_commands[:2] = torch.tensor([0.5, 0.0, 0.0])
    task._terrain_maneuvers = TerrainManeuvers(eligible, 1.0, 0.04, task.control.period_s, 3)
    task._terrain_maneuvers.reset(torch.ones_like(eligible))
    task.commands[:2] = task.terrain.crossing_commands[:2]
    task.command_steps = 10

    transition = task.step(torch.zeros(4, 12))

    assert not transition.terminated[0] and not transition.truncated[0]
    torch.testing.assert_close(task.commands[0], torch.zeros(3))
    torch.testing.assert_close(task.commands[1], task.terrain.crossing_commands[1])
    torch.testing.assert_close(transition.next_critic_obs[0, :3], torch.zeros(3))
    torch.testing.assert_close(task.observations()[0][0, :3], torch.zeros(3))


def test_maneuver_waits_until_the_existing_crossing_pause_finishes():
    task = _batch_task(terrain=True)
    eligible = torch.tensor([True, False, False, False])
    task.terrain.crossing[0] = True
    task._terrain_maneuvers = TerrainManeuvers(eligible, 1.0, 0.04, task.control.period_s, 3)
    task._terrain_maneuvers.reset(torch.ones_like(eligible))
    task.crossing_pause_steps = 2
    task.episode_steps[0] = 2
    task._sample_commands(torch.zeros_like(eligible))
    assert task._terrain_maneuvers.start_step[0] == -1
    torch.testing.assert_close(task.commands[0], torch.zeros(3))
    task.episode_steps[0] = 4
    task._sample_commands(torch.zeros_like(eligible))
    assert task._terrain_maneuvers.start_step[0] == 4


def test_maneuver_waits_for_randomized_entry_before_starting():
    task = _batch_task(terrain=True)
    eligible = torch.tensor([True, False, False, False])
    task.terrain.crossing[0] = True
    task._terrain_entry = TerrainEntryRandomization(eligible, 3, 0.0, seed=1)
    task._terrain_entry.wait_steps[0] = 3
    task._terrain_maneuvers = TerrainManeuvers(eligible, 1.0, 0.04, task.control.period_s, 3)
    task._terrain_maneuvers.reset(torch.ones_like(eligible))
    task.episode_steps[0] = 2
    task._sample_commands(torch.zeros_like(eligible))
    assert task._terrain_maneuvers.start_step[0] == -1
    torch.testing.assert_close(task.commands[0], torch.zeros(3))
    task.episode_steps[0] = 3
    task._sample_commands(torch.zeros_like(eligible))
    assert task._terrain_maneuvers.start_step[0] == 3


def test_maneuver_stop_sets_the_configured_hold_steps():
    eligible = torch.tensor([True])
    course = torch.tensor([[0.5, 0.0, 0.0]])
    maneuvers = TerrainManeuvers(eligible, 1.0, 0.0, 0.02, 1, stop_s=0.4)
    maneuvers.reset(eligible)
    assert maneuvers.stop_steps == 20
    start = 5
    hold = maneuvers.commands(course, torch.tensor([start]), torch.ones(1))
    torch.testing.assert_close(hold, torch.zeros(1, 3))
    last_hold = maneuvers.commands(
        course, torch.tensor([start + maneuvers.stop_steps - 1]), torch.ones(1)
    )
    torch.testing.assert_close(last_hold, torch.zeros(1, 3))
    sign = maneuvers.first_turn
    first_turn = maneuvers.commands(
        course, torch.tensor([start + maneuvers.stop_steps]), torch.ones(1)
    )
    torch.testing.assert_close(
        first_turn, torch.stack((0.8 * course[:, 0], 0.10 * sign, 0.30 * sign), dim=-1)
    )


def test_maneuver_sequence_is_seeded_bounded_and_reset_per_episode():
    eligible = torch.tensor([True, False, True])
    course = torch.tensor([[1.0, 0, 0], [0.5, 0, 0], [0.4, 0, 0]])
    schedule = TerrainManeuvers(eligible, 1.0, 0.9, 0.2, 1)
    duplicate = TerrainManeuvers(eligible, 1.0, 0.9, 0.2, 1)
    for candidate in (schedule, duplicate):
        candidate.reset(torch.ones_like(eligible))
    sampled_phases = []
    torch.testing.assert_close(schedule.first_turn, duplicate.first_turn)
    before_entry = schedule.commands(course, torch.full((3,), 3), torch.full((3,), 0.8))
    torch.testing.assert_close(before_entry, course)

    def command(step):
        commands = schedule.commands(course, torch.full((3,), step), torch.ones(3))
        sampled_phases.append(schedule.phase.clone())
        return commands

    entering = command(5)
    torch.testing.assert_close(entering[eligible], torch.zeros(2, 3))
    torch.testing.assert_close(entering[~eligible], course[~eligible])
    first = command(5 + schedule.stop_steps)
    second = command(5 + schedule.stop_steps + schedule.turn_steps)
    torch.testing.assert_close(first[eligible, 0], torch.tensor([0.8, 0.32]))
    torch.testing.assert_close(second[eligible, 0], torch.tensor([1.0, 0.48]))
    torch.testing.assert_close(first[eligible, 1:], -second[eligible, 1:])
    torch.testing.assert_close(command(5 + schedule.stop_steps + 2 * schedule.turn_steps), course)
    schedule.reset(torch.tensor([True, False, False]))
    assert schedule.start_step.tolist() == [-1, -1, 5]
    torch.testing.assert_close(
        schedule.commands(course, torch.tensor([0, 20, 20]), torch.ones(3)), course
    )
    counts = maneuver_step_counts(
        torch.stack(sampled_phases), torch.tensor([1, 0, 1]), ("flat", "rough")
    )
    assert counts == {
        "flat": {"stop": 0, "first_turn": 0, "second_turn": 0, "resumed": 0},
        "rough": {"stop": 2, "first_turn": 2, "second_turn": 2, "resumed": 2},
    }


def test_slip_cost_uses_consecutive_support_and_clears_on_reset():
    control = _batch_task(terrain=False)
    test = _batch_task(terrain=False)
    test.config = replace(test.config, foot_slip=0.5)
    test._previous_foot_support = torch.zeros(4, 4, dtype=torch.bool)
    test._previous_foot_support[:, 0] = True
    positions = torch.zeros(4, 4, 3)
    test._foot_spheres = tuple(
        SimpleNamespace(get_pos=lambda i=i: positions[:, i]) for i in range(4)
    )

    for task in (control, test):
        force = task.robot.get_links_net_contact_force()
        force[:, 1:3, 2] = 2.0
    test.scene.step = lambda: positions.add_(0.02 * torch.tensor([1.0, 0.0, 0.0]))
    action = torch.zeros(4, 12)
    base = control.step(action)
    trial = test.step(action)

    torch.testing.assert_close(trial.reward, base.reward - 0.5)
    assert test._previous_foot_support.tolist() == [
        [True, True, False, False],
        [True, True, False, False],
        [False, False, False, False],
        [False, False, False, False],
    ]


def test_lateral_stance_cost_resets_when_support_or_lateral_command_ends():
    control = _batch_task(terrain=False)
    trial = _batch_task(terrain=False)
    trial.config = replace(trial.config, lateral_stance_penalty=0.3)
    trial._lateral_stance_time_s = torch.full((4, 4), 0.53)
    for task in (control, trial):
        task.commands[1] = torch.tensor([0.0, 0.0, 0.4])
        task.robot.get_links_net_contact_force()[:, 1:3, 2] = 2.0
    action = torch.zeros(4, 12)
    baseline = control.step(action)
    penalized = trial.step(action)

    torch.testing.assert_close(
        penalized.reward, baseline.reward - torch.tensor([0.12, 0, 0.12, 0.12])
    )
    torch.testing.assert_close(
        trial._lateral_stance_time_s,
        torch.tensor([[0.55, 0.55, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    )


@pytest.mark.parametrize(
    ("other_commands", "crossing"),
    [(((0.0, 0.0, 0.4), (0.2, 0.0, -0.4)), True), (((0.0, 0.0, 0.29), (0.0, 0.0, 0.0)), False)],
)
def test_pure_yaw_stance_cost_only_changes_eligible_turns(other_commands, crossing):
    control = _batch_task(terrain=True)
    trial = _batch_task(terrain=True)
    for task, enabled in ((control, False), (trial, True)):
        task.config = replace(
            task.config,
            lateral_stance_penalty=0.3,
            pure_yaw_stance_min_rad_s=0.3,
            penalize_pure_yaw_stance=enabled,
        )
        task._lateral_stance_time_s = torch.full((4, 4), 0.53)
        task._pure_yaw_stance_time_s = torch.full((4, 4), 0.53)
        task._pure_yaw_command_steps = torch.zeros(2, dtype=torch.long)
        task._pure_yaw_overlong_steps = torch.zeros(2, 4, dtype=torch.long)
        task._pure_yaw_velocity_sums = torch.zeros(2, 2)
        task.commands[:] = torch.tensor([(0.0, 0.0, 0.4), (0.0, 0.0, -0.3), *other_commands])
        task.terrain.crossing[2] = crossing
        task.robot.get_links_net_contact_force()[:, (2, 3), 2] = 2.0
    action = torch.zeros(4, 12)
    baseline = control.step(action)
    penalized = trial.step(action)

    torch.testing.assert_close(
        penalized.reward, baseline.reward - torch.tensor([0.12, 0.12, 0.0, 0.0])
    )
    torch.testing.assert_close(trial._lateral_stance_time_s, torch.zeros(4, 4))
    torch.testing.assert_close(
        trial._pure_yaw_stance_time_s,
        torch.tensor([[0, 0.55, 0.55, 0], [0, 0.55, 0.55, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    )
    expected = {"command_steps": 1, "overlong_support_steps": [0, 1, 1, 0]}
    assert (
        control.pure_yaw_stance_metrics()
        == trial.pure_yaw_stance_metrics()
        == {
            "left": {
                **expected,
                "mean_command_wz_rad_s": pytest.approx(0.40),
                "mean_measured_wz_rad_s": pytest.approx(0.06),
            },
            "right": {
                **expected,
                "mean_command_wz_rad_s": pytest.approx(-0.30),
                "mean_measured_wz_rad_s": pytest.approx(0.15),
            },
        }
    )


def test_stop_yaw_scale_only_applies_when_all_command_axes_are_zero():
    control = _batch_task(terrain=False)
    trial = _batch_task(terrain=False)
    control.config = replace(control.config, tracking_yaw=0.4, stop_linear_error_scale=0.025)
    trial.config = replace(control.config, stop_yaw_error_scale=0.025)
    for task in (control, trial):
        task.commands[0].zero_()
        task.commands[1] = torch.tensor([0.0, 0.0, 0.4])
        task.commands[2] = torch.tensor([0.5, 0.0, 0.0])
    yaw_error_sq = trial.state.base_omega[0, 2].square()
    expected = 0.4 * (torch.exp(-yaw_error_sq / 0.025) - torch.exp(-yaw_error_sq / 0.25))
    action = torch.zeros(4, 12)
    baseline, penalized = control.step(action), trial.step(action)
    delta = torch.zeros(4)
    delta[0] = expected
    torch.testing.assert_close(penalized.reward - baseline.reward, delta)


def _final_critic(task, action):
    previous_action = task.previous_action
    task.previous_action = action
    _, expected = task.observations()
    task.previous_action = previous_action
    return expected


def _observe_sampling(task, monkeypatch):
    requested_masks = []
    sample_commands = task._sample_commands

    def record(mask):
        requested_masks.append(mask.clone())
        sample_commands(mask)

    monkeypatch.setattr(task, "_sample_commands", record)
    torch.manual_seed(17)
    expected_rng = torch.Generator().set_state(torch.get_rng_state())
    torch.rand(task.commands.shape, generator=expected_rng)
    return requested_masks, expected_rng


@pytest.mark.parametrize("terrain", [False, True])
def test_bootstrap_uses_next_command_but_keeps_ended_rows_pre_reset(monkeypatch, terrain):
    task = _batch_task(terrain=terrain)
    action = torch.linspace(-0.5, 0.5, 48).reshape(4, 12)
    final_critic = _final_critic(task, action)
    old_commands = task.commands.clone()
    expected_reward = torch.exp(
        -(task.state.base_velocity[:, :2] - old_commands[:, :2]).square().sum(-1) / 0.25
    )
    requested_masks, expected_rng = _observe_sampling(task, monkeypatch)

    outcome = task.step(action)
    _, actual_next_critic = task.observations()

    assert outcome.terminated.tolist() == [False, False, False, True]
    assert outcome.truncated.tolist() == [False, False, True, False]
    assert not torch.equal(task.commands[0], old_commands[0])
    torch.testing.assert_close(task.commands[1], old_commands[1])
    # Continuing rows must bootstrap the exact next critic observation, including
    # scaled commands, proprioception, previous actions, and privileged channels.
    torch.testing.assert_close(outcome.next_critic_obs[:2], actual_next_critic[:2])
    torch.testing.assert_close(outcome.next_critic_obs[2], final_critic[2])
    assert not torch.equal(actual_next_critic[2], final_critic[2])
    torch.testing.assert_close(outcome.next_critic_obs[3], torch.zeros_like(final_critic[3]))
    torch.testing.assert_close(outcome.reward, expected_reward)
    assert len(requested_masks) == 1
    assert requested_masks[0].tolist() == [True, False, True, True]
    assert torch.equal(torch.get_rng_state(), expected_rng.get_state())


def test_crossing_pause_resamples_its_expanded_mask_without_changing_terminal_targets(monkeypatch):
    task = _batch_task(terrain=True)
    task.terrain.crossing.fill_(True)
    task.crossing_pause_steps = 1
    task.episode_steps[:] = torch.tensor([2, 1, 3, 3])
    task.commands[:] = torch.tensor(
        [[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.0, 0.0]]
    )
    action = torch.zeros(4, 12)
    final_critic = _final_critic(task, action)
    requested_masks, expected_rng = _observe_sampling(task, monkeypatch)

    outcome = task.step(action)
    _, actual_next_critic = task.observations()

    # Row 0 exits its pause off the periodic resampling boundary. Row 1 enters
    # the pause; ended rows reset before their new episode's command is sampled.
    torch.testing.assert_close(task.commands[:, 0], torch.tensor([0.6, 0.0, 0.6, 0.6]))
    torch.testing.assert_close(outcome.next_critic_obs[:2], actual_next_critic[:2])
    torch.testing.assert_close(outcome.next_critic_obs[2], final_critic[2])
    torch.testing.assert_close(outcome.next_critic_obs[3], torch.zeros_like(final_critic[3]))
    assert len(requested_masks) == 1
    assert requested_masks[0].tolist() == [False, True, True, True]
    assert torch.equal(torch.get_rng_state(), expected_rng.get_state())
