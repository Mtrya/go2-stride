from dataclasses import replace

import pytest
import torch

from go2_stride.genesis.speed_curriculum import (
    ForwardSpeedCurriculum,
    ForwardSpeedCurriculumConfig,
)


def _curriculum(**overrides) -> ForwardSpeedCurriculum:
    config = replace(ForwardSpeedCurriculumConfig(), **overrides)
    return ForwardSpeedCurriculum(
        config,
        ceiling_m_s=3.5,
        num_envs=2,
        period_s=0.02,
        device=torch.device("cpu"),
    )


def test_promotes_when_the_top_band_tracks_below_the_error_threshold() -> None:
    curriculum = _curriculum(initial_m_s=2.0, step_m_s=0.2, window_updates=2, settle_s=0.02)
    active = torch.ones(2, dtype=torch.bool)
    curriculum.command_changed(active)

    commands = torch.tensor([2.0, 1.9])
    velocity = torch.tensor([2.05, 1.95])
    curriculum.record(commands, velocity, active)
    curriculum.set_update(1)
    assert not curriculum.promoted
    assert curriculum.high_m_s == pytest.approx(2.0)

    curriculum.record(commands, velocity, active)
    curriculum.set_update(2)
    assert curriculum.promoted
    assert curriculum.high_m_s == pytest.approx(2.2)
    assert curriculum.window_rmse_m_s == pytest.approx(0.05)


def test_ignores_unsettled_samples_and_commands_below_the_top_band() -> None:
    curriculum = _curriculum(window_updates=1, settle_s=0.04)
    active = torch.ones(2, dtype=torch.bool)
    curriculum.command_changed(active)

    curriculum.record(torch.tensor([2.0, 2.0]), torch.tensor([2.5, 2.5]), active)
    curriculum.set_update(1)
    assert not curriculum.promoted
    assert curriculum.window_rmse_m_s is None

    curriculum.record(torch.tensor([1.0, 0.5]), torch.tensor([1.5, 1.0]), active)
    curriculum.set_update(2)
    assert not curriculum.promoted
    assert curriculum.window_rmse_m_s is None


def test_promotes_when_the_top_band_improves_even_above_the_threshold() -> None:
    curriculum = _curriculum(window_updates=1, settle_s=0.02)
    active = torch.ones(2, dtype=torch.bool)
    curriculum.command_changed(active)

    curriculum.record(torch.tensor([2.0, 2.0]), torch.tensor([2.5, 2.5]), active)
    curriculum.set_update(1)
    assert not curriculum.promoted
    assert curriculum.window_rmse_m_s == pytest.approx(0.5)

    curriculum.record(torch.tensor([2.0, 2.0]), torch.tensor([2.44, 2.44]), active)
    curriculum.set_update(2)
    assert curriculum.promoted
    assert curriculum.high_m_s == pytest.approx(2.2)
    assert curriculum.previous_window_rmse_m_s == pytest.approx(0.5)
    assert curriculum.window_rmse_m_s == pytest.approx(0.44)


def test_stops_promoting_at_the_configured_ceiling() -> None:
    curriculum = _curriculum(
        initial_m_s=2.0, step_m_s=0.2, max_m_s=2.1, window_updates=1, settle_s=0.02
    )
    active = torch.ones(2, dtype=torch.bool)
    curriculum.command_changed(active)

    for update in range(1, 4):
        curriculum.record(torch.tensor([2.0, 2.0]), torch.tensor([2.0, 2.0]), active)
        curriculum.set_update(update)
        assert curriculum.high_m_s <= 2.1 + 1e-9

    assert curriculum.high_m_s == pytest.approx(2.1)
    assert curriculum.ceiling_m_s == pytest.approx(2.1)


def test_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="improvement fraction"):
        ForwardSpeedCurriculumConfig(improvement_fraction=1.0)
    with pytest.raises(ValueError, match="must start at or below its ceiling"):
        ForwardSpeedCurriculum(
            ForwardSpeedCurriculumConfig(initial_m_s=3.5),
            ceiling_m_s=3.0,
            num_envs=1,
            period_s=0.02,
            device=torch.device("cpu"),
        )


def test_forward_speed_curriculum_bounds_flat_forward_sampling() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.interface import ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            4,
            ControlConfig(forward_speed_limit_m_s=3.5),
            VelocityTrackingConfig(
                command_ranges=((-1.0, 3.5), (0.0, 0.0), (0.0, 0.0)),
                forward_speed_curriculum=ForwardSpeedCurriculumConfig(initial_m_s=2.0),
            ),
        )
        every_env = torch.ones(4, dtype=torch.bool)
        for _ in range(40):
            env._sample_commands(every_env)
        assert float(env.commands[:, 0].max()) <= 2.0 + 1e-5

        env._speed_curriculum.high_m_s = 3.5
        for _ in range(40):
            env._sample_commands(every_env)
        assert float(env.commands[:, 0].max()) > 3.0
    finally:
        gs.destroy()
