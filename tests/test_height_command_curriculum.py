import json

import pytest
import torch

from go2_stride.genesis.env import VelocityTrackingConfig
from go2_stride.genesis.height_curriculum import (
    HeightCommandCurriculum,
    HeightCommandCurriculumConfig,
)


def _curriculum(**config) -> HeightCommandCurriculum:
    return HeightCommandCurriculum(
        HeightCommandCurriculumConfig(**config),
        standing_target_m=0.315,
        range_m=(0.16, 0.32),
        num_envs=2,
        period_s=0.02,
        device="cpu",
    )


@pytest.mark.parametrize(
    "config",
    [
        {"step_m": 0.0},
        {"promotion_error_m": -0.01},
        {"settle_s": float("nan")},
        {"window_updates": 0},
        {"window_updates": 2.5},
        {"initial_low_m": 0.0},
    ],
)
def test_invalid_curriculum_settings_are_rejected(config) -> None:
    with pytest.raises(ValueError, match="curriculum"):
        HeightCommandCurriculumConfig(**config)


def test_band_starts_around_the_standing_target_and_inside_the_range() -> None:
    # The control range ends at 0.32 m, so the upper half of the band is clipped.
    assert _curriculum().bounds_m == (0.295, 0.32)
    assert _curriculum(initial_half_width_m=0.1).bounds_m == (0.215, 0.32)
    assert _curriculum(initial_low_m=0.26, initial_high_m=0.32).bounds_m == (0.26, 0.32)
    with pytest.raises(ValueError, match="contain the standing target"):
        _curriculum(initial_low_m=0.4)
    with pytest.raises(ValueError, match="within the control range"):
        _curriculum(initial_high_m=0.2)


def test_window_error_decides_promotion_and_the_range_bounds_stop_it() -> None:
    curriculum = _curriculum(promotion_error_m=0.03, window_updates=2, step_m=0.02, settle_s=0.06)

    def run_window(errors, update):
        for _ in range(5):
            curriculum.record(torch.full((2,), errors))
        curriculum.set_update(update)

    # A window is only judged at its end; one update is not enough.
    run_window(0.05, update=1)
    assert curriculum.promoted is False
    assert curriculum.metrics()["window_error_m"] is None

    # Errors above the threshold leave the band alone.
    run_window(0.05, update=2)
    assert curriculum.promoted is False
    assert curriculum.metrics()["window_error_m"] == pytest.approx(0.05)
    assert curriculum.bounds_m == (0.295, 0.32)

    # Settled errors below the threshold widen both ends by one step.
    for _ in range(3):
        curriculum.record(torch.zeros(2))
    run_window(0.0, update=4)
    assert curriculum.promoted is True
    assert curriculum.metrics()["window_error_m"] == 0.0
    assert curriculum.bounds_m == (0.275, 0.32)

    # An empty window cannot promote and keeps the band.
    curriculum.set_update(6)
    assert curriculum.promoted is False
    assert curriculum.metrics()["window_error_m"] is None
    assert curriculum.bounds_m == (0.275, 0.32)

    # The lower end stops at the floor after enough good windows.
    for update in (8, 10, 12, 14, 16, 18, 20):
        for _ in range(5):
            curriculum.record(torch.zeros(2))
        curriculum.set_update(update)
    assert curriculum.bounds_m == (0.16, 0.32)


def test_steps_right_after_a_command_change_are_not_counted() -> None:
    curriculum = _curriculum(window_updates=1, settle_s=0.06, promotion_error_m=0.03)

    # Both counters start at zero, so the first 0.06 s of every episode is unsettled too.
    for _ in range(3):
        curriculum.record(torch.tensor([0.0, 0.0]))
    curriculum.command_changed(torch.tensor([True, False]))
    curriculum.record(torch.tensor([9.0, 0.01]))
    curriculum.record(torch.tensor([9.0, 0.01]))
    curriculum.record(torch.tensor([0.0, 0.01]))
    curriculum.set_update(1)

    # Counted samples: 2 + 1 + 1 + 2; the two large transition errors are left out.
    assert curriculum.metrics()["window_error_m"] == pytest.approx(0.03 / 6)
    assert curriculum.promoted is True


def test_environment_config_accepts_a_nested_table_and_validates_it() -> None:
    config = VelocityTrackingConfig(height_command_curriculum={"step_m": 0.03, "window_updates": 5})
    assert config.height_command_curriculum.step_m == 0.03
    assert config.height_command_curriculum.window_updates == 5
    assert VelocityTrackingConfig().height_command_curriculum is None
    with pytest.raises(ValueError, match="curriculum"):
        VelocityTrackingConfig(height_command_curriculum={"window_updates": 0})


def test_curriculum_needs_a_height_range() -> None:
    pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking
    from go2_stride.interface import ControlConfig

    with pytest.raises(ValueError, match="needs a base height range"):
        Go2VelocityTracking(
            2,
            ControlConfig(),
            VelocityTrackingConfig(
                height_command_curriculum={"window_updates": 1},
                command_mode_weights=(0, 0, 0, 1, 0),
            ),
        )


def test_sampled_heights_stay_inside_the_current_band() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking
    from go2_stride.interface import ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            64,
            ControlConfig(base_height_range_m=(0.16, 0.32), standing_height_target_m=0.315),
            VelocityTrackingConfig(
                height_command_curriculum={"initial_half_width_m": 0.02},
                command_mode_weights=(0, 0, 0, 1, 0),
            ),
        )
        torch.manual_seed(3)
        for _ in range(5):
            env._sample_commands(torch.ones(64, dtype=torch.bool))
        heights = env.target_base_height_m
        assert heights.min() >= 0.295 and heights.max() <= 0.32
        assert heights.max() - heights.min() > 0.02  # the whole band is in use

        # The environment reports the band the sampler is using.
        metrics = env.height_command_curriculum_metrics()
        assert (metrics["low_m"], metrics["high_m"]) == (0.295, 0.32)
        assert metrics["promoted"] is False
    finally:
        gs.destroy()


def test_without_a_curriculum_heights_cover_the_whole_control_range() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking
    from go2_stride.interface import ControlConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            64,
            ControlConfig(base_height_range_m=(0.16, 0.32), standing_height_target_m=0.315),
            VelocityTrackingConfig(command_mode_weights=(0, 0, 0, 1, 0)),
        )
        torch.manual_seed(3)
        for _ in range(5):
            env._sample_commands(torch.ones(64, dtype=torch.bool))
        heights = env.target_base_height_m
        assert heights.min() < 0.18 and heights.max() > 0.30  # far outside the starting band
        assert heights.min() >= 0.16 and heights.max() <= 0.32
        assert env.height_command_curriculum_metrics() is None
    finally:
        gs.destroy()


def test_trainer_logs_the_height_command_curriculum(tmp_path) -> None:
    pytest.importorskip("genesis")
    from go2_stride.genesis.train import main as train

    recipe = tmp_path / "curriculum.toml"
    recipe.write_text(
        """[training]
num_envs = 4
iterations = 3
rollout_steps = 8

[environment]
command_mode_weights = [0, 0, 0, 1, 0]
height_command_fraction = 1.0
height_command_curriculum = { window_updates = 1, promotion_error_m = 1.0, step_m = 0.01 }

[control]
base_height_range_m = [0.16, 0.32]
standing_height_target_m = 0.315
standing_spawn_height_m = 0.34
"""
    )
    output = tmp_path / "training"
    assert train(["--device", "cpu", "--config", str(recipe), "--output", str(output)]) == 0

    provenance = json.loads((output / "config.json").read_text())
    assert provenance["environment"]["height_command_curriculum"]["window_updates"] == 1
    logs = (output / "training.jsonl").read_text().splitlines()
    logged = [json.loads(line)["height_command_curriculum"] for line in logs]
    band = {"low_m": 0.295, "high_m": 0.32}
    # No window has ended during the first update.
    assert logged[0] == band | {"window_error_m": None, "promoted": False}
    # The default 0.3 s settle time is 15 control steps, so the first window of 8 steps
    # holds no settled sample: nothing is judged and the band stays put.
    assert logged[1] == band | {"window_error_m": None, "promoted": False}
    # The second window reaches settled steps. A fresh policy stands within 1 m of any
    # target in the band, so the loose threshold widens the band downwards.
    assert logged[2]["promoted"] is True
    assert (logged[2]["low_m"], logged[2]["high_m"]) == (0.285, 0.32)
    assert 0.0 <= logged[2]["window_error_m"] < 1.0


def test_record_only_counts_active_crouch_samples_when_masked() -> None:
    masked = _curriculum(promotion_error_m=0.03, window_updates=1, settle_s=0.02)
    active = torch.tensor([True, False])
    for _ in range(5):
        masked.record(torch.tensor([0.10, 0.0]), active)
    masked.set_update(1)
    assert masked.metrics()["window_error_m"] == pytest.approx(0.10)

    diluted = _curriculum(promotion_error_m=0.03, window_updates=1, settle_s=0.02)
    for _ in range(5):
        diluted.record(torch.tensor([0.10, 0.0]))
    diluted.set_update(1)
    assert diluted.metrics()["window_error_m"] == pytest.approx(0.05)
