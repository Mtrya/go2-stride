import pytest
import torch

from go2_stride.genesis.flight_phase import FlightPhaseTracker


def _tracker(**overrides) -> FlightPhaseTracker:
    options = dict(
        weight=0.5,
        min_flight_s=0.06,
        period_s=0.02,
        num_envs=1,
        device=torch.device("cpu"),
    )
    options.update(overrides)
    return FlightPhaseTracker(**options)


def test_rewards_only_after_the_minimum_flight_duration() -> None:
    tracker = _tracker()
    moving = torch.ones(1, dtype=torch.bool)
    rewards = [
        float(tracker.reward(torch.tensor(count), moving)) for count in (0, 0, 0, 1, 0, 0, 0)
    ]
    assert rewards == pytest.approx([0, 0, 0.5, 0, 0, 0, 0.5])
    metrics = tracker.metrics()
    assert metrics["min_flight_s"] == pytest.approx(0.06)
    assert metrics["longest_flight_s"] == pytest.approx(0.06)
    assert metrics["rewarded_steps"] == 2


def test_moving_gate_resets_the_airborne_streak() -> None:
    tracker = _tracker()
    stationary = torch.zeros(1, dtype=torch.bool)
    moving = torch.ones(1, dtype=torch.bool)
    no_contact = torch.tensor(0)
    for _ in range(2):
        assert float(tracker.reward(no_contact, stationary)) == 0
    assert int(tracker.steps) == 0

    assert float(tracker.reward(no_contact, moving)) == 0
    assert float(tracker.reward(no_contact, moving)) == 0
    assert float(tracker.reward(no_contact, moving)) == pytest.approx(0.5)


def test_reset_clears_the_active_streak() -> None:
    tracker = _tracker()
    moving = torch.ones(1, dtype=torch.bool)
    no_contact = torch.tensor(0)
    tracker.reward(no_contact, moving)
    tracker.reward(no_contact, moving)
    tracker.reset(torch.ones(1, dtype=torch.bool))
    assert int(tracker.steps) == 0
    assert float(tracker.reward(no_contact, moving)) == 0


def test_rejects_invalid_weights_and_durations() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        _tracker(weight=-0.1)
    with pytest.raises(ValueError, match="positive"):
        _tracker(min_flight_s=0)
