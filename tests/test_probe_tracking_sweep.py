import csv
import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from go2_stride.interface import ControlConfig
from go2_stride.mujoco.eval import CommandSegment, FootSample, evaluate_policy_in_mujoco
from go2_stride.rl.policy import ActorCritic, save_policy

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture
def sweep(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("probe_tracking_sweep")


def _samples(steps, *, command, measured):
    return [
        dict(
            cmd_vx_m_s=command,
            cmd_vy_m_s=0.0,
            cmd_wz_rad_s=0.0,
            meas_vx_m_s=measured,
            meas_vy_m_s=0.0,
            meas_wz_rad_s=0.0,
            base_x_m=0.0,
            base_y_m=0.0,
            base_z_m=0.34,
            proj_gravity_z=-1.0,
            cmd_base_height_m=0.315,
            meas_base_height_m=0.34,
        )
        for index in range(steps)
    ]


def _motion(sweep, steps, period_s=0.02):
    return [
        sweep.MotionSample(
            sim_time_s=period_s * (index + 1),
            joint_speed_rms_rad_s=0.0,
            roll_rate_rad_s=0.0,
            pitch_rate_rad_s=0.0,
            nonfoot_terrain_contact=False,
            joints_at_limit=0,
            actuator_torque_nm=(0.0,) * 12,
            hip_abduction_rad=(0.0,) * 4,
        )
        for index in range(steps)
    ]


def test_touchdown_credit_matches_the_training_rule(sweep) -> None:
    # Foot 0 is airborne 0.4 s and foot 1 for 0.3 s: both reach the 0.18 cap when they
    # land at step 4. Foot 2 is airborne 0.1 s and earns 0.02, twice.
    contact = np.array(
        [
            [False, True, True, True],
            [False, False, True, True],
            [False, False, True, True],
            [False, False, False, True],
            [True, True, True, True],
            [True, True, False, True],
            [True, True, True, True],
        ]
    )
    credit = sweep.touchdown_credit(contact, period_s=0.1)

    assert credit[:4].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert credit[4] == pytest.approx(0.38)
    assert credit[5] == 0.0
    assert credit[6] == pytest.approx(0.02)

    # A 0.04 s hop stays below the 0.08 s minimum, and an open swing earns nothing.
    short = np.array([[True] * 4, [True, False, True, True], [True, False, True, True]])
    assert sweep.touchdown_credit(short, period_s=0.02).tolist() == [0.0, 0.0, 0.0]


def test_gait_metrics_count_only_complete_swings(sweep) -> None:
    period_s = 0.1
    contact = np.ones((10, 4), dtype=bool)
    contact[2:5, 0] = False  # FL swings for 0.3 s and lands
    contact[7:, 1] = False  # FR leaves the ground and never lands inside the window
    clearance = np.full((10, 4), np.nan)
    clearance[2:5, 0] = [0.01, 0.03, 0.02]

    metrics = sweep.gait_metrics(contact, clearance, period_s)

    assert metrics["swing_s"] == pytest.approx(0.3)
    assert metrics["swing_clearance_mm"] == pytest.approx(20.0)
    assert metrics["touchdowns_per_foot_hz"] == pytest.approx(1 / (4 * 1.0))
    assert metrics["duty_fraction"] == pytest.approx((40 - 3 - 3) / 40)
    assert metrics["four_foot_air_fraction"] == 0.0


def test_reward_terms_price_a_steady_overspeed_and_a_high_stance(sweep) -> None:
    control = ControlConfig(base_height_range_m=(0.17, 0.32), standing_height_target_m=0.315)
    config = sweep.VelocityTrackingConfig(
        tracking_linear=2.0,
        tracking_yaw=1.0,
        base_height=3.0,
        stand_still=0.8,
        hip_pos=0.4,
        diagonal_contact=0.1,
    )
    # 2 s at rest, then 1 s commanded 0.4 m/s while moving at 0.6 m/s and standing high.
    samples = [
        sweep.TrajectorySample(
            **_samples(
                1, command=0.0 if index < 100 else 0.4, measured=0.0 if index < 100 else 0.6
            )[0],
            sim_time_s=0.02 * (index + 1),
        )
        for index in range(150)
    ]
    contact = np.ones((150, 4), dtype=bool)
    for index in range(100, 150):  # the moving window trots: 0.2 s swings on diagonal pairs
        phase = ((index - 100) // 10) % 2
        contact[index] = [phase == 0, phase == 1, phase == 1, phase == 0]
    motion = _motion(sweep, 150)

    terms = sweep.reward_terms(samples, contact, motion, config, control, np.full(12, 23.7))

    moving = slice(100, 150)
    assert terms["tracking_linear"][moving].mean() == pytest.approx(2.0 * np.exp(-(0.2**2) / 0.25))
    assert terms["base_height"][moving].mean() == pytest.approx(-3.0 * 0.025**2)
    assert terms["diagonal_contact"][moving].mean() == pytest.approx(0.1)
    assert terms["diagonal_contact"][:100].sum() == pytest.approx(0.0)
    assert terms["stand_still"][5] == pytest.approx(0.0)  # before the 0.24 s delay
    assert terms["stand_still"][:100].sum() == pytest.approx(0.0)  # four feet down, joints still
    # Four pair landings inside the window earn (0.2 - 0.08) each for two feet.
    assert terms["foot_air_time"][moving].sum() == pytest.approx(0.4 * 4 * 2 * 0.12)
    assert terms["foot_air_time"][:100].sum() == pytest.approx(0.0)
    assert set(terms) == set(sweep.TERM_NAMES)


def test_reward_terms_reject_misaligned_samples(sweep) -> None:
    samples = [
        sweep.TrajectorySample(**fields, sim_time_s=0.02 * (index + 1))
        for index, fields in enumerate(_samples(3, command=0, measured=0))
    ]

    with pytest.raises(ValueError, match="align step by step"):
        sweep.reward_terms(
            samples,
            np.ones((2, 4), dtype=bool),
            _motion(sweep, 3),
            sweep.VelocityTrackingConfig(),
            ControlConfig(),
            np.full(12, 23.7),
        )


def test_load_reward_config_reads_toml_and_run_json(sweep, tmp_path) -> None:
    (tmp_path / "run.toml").write_text(
        "[environment]\ntracking_linear = 2.0\nbase_height = 3.0\n", encoding="utf-8"
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"environment": {"tracking_linear": 2.0, "base_height": 3.0}}),
        encoding="utf-8",
    )

    for name in ("run.toml", "config.json"):
        config = sweep.load_reward_config(tmp_path / name)
        assert config.tracking_linear == 2.0
        assert config.base_height == 3.0


def test_run_sweep_writes_one_row_per_command_and_window(sweep, tmp_path) -> None:
    checkpoint = tmp_path / "policy.pt"
    save_policy(checkpoint, ActorCritic(), ControlConfig())
    output = tmp_path / "out"

    report = sweep.run_sweep(
        checkpoint,
        sweep.VelocityTrackingConfig(),
        output,
        commands=(0.0, 0.3),
        settle_s=0.2,
        hold_s=2.5,
    )

    rows = list(csv.DictReader((output / "sweep.csv").open(encoding="utf-8")))
    assert report["rows"] == len(rows) == 4  # two commands x windows 1-2 s and 2-3 s
    assert {(row["run"], row["window_start_s"]) for row in rows} == {
        ("vx+0.00", "1.0"),
        ("vx+0.00", "2.0"),
        ("vx+0.30", "1.0"),
        ("vx+0.30", "2.0"),
    }
    assert all(row["steps"] == "50" for row in rows)
    assert all(float(row["term_tracking_linear"]) <= 2.0 for row in rows)
    for name in ("speed", "feet", "motion"):
        assert (output / f"vx+0.30-{name}.csv").exists()
    assert len(report["checkpoint_sha256"]) == 64
    assert torch.load(checkpoint, weights_only=True)["joint_names"]


def test_contact_arrays_follow_the_evaluator_sample_order(sweep) -> None:
    feet: list[FootSample] = []
    evaluate_policy_in_mujoco(
        ActorCritic(),
        ControlConfig(),
        schedule=(CommandSegment(0.2, 0, 0, 0),),
        foot_samples=feet,
    )

    contact, clearance = sweep._contact_arrays(feet)

    assert contact.shape == clearance.shape == (10, 4)
    # A zero actor drops from the spawn height; from the second step it stands on four feet.
    assert contact[1:].all()

    with pytest.raises(ValueError, match="four foot samples"):
        sweep._contact_arrays(feet[:-1])
