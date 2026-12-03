"""Integration tests for the headless Unitree Go2 MuJoCo simulation entry point."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from go2_stride.mujoco.sim import Go2MuJoCoSim, main
from go2_stride.robot import (
    GO2_JOINT_NAMES,
    GO2_STANDING_BASE_POS_M,
    GO2_STANDING_BASE_QUAT_WXYZ,
    GO2_STANDING_JOINT_POS_RAD,
)


def _base_up_z_from_quat_wxyz(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz
    # Third column, third row of rotation matrix R(q): 1 - 2*(x^2 + y^2)
    return float(1.0 - 2.0 * (x * x + y * y))


def test_loads_go2_and_initializes_standing_pose() -> None:
    sim = Go2MuJoCoSim()
    telemetry = sim.reset_to_standing(GO2_STANDING_JOINT_POS_RAD)

    assert telemetry.is_finite
    assert np.allclose(telemetry.base_pos_m, GO2_STANDING_BASE_POS_M)
    assert np.allclose(telemetry.base_quat_wxyz, GO2_STANDING_BASE_QUAT_WXYZ)
    for joint_name, expected_rad in GO2_STANDING_JOINT_POS_RAD.items():
        assert telemetry.joint_pos_rad[joint_name] == pytest.approx(expected_rad, abs=1e-9)
        assert telemetry.joint_vel_rad_s[joint_name] == pytest.approx(0.0, abs=1e-9)


def test_joint_name_to_actuator_mapping_is_order_independent_and_validated() -> None:
    sim = Go2MuJoCoSim()
    sim.reset_to_standing(GO2_STANDING_JOINT_POS_RAD)

    # Confirm mapping against raw MuJoCo actuator transmission table.
    assert sim.model.nu == len(GO2_JOINT_NAMES)
    for actuator_id in range(sim.model.nu):
        joint_id = int(sim.model.actuator_trnid[actuator_id, 0])
        raw_joint_name = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        assert sim.actuator_joint_names[actuator_id] == raw_joint_name
        assert sim.joint_name_to_actuator_id[raw_joint_name] == actuator_id

    # Unique target per joint in reversed key order must still land on each joint's actuator index.
    distinct_targets = {
        name: -0.5 + 0.1 * idx for idx, name in enumerate(GO2_JOINT_NAMES)
    }
    reversed_targets = dict(reversed(list(distinct_targets.items())))
    mapped_canonical = sim.map_joint_targets_to_actuators(distinct_targets)
    mapped_reversed = sim.map_joint_targets_to_actuators(reversed_targets)
    assert np.array_equal(mapped_canonical, mapped_reversed)
    for joint_name, expected_rad in distinct_targets.items():
        actuator_id = sim.joint_name_to_actuator_id[joint_name]
        assert mapped_reversed[actuator_id] == pytest.approx(expected_rad)

    # Perturbing a single joint target should produce torque exclusively on that joint's actuator.
    perturbed = dict(GO2_STANDING_JOINT_POS_RAD)
    perturbed["RR_calf_joint"] += 0.25
    torques_nm = sim.compute_pd_torques_nm(perturbed)
    rr_calf_actuator = sim.joint_name_to_actuator_id["RR_calf_joint"]
    assert torques_nm[rr_calf_actuator] > 0.0
    for joint_name, actuator_id in sim.joint_name_to_actuator_id.items():
        if joint_name != "RR_calf_joint":
            assert torques_nm[actuator_id] == pytest.approx(0.0, abs=1e-9)

    # Missing or unknown joint names must fail loudly.
    missing = dict(GO2_STANDING_JOINT_POS_RAD)
    missing.pop("FL_hip_joint")
    with pytest.raises(ValueError, match="Missing"):
        sim.map_joint_targets_to_actuators(missing)

    extra = dict(GO2_STANDING_JOINT_POS_RAD)
    extra["nonexistent_joint"] = 0.0
    with pytest.raises(ValueError, match="extra"):
        sim.map_joint_targets_to_actuators(extra)


def test_headless_standing_simulation_stays_finite_and_upright() -> None:
    sim = Go2MuJoCoSim()
    sim.reset_to_standing(GO2_STANDING_JOINT_POS_RAD)

    n_steps = 500  # 1.0 s at default dt=0.002 s
    telemetry = sim.read_telemetry()
    for _ in range(n_steps):
        telemetry = sim.step_joint_targets(GO2_STANDING_JOINT_POS_RAD, n_substeps=1)
        assert telemetry.is_finite

    assert telemetry.sim_time_s == pytest.approx(n_steps * sim.dt_s, rel=1e-6)
    assert 0.22 <= telemetry.base_pos_m[2] <= 0.35
    assert _base_up_z_from_quat_wxyz(telemetry.base_quat_wxyz) > 0.95

    max_joint_err_rad = max(
        abs(telemetry.joint_pos_rad[name] - GO2_STANDING_JOINT_POS_RAD[name])
        for name in GO2_JOINT_NAMES
    )
    assert max_joint_err_rad < 0.25


def test_cli_smoke_entrypoint_succeeds() -> None:
    exit_code = main(["--steps", "50"])
    assert exit_code == 0
