import csv
import importlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import torch

from go2_stride.interface import ControlConfig
from go2_stride.mujoco.eval import EvalSummary, TrajectorySample
from go2_stride.rl.policy import ActorCritic, PolicyConfig, save_policy


def test_standing_and_missing_capabilities_are_independently_scored(tmp_path):
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig())
    output = tmp_path / "acceptance"
    script = Path(__file__).resolve().parents[1] / "tools" / "eval_acceptance.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(checkpoint),
            str(output),
            "--no-video",
            "--case",
            "stand",
            "--case",
            "running-stop",
            "--case",
            "height",
            "--case",
            "high-speed-whip",
        ],
        check=True,
    )
    results = json.loads((output / "summary.json").read_text())["results"]
    stand = results["stand"]
    assert stand["passed"]
    assert stand["phases"][0]["metrics"]["four_feet_contact_fraction"] == 1.0
    with (output / "stand" / "feet.csv").open() as stream:
        feet = list(csv.DictReader(stream))
    assert len(feet) == 400
    assert all(row["clearance_m"] for row in feet)

    assert results["running-stop"]["reasons"] == ["forward_command_limit"]
    assert results["height"]["reasons"] == ["base_height_command_unavailable"]
    assert results["high-speed-whip"]["reasons"] == ["forward_command_limit"]
    assert results["running-stop"]["rollout"] is None
    assert results["height"]["rollout"] is None


def test_height_case_targets_fit_the_crouch_capable_training_range(tmp_path):
    control = ControlConfig(base_height_range_m=(0.20, 0.32))
    policy = ActorCritic(
        PolicyConfig(
            actor_obs_size=control.proprioceptive_size,
            critic_obs_size=control.proprioceptive_size,
        )
    )
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, control)
    output = tmp_path / "acceptance"
    script = Path(__file__).resolve().parents[1] / "tools" / "eval_acceptance.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(checkpoint),
            str(output),
            "--no-video",
            "--case",
            "height",
        ],
        check=True,
    )
    result = json.loads((output / "summary.json").read_text())["results"]["height"]
    assert "base_height_command_unavailable" not in result["reasons"]
    assert result["rollout"] is not None


def test_ramp_platform_case_extends_the_landing_and_stays_supplementary(tmp_path):
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig())
    output = tmp_path / "acceptance"
    script = Path(__file__).resolve().parents[1] / "tools" / "eval_acceptance.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(checkpoint),
            str(output),
            "--no-video",
            "--case",
            "ramp",
            "--case",
            "ramp-platform",
        ],
        check=True,
    )
    report = json.loads((output / "summary.json").read_text())
    assert report["acceptance"] == {"passed": 0, "total": 1}  # The extended case stays outside.
    assert report["groups"]["terrain"] == {"passed": 0, "total": 1}
    assert report["groups"]["supplementary"] == {"passed": 0, "total": 1}

    def platform_half_length(scene):
        geoms = ET.parse(scene / "scene.xml").getroot().iter("geom")
        platform = next(geom for geom in geoms if geom.get("name") == "stride_ramp_platform")
        return float(platform.get("size").split()[0])

    assert platform_half_length(output / "scenes" / "ramp") == 1.0
    assert platform_half_length(output / "scenes" / "ramp-platform") == 2.0
    assert (output / "scenes" / "ramp" / "terrain.json") != (
        output / "scenes" / "ramp-platform" / "terrain.json"
    )
    assert report["results"]["ramp"]["scenario"]["parameters"]["ramp_platform_m"] == 2.0
    extended = report["results"]["ramp-platform"]
    assert extended["scenario"]["parameters"]["ramp_platform_m"] == 4.0
    assert extended["protocol"]["scene_overrides"] == {"ramp_platform_m": 4.0}
    assert extended["protocol"]["supplementary"] is True
    # Same route gate: only the landing platform moves.
    assert (
        extended["scenario"]["route_goal_x_m"]
        == report["results"]["ramp"]["scenario"]["route_goal_x_m"]
    )


def test_stair_cases_share_the_full_length_platform_when_extreme_runs_first(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    acceptance = importlib.import_module("eval_acceptance")
    case = acceptance.cases("dev")["stairs"]
    commanded_x_m = sum(
        max(0.0, segment.vx_m_s) * segment.duration_s for _, segment in case.segments
    )

    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig(forward_speed_limit_m_s=2.0))
    output = tmp_path / "acceptance"
    script = Path(__file__).resolve().parents[1] / "tools" / "eval_acceptance.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(checkpoint),
            str(output),
            "--no-video",
            "--case",
            "extreme",
            "--case",
            "stairs",
        ],
        check=True,
    )
    report = json.loads((output / "summary.json").read_text())
    assert report["acceptance"] == {"passed": 0, "total": 1}
    assert report["groups"]["terrain"] == {"passed": 0, "total": 1}

    geoms = ET.parse(output / "scenes" / "stairs" / "scene.xml").getroot().iter("geom")
    platform = next(geom for geom in geoms if geom.get("name") == "stride_stair_platform")
    assert float(platform.get("size").split()[0]) == 2.0  # 4.0 m long.
    parameters = report["results"]["stairs"]["scenario"]["parameters"]
    assert parameters["stair_platform_m"] == 4.0
    assert report["results"]["extreme"]["scenario"]["parameters"] == parameters
    platform_end_x_m = (
        parameters["start_x_m"]
        + parameters["stair_count"] * parameters["stair_tread_m"]
        + parameters["stair_platform_m"]
    )
    assert platform_end_x_m > commanded_x_m


def test_stairs_down_is_development_only_and_outside_the_acceptance_total(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    acceptance = importlib.import_module("eval_acceptance")
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, ActorCritic(), ControlConfig())
    output = tmp_path / "acceptance"
    args = [str(checkpoint), str(output), "--no-video", "--case", "stairs-down"]
    assert acceptance.main(args) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["acceptance"] == {"passed": 0, "total": 0}
    assert report["groups"]["supplementary"]["total"] == 1
    case = report["results"]["stairs-down"]
    height = case["scenario"]["spawn_surface_height_m"]
    assert height == pytest.approx(0.48)
    with (output / "stairs-down" / "velocity.csv").open() as stream:
        first = next(csv.DictReader(stream))
    assert float(first["base_z_m"]) > height
    assert "stairs-down" not in acceptance.cases("dev")
    with pytest.raises(SystemExit):
        acceptance.main(
            [str(checkpoint), str(output), "--split", "held-out", "--case", "stairs-down"]
        )


def test_sprint_stop_is_an_opt_in_development_case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    acceptance = importlib.import_module("eval_acceptance")
    from go2_stride.rl.policy import ActorCritic, save_policy

    checkpoint = tmp_path / "running.pt"
    save_policy(checkpoint, ActorCritic(), ControlConfig(forward_speed_limit_m_s=2.0))
    output = tmp_path / "sprint"
    args = [str(checkpoint), str(output), "--case", "sprint-stop", "--no-video"]
    assert acceptance.main(args) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["results"]["sprint-stop"]["reasons"] == ["forward_command_limit"]
    assert report["groups"]["supplementary"]["total"] == 1
    assert report["acceptance"]["total"] == 0
    assert "sprint-stop" not in acceptance.cases("dev")
    assert "sprint-stop" not in acceptance.cases("held-out")
    with pytest.raises(SystemExit):
        acceptance.main([*args, "--split", "held-out"])


@pytest.mark.parametrize("split", ("dev", "held-out"))
def test_stress_cases_apply_standing_and_traversal_gates(tmp_path, monkeypatch, split):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    acceptance = importlib.import_module("eval_acceptance")
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig(forward_speed_limit_m_s=2.8))
    output = tmp_path / "stress"
    selected = (
        "high-speed-whip",
        "high-speed-slalom",
        "ramp-sprint-through",
        "terrain-straight-through",
    )
    assert (
        acceptance.main(
            [
                str(checkpoint),
                str(output),
                "--split",
                split,
                "--no-video",
                *(value for name in selected for value in ("--case", name)),
            ]
        )
        == 0
    )
    report = json.loads((output / "summary.json").read_text())
    assert report["acceptance"] == {"passed": 2, "total": 4}
    assert report["groups"]["speed_and_direction"] == {"passed": 2, "total": 2}
    assert report["groups"]["terrain"] == {"passed": 0, "total": 2}

    results = report["results"]
    for name in selected[:2]:
        assert (
            results[name]["rollout"]["completed_steps"] == results[name]["rollout"]["total_steps"]
        )
        assert results[name]["phases"][-1]["metrics"]["four_feet_contact_fraction"] == 1.0
    whip = [segment for _, segment in results["high-speed-whip"]["protocol"]["segments"]]
    assert [(row["vx_m_s"], row["wz_rad_s"]) for row in whip[1:-1]] == [
        (2.5, 0),
        (2, 1.5),
        (2, -1.5),
        (-1, 0),
    ]
    slalom = [segment for _, segment in results["high-speed-slalom"]["protocol"]["segments"]]
    assert [(row["vx_m_s"], row["vy_m_s"], row["wz_rad_s"]) for row in slalom[1:-1]] == [
        (2.2, 0.5, 1.2),
        (2.2, -0.5, -1.2),
        (2.2, 0.5, 1.2),
        (2.2, -0.5, -1.2),
    ]

    ramp = results["ramp-sprint-through"]
    parameters = ramp["scenario"]["parameters"]
    platform_end = (
        parameters["start_x_m"] + parameters["ramp_run_m"] + parameters["ramp_platform_m"]
    )
    assert ramp["reasons"] == ["route"]
    assert ramp["scenario"]["route_goal_x_m"] > platform_end
    assert not ramp["rollout"]["fell"]

    terrains = results["terrain-straight-through"]["subcases"]
    assert set(terrains) == {"stairs", "obstacles", "rough", "rubble"}
    for result in terrains.values():
        assert not result["rollout"]["fell"]
        assert not result["route_completed"]
        assert "route" in result["reasons"]
        assert result["scenario"]["split"] == acceptance.SPLITS[split]

    stair_scene = output / "terrain-straight-through" / "scenes" / "stairs" / "scene.xml"
    geoms = ET.parse(stair_scene).getroot().iter("geom")
    steps = [geom for geom in geoms if geom.get("name", "").startswith("stride_descent_")]
    parameters = terrains["stairs"]["scenario"]["parameters"]
    assert len(steps) == parameters["stair_count"] - 1
    assert [2 * float(step.get("size").split()[2]) for step in steps] == pytest.approx(
        [parameters["stair_rise_m"] * level for level in range(len(steps), 0, -1)]
    )
    last_edge = float(steps[-1].get("pos").split()[0]) + float(steps[-1].get("size").split()[0])
    assert terrains["stairs"]["scenario"]["route_goal_x_m"] > last_edge


def test_extreme_evaluates_flat_response_after_terrain_fall_before_full_stick(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    acceptance = importlib.import_module("eval_acceptance")
    case = acceptance.cases("dev")["extreme"]
    control = ControlConfig(forward_speed_limit_m_s=2.0)
    stage = tmp_path / "scenes" / "stairs"
    stage.mkdir(parents=True)
    (stage / "terrain.json").write_text("{}")
    calls = []

    def evaluate(policy, control, schedule, scene_path=None, **kwargs):
        calls.append(scene_path)
        total_steps = sum(round(segment.duration_s / control.period_s) for segment in schedule)
        steps = 123 if scene_path else total_steps
        command = schedule[-1]
        full_stick = command.vy_m_s > 0
        rows = [
            TrajectorySample(
                sim_time_s=(i + 1) * control.period_s,
                cmd_vx_m_s=0,
                cmd_vy_m_s=0,
                cmd_wz_rad_s=0,
                meas_vx_m_s=1.0 if not scene_path and full_stick and i >= 130 else 0.0,
                meas_vy_m_s=-0.05 if not scene_path and full_stick and i >= 130 else 0.0,
                meas_wz_rad_s=1.2 if not scene_path and full_stick and i >= 130 else 0.0,
                base_x_m=0,
                base_y_m=0,
                base_z_m=0.3,
                proj_gravity_z=-1,
            )
            for i in range(steps)
        ]
        summary = EvalSummary(
            scene_path=str(scene_path),
            total_steps=total_steps,
            completed_steps=steps,
            survival_time_s=rows[-1].sim_time_s,
            fell=bool(scene_path),
            finite=True,
            vx_rmse_m_s=0,
            vy_rmse_m_s=0,
            wz_rmse_rad_s=0,
            distance_xy_m=0,
            min_base_z_m=0.3,
            final_base_pos_m=(0, 0, 0.3),
        )
        return summary, rows

    monkeypatch.setattr(acceptance, "evaluate_policy_in_mujoco", evaluate)
    monkeypatch.setattr(
        acceptance, "score_stand", lambda *args: {"reasons": [], "worst_time_s": 1.0}
    )
    result = acceptance.evaluate_case(
        case, object(), control, tmp_path / "extreme", "dev", video=False, flat_forward_height=False
    )

    assert calls == [stage / "scene.xml", None, None]
    assert result["reasons"] == [
        "full_stick_not_exercised",
        "no_signed_flat_control_response",
    ]
    assert result["phases"][-1] == {
        "phase": "operator-intent",
        "full_stick_ticks": 0,
        "first_full_stick_s": None,
        "torque_delta_vs_zero_rms_nm": None,
        "compared_ticks": 0,
        "zero_branch_completed_ticks": None,
        "flat_paired_mean_velocity_delta": pytest.approx([1.0, -0.05, 1.2]),
        "flat_compared_ticks": 30,
        "fall_s": pytest.approx(2.46),
    }
