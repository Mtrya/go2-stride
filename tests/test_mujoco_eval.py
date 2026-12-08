import csv
import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import asdict

import numpy as np
import pytest
import torch

from go2_stride.assets import default_go2_scene_path
from go2_stride.interface import ControlConfig
from go2_stride.mujoco.eval import (
    CommandSegment,
    LateralPush,
    TrajectorySample,
    evaluate_policy_in_mujoco,
    main,
    route_completed,
)
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.rl.policy import ActorCritic, PolicyConfig, save_policy


def _standing_policy() -> ActorCritic:
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    return policy


@pytest.mark.parametrize(
    ("positions", "completed"),
    [
        ([], False),
        ([(0.99, 0)], False),
        ([(1.0, 0.5)], True),
        ([(1.0, -0.5)], True),
        ([(1.0, 0.51)], False),
        ([(0.5, -0.51), (1.1, 0)], False),
        ([(1.0, 0), (1.1, 0.6)], True),
    ],
)
def test_route_completion_uses_the_first_finish_or_lateral_exit(positions, completed):
    samples = [
        TrajectorySample(
            sim_time_s=0.02 * (tick + 1),
            cmd_vx_m_s=0,
            cmd_vy_m_s=0,
            cmd_wz_rad_s=0,
            meas_vx_m_s=0,
            meas_vy_m_s=0,
            meas_wz_rad_s=0,
            base_x_m=x,
            base_y_m=y,
            base_z_m=0.25,
            proj_gravity_z=-1,
        )
        for tick, (x, y) in enumerate(positions)
    ]
    assert route_completed(samples, goal_x_m=1.0, half_width_m=0.5) is completed


def test_lateral_push_changes_the_simulated_motion_only_after_its_start() -> None:
    policy = _standing_policy()
    control = ControlConfig()
    schedule = (CommandSegment(0.6, 0, 0, 0),)
    push = LateralPush(0.2, 0.1, 25.0)
    _, reference = evaluate_policy_in_mujoco(policy, control, schedule)
    _, disturbed = evaluate_policy_in_mujoco(policy, control, schedule, lateral_push=push)

    assert reference[:10] == disturbed[:10]
    assert disturbed[10].meas_vy_m_s > reference[10].meas_vy_m_s
    assert disturbed[14].base_y_m != reference[14].base_y_m


def test_checkpoint_evaluation_records_commands_and_tracking_metrics(tmp_path) -> None:
    checkpoint = tmp_path / "go2.pt"
    metrics = tmp_path / "run" / "metrics.json"
    trajectory = tmp_path / "run" / "trajectory.csv"
    schedule = tmp_path / "commands.json"
    commands = (CommandSegment(0.06, 0, 0, 0), CommandSegment(0.04, 0.4, -0.25, 0.5))
    schedule.write_text(json.dumps([asdict(command) for command in commands]))
    save_policy(checkpoint, _standing_policy(), ControlConfig())

    assert (
        main(
            [
                str(checkpoint),
                "--schedule",
                str(schedule),
                "--metrics-out",
                str(metrics),
                "--trajectory-out",
                str(trajectory),
            ]
        )
        == 0
    )

    result = json.loads(metrics.read_text())
    with trajectory.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert result["finite"] and not result["fell"]
    assert "obstacle_clearance" not in result
    assert result["completed_steps"] == result["total_steps"] == len(rows) == 5
    assert result["survival_time_s"] == pytest.approx(0.1)
    assert [float(row["sim_time_s"]) for row in rows] == pytest.approx(np.arange(1, 6) * 0.02)
    assert [float(row["cmd_vx_m_s"]) for row in rows] == [0, 0, 0, 0.4, 0.4]
    assert [float(row["cmd_vy_m_s"]) for row in rows] == [0, 0, 0, -0.25, -0.25]
    assert [float(row["cmd_wz_rad_s"]) for row in rows] == [0, 0, 0, 0.5, 0.5]
    for axis in ("vx_m_s", "vy_m_s", "wz_rad_s"):
        errors = [float(row[f"meas_{axis}"]) - float(row[f"cmd_{axis}"]) for row in rows]
        velocity, unit = axis.split("_", 1)
        assert result[f"{velocity}_rmse_{unit}"] == pytest.approx(
            np.linalg.norm(errors) / np.sqrt(len(rows))
        )


@pytest.mark.parametrize(
    ("kind", "geom_name", "parameters"),
    [
        ("obstacles", "stride_obstacle_0", {"obstacle_count": 1}),
        ("stairs", "stride_step_0", {"stair_count": 1}),
    ],
)
def test_obstacle_clearance_uses_scene_geometry_without_foot_csv(
    tmp_path, kind, geom_name, parameters
) -> None:
    checkpoint = tmp_path / "go2.pt"
    metrics = tmp_path / "metrics.json"
    scene = generate_terrain(tmp_path / kind, kind, parameter_overrides=parameters)
    schedule = tmp_path / "commands.json"
    schedule.write_text(json.dumps([asdict(CommandSegment(0.02, 0, 0, 0))]))
    save_policy(checkpoint, _standing_policy(), ControlConfig())
    arguments = [
        str(checkpoint),
        "--terrain-dir",
        str(scene.parent),
        "--schedule",
        str(schedule),
        "--metrics-out",
        str(metrics),
    ]
    course = ET.parse(scene)
    obstacle = course.find(f".//geom[@name='{geom_name}']")
    assert obstacle is not None
    half_length = float(obstacle.attrib["size"].split()[0])
    center_x, center_y, center_z = map(float, obstacle.attrib["pos"].split())
    assert main(arguments) == 0
    result = json.loads(metrics.read_text())
    assert not result["route_completed"]
    assert result["obstacle_clearance"]["last_obstacle_far_x_m"] == pytest.approx(
        center_x + half_length
    )
    assert result["obstacle_clearance"]["first_all_feet_clear_s"] is None

    # The rear foot centers start near x = -0.195 m. Keep the obstacle out of contact in Y.
    # An edge at -0.2 m is behind the centers but still ahead of the spheres' trailing edges.
    obstacle.set("pos", f"{-0.2 - half_length} 0.7 {center_z}")
    course.write(scene, encoding="unicode")
    assert main(arguments) == 0
    result = json.loads(metrics.read_text())
    assert result["obstacle_clearance"]["first_all_feet_clear_s"] is None

    # Rotate the obstacle behind the standing robot while leaving the metadata unchanged.
    half_width = float(obstacle.attrib["size"].split()[1])
    obstacle.set("pos", f"{-1.0 - half_width} {center_y} {center_z}")
    obstacle.set("quat", "0.7071067811865476 0 0 0.7071067811865476")
    course.write(scene, encoding="unicode")
    assert main(arguments) == 0
    result = json.loads(metrics.read_text())
    assert not result["route_completed"]
    assert result["obstacle_clearance"]["last_obstacle_far_x_m"] == pytest.approx(-1.0)
    assert result["obstacle_clearance"]["first_all_feet_clear_s"] == pytest.approx(0.02)


def test_evaluation_rejects_control_period_mismatch() -> None:
    with pytest.raises(ValueError, match="multiple"):
        evaluate_policy_in_mujoco(_standing_policy(), ControlConfig(period_s=0.013))


def test_evaluation_reports_first_torso_contact_on_raised_terrain(tmp_path) -> None:
    # A raised block between the feet contacts the torso as the robot settles.
    source = default_go2_scene_path().parent
    shutil.copyfile(source / "go2.xml", tmp_path / "go2.xml")
    shutil.copytree(source / "assets", tmp_path / "assets")
    scene = tmp_path / "raised_floor.xml"
    scene.write_text("""
        <mujoco>
          <include file="go2.xml"/>
          <worldbody>
            <geom type="plane" size="0 0 0.1"/>
            <geom name="raised_block" type="box" size="0.09 0.08 0.02" pos="0 0 0.205"/>
          </worldbody>
        </mujoco>
    """)
    command = (CommandSegment(0.5, 0, 0, 0),)
    result, samples = evaluate_policy_in_mujoco(
        _standing_policy(),
        ControlConfig(),
        command,
        scene,
    )
    assert result.fell
    assert result.finite
    assert len(samples) == result.completed_steps < result.total_steps
    assert result.survival_time_s == samples[-1].sim_time_s
    assert result.first_fall is not None
    assert result.first_fall.sim_time_s == result.survival_time_s
    assert not result.first_fall.tilt_exceeded
    assert result.first_fall.external_geom == "raised_block"
    assert result.first_fall.contact_distance_m <= 0


def test_checkpoint_accepts_high_speed_and_crouch_schedule(tmp_path) -> None:
    control = ControlConfig(forward_speed_limit_m_s=2.0, base_height_range_m=(0.16, 0.30))
    probes = ((0.2, -0.15), (0.2, 0.15))
    policy = ActorCritic(
        PolicyConfig(
            actor_obs_size=control.proprioceptive_size + len(probes),
            forward_height_probes_m=probes,
            forward_height_encoder_sizes=(8,),
        )
    )
    checkpoint = tmp_path / "height-aware.pt"
    save_policy(checkpoint, policy, control)
    terrain = tmp_path / "rough"
    generate_terrain(terrain, "rough", "rough-development")
    schedule = tmp_path / "commands.json"
    schedule.write_text(
        json.dumps(
            [
                asdict(CommandSegment(0.04, 0, 0, 0, 0.16)),
                asdict(CommandSegment(0.04, 2.0, 0.5, -1.5)),
            ]
        )
    )
    metrics, trajectory = (tmp_path / name for name in ("metrics.json", "trace.csv"))
    assert (
        main(
            [
                str(checkpoint),
                "--terrain-dir",
                str(terrain),
                "--schedule",
                str(schedule),
                "--metrics-out",
                str(metrics),
                "--trajectory-out",
                str(trajectory),
            ]
        )
        == 0
    )
    with trajectory.open() as stream:
        rows = list(csv.DictReader(stream))
    assert json.loads(metrics.read_text())["completed_steps"] == len(rows) == 4
    assert [float(row["cmd_base_height_m"]) for row in rows] == [0.16] * 2 + [0.27] * 2
    assert [float(row["cmd_vx_m_s"]) for row in rows] == [0.0] * 2 + [2.0] * 2
    for row in rows:
        assert float(row["meas_base_height_m"]) == pytest.approx(float(row["base_z_m"]))


def test_tall_stance_settles_with_four_feet_and_reports_its_target():
    control = ControlConfig(
        nominal_joint_pos_rad=(0, 0.69, -1.38) * 4,
        base_height_range_m=(0.18, 0.32),
        standing_height_target_m=0.315,
        standing_spawn_height_m=0.34,
        forward_speed_limit_m_s=2.8,
    )
    policy = ActorCritic(PolicyConfig(actor_obs_size=control.proprioceptive_size))
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    feet = []
    result, trajectory = evaluate_policy_in_mujoco(
        policy, control, (CommandSegment(2.0, 0, 0, 0),), foot_samples=feet
    )
    assert not result.fell
    assert trajectory[-1].cmd_base_height_m == pytest.approx(0.315)
    assert 0.31 < trajectory[-1].meas_base_height_m < 0.32
    assert all(foot.contact for foot in feet[-40:])


def test_flat_preview_changes_sensor_input_on_the_same_obstacle_scene(tmp_path) -> None:
    torch.manual_seed(4)
    probes = ((0.35, -0.1), (0.91, 0.1))
    policy = ActorCritic(
        PolicyConfig(actor_obs_size=45 + len(probes), forward_height_probes_m=probes)
    )
    control = ControlConfig()
    schedule = (CommandSegment(0.20, 0, 0, 0),)

    flat = generate_terrain(tmp_path / "flat", "flat")
    _, flat_full = evaluate_policy_in_mujoco(policy, control, schedule, flat)
    _, flat_masked = evaluate_policy_in_mujoco(
        policy, control, schedule, flat, flat_forward_height=True
    )
    assert flat_full == flat_masked

    stairs = generate_terrain(tmp_path / "stairs", "stairs", "rough-development")
    _, full = evaluate_policy_in_mujoco(policy, control, schedule, stairs)
    _, masked = evaluate_policy_in_mujoco(
        policy, control, schedule, stairs, flat_forward_height=True
    )
    assert len(full) == len(masked) == 10
    assert full[-1].base_z_m != pytest.approx(masked[-1].base_z_m, abs=1e-5)
