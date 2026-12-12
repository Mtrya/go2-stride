import csv
import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import torch

from go2_stride.interface import ControlConfig
from go2_stride.mujoco.eval import CommandSegment, main
from go2_stride.mujoco.height_sensor import MuJoCoHeightSensor
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.terrain import KINDS, TERRAIN_SETS, generate_terrain
from go2_stride.rl.policy import ActorCritic, save_policy
from go2_stride.robot import GO2_STANDING_JOINT_POS_RAD


def _surface_height(sim: Go2MuJoCoSim, x: float, y: float = 0.0) -> float:
    geom = np.empty(1, dtype=np.int32)
    distance = mujoco.mj_ray(
        sim.model,
        sim.data,
        np.array([x, y, 1.0]),
        np.array([0.0, 0.0, -1.0]),
        None,
        True,
        -1,
        geom,
    )
    assert geom[0] >= 0
    assert sim.model.geom_bodyid[geom[0]] == 0
    return 1.0 - distance


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("split", tuple(TERRAIN_SETS))
def test_generated_scene_has_expected_surfaces_and_advances(tmp_path, kind, split) -> None:
    directory = tmp_path / kind
    scene = generate_terrain(directory, kind, split)
    sim = Go2MuJoCoSim(scene)
    sim.reset_to_standing()
    params, seed = TERRAIN_SETS[split]
    start = params.start_x_m
    metadata = json.loads((directory / "terrain.json").read_text())
    assert (metadata["terrain"], metadata["split"], metadata["seed"]) == (kind, split, seed)

    if kind == "flat":
        assert _surface_height(sim, start) == pytest.approx(0.0)
    elif kind == "ramp":
        rise = params.ramp_run_m * math.tan(math.radians(params.ramp_angle_deg))
        assert _surface_height(sim, start + params.ramp_run_m / 2) == pytest.approx(rise / 2)
        assert _surface_height(sim, metadata["route_goal_x_m"]) == pytest.approx(rise)
    elif kind == "stairs":
        for step in range(params.stair_count):
            mid = start + (step + 0.5) * params.stair_tread_m
            assert _surface_height(sim, mid) == pytest.approx((step + 1) * params.stair_rise_m)
    elif kind == "obstacles":
        for obstacle in range(params.obstacle_count):
            geom = sim.model.geom(f"stride_obstacle_{obstacle}")
            assert _surface_height(sim, *geom.pos[:2]) == pytest.approx(2 * geom.size[2])
    else:
        heights = [
            _surface_height(sim, x, y)
            for x in (start + 0.45, start + 0.8)
            for y in (-0.83, -0.13, 0.30, 0.54)
        ]
        assert max(heights) <= params.rough_height_m + 1e-7
        assert np.ptp(heights) >= 0.025
        assert _surface_height(sim, start - 0.1) == pytest.approx(0.0)

    for filename in ("regular.json", "extreme.json"):
        steps = [
            CommandSegment(**segment) for segment in json.loads((directory / filename).read_text())
        ]
        assert steps[0].vx_m_s == steps[-1].vx_m_s == 0
        assert any(all((step.vx_m_s, step.vy_m_s, step.wz_rad_s)) for step in steps)
    telemetry = sim.step_joint_targets(GO2_STANDING_JOINT_POS_RAD, n_substeps=100)
    assert telemetry.is_finite
    assert telemetry.sim_time_s == pytest.approx(100 * sim.dt_s)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"stair_descent": True},
        {"descending": True},
        {"parameter_overrides": {"stair_count": 1, "stair_tread_m": 0.31}},
    ],
)
def test_continuous_top_preserves_stair_profile_and_clearance(tmp_path, options) -> None:
    def measure(continuous=False, overlap=False):
        scene = generate_terrain(
            tmp_path / f"{continuous}-{overlap}",
            "stairs",
            "rough-development",
            continuous_stair_top=continuous,
            overlapping_stairs=overlap,
            **options,
        )
        metadata = json.loads(scene.with_name("terrain.json").read_text())
        assert metadata.pop("continuous_stair_top", False) == (continuous or overlap)
        assert metadata.pop("overlapping_stairs", False) == overlap
        sim = Go2MuJoCoSim(scene)
        sim.reset_to_standing()
        sensor = MuJoCoHeightSensor(sim, ((0.0, 0.0),))
        xy = np.array([(x, y) for x in np.arange(-1.5, 4.8, 0.017) for y in (0, 0.99, 1.01)])
        return metadata, sim.last_obstacle_far_x_m(), sensor.surface_heights(xy, ray_z_m=1.0)

    original, edge, heights = measure()
    for joined, new_edge, new_heights in (measure(continuous=True), measure(overlap=True)):
        assert joined == original
        assert new_edge == pytest.approx(edge)
        np.testing.assert_allclose(new_heights, heights, rtol=0, atol=1e-12)


def test_continuous_top_requires_stairs(tmp_path) -> None:
    with pytest.raises(ValueError):
        generate_terrain(tmp_path / "ramp", "ramp", continuous_stair_top=True)


def test_continuous_top_removes_opposing_contacts_at_the_landing(tmp_path) -> None:
    def contact_normals(continuous):
        scene = generate_terrain(
            tmp_path / str(continuous),
            "stairs",
            "rough-development",
            continuous_stair_top=continuous,
        )
        sim = Go2MuJoCoSim(scene)
        sim.reset_to_standing()
        foot = sim.model.geom("FR").id
        # Place the sphere at the trapped forefoot coordinates from the third-gear replay.
        sim.data.qpos[[0, 2]] += [1.61012, 0.46849] - sim.data.geom_xpos[foot, [0, 2]]
        mujoco.mj_forward(sim.model, sim.data)
        return sorted(
            tuple(contact.frame[:3] * (-1 if contact.geom[0] == foot else 1))
            for contact in sim.data.contact
            if foot in contact.geom
        )

    np.testing.assert_allclose(contact_normals(False), [(-1, 0, 0), (1, 0, 0)])
    np.testing.assert_allclose(contact_normals(True), [(0, 0, 1)])


def test_obstacles_are_reproducible_for_the_same_seed(tmp_path) -> None:
    paths = [
        generate_terrain(tmp_path / name, "obstacles", seed=seed)
        for name, seed in (("a", 19), ("b", 19), ("c", 71))
    ]
    positions = [Go2MuJoCoSim(path).model.geom("stride_obstacle_0").pos for path in paths]
    np.testing.assert_array_equal(positions[0], positions[1])
    assert not np.allclose(positions[0], positions[2])


def _standing_checkpoint(tmp_path):
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig())
    return checkpoint


def test_generated_protocol_exports_video_and_foot_trace(tmp_path) -> None:
    directory = tmp_path / "terrain"
    generate_terrain(directory, "obstacles", "held-out")
    checkpoint = _standing_checkpoint(tmp_path)
    short_schedule = tmp_path / "short.json"
    short_schedule.write_text(
        json.dumps([{"duration_s": 0.1, "vx_m_s": 0, "vy_m_s": 0, "wz_rad_s": 0}])
    )
    metrics, trajectory, feet, video = (
        tmp_path / name for name in ("metrics.json", "trajectory.csv", "feet.csv", "follow.mp4")
    )
    rendered = subprocess.run(
        [
            sys.executable,
            "-m",
            "go2_stride.mujoco.eval",
            str(checkpoint),
            "--terrain-dir",
            str(directory),
            "--schedule",
            str(short_schedule),
            "--metrics-out",
            str(metrics),
            "--trajectory-out",
            str(trajectory),
            "--foot-trajectory-out",
            str(feet),
            "--track-obstacle-contact",
            "--video-out",
            str(video),
        ],
        env=os.environ
        | ({"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"} if sys.platform == "linux" else {}),
        check=False,
        capture_output=True,
        text=True,
    )
    assert rendered.returncode == 0, rendered.stderr
    result = json.loads(metrics.read_text())
    assert result["scenario"]["terrain"] == "obstacles"
    assert result["scenario"]["split"] == "held-out"
    assert result["completed_steps"] == 5
    assert result["finite"] and not result["fell"] and not result["route_completed"]
    assert result["first_obstacle_contact"] is None
    with feet.open(newline="") as stream:
        foot_rows = list(csv.DictReader(stream))
    assert len(foot_rows) == 20
    assert {row["foot"] for row in foot_rows} == {"FL", "FR", "RL", "RR"}
    assert all(row["contact"] == "True" for row in foot_rows)
    assert np.isfinite([float(row["center_z_m"]) for row in foot_rows]).all()
    with trajectory.open(newline="") as stream:
        times = [row["sim_time_s"] for row in csv.DictReader(stream)]
    assert times == [row["sim_time_s"] for row in foot_rows[::4]]
    info = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=nb_frames", "-of", "json", str(video)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(json.loads(info.stdout)["streams"][0]["nb_frames"]) == len(times)


def test_first_obstacle_contact_has_physics_step_resolution(tmp_path) -> None:
    scene = generate_terrain(tmp_path / "terrain", "flat")
    sim = Go2MuJoCoSim(scene)
    sim.reset_to_standing()
    foot = sim.model.geom("FL")
    x, y, z = sim.data.geom_xpos[foot.id]
    half_height = 0.005
    box_z = z - foot.size[0] - 0.0003 - half_height
    xml = ET.parse(scene)
    world = xml.getroot().find("worldbody")
    # Replace ground support with a small step just below FL's initial collision sphere.
    world.find("geom[@name='floor']").set("pos", "0 0 -1")
    ET.SubElement(
        world,
        "geom",
        name="stride_step_0",
        type="box",
        pos=f"{x} {y} {box_z}",
        size=f"0.01 0.01 {half_height}",
    )
    xml.write(scene, encoding="unicode")

    checkpoint = _standing_checkpoint(tmp_path)
    schedule = tmp_path / "short.json"
    schedule.write_text(json.dumps([{"duration_s": 0.1, "vx_m_s": 0, "vy_m_s": 0, "wz_rad_s": 0}]))
    metrics, trajectory, feet = (
        tmp_path / name for name in ("metrics.json", "trajectory.csv", "feet.csv")
    )
    args = [
        str(checkpoint),
        "--scene",
        str(scene),
        "--schedule",
        str(schedule),
        "--metrics-out",
        str(metrics),
        "--trajectory-out",
        str(trajectory),
        "--foot-trajectory-out",
        str(feet),
    ]
    assert main(args) == 0
    original_metrics = json.loads(metrics.read_text())
    original_trajectory = trajectory.read_bytes()
    original_feet = feet.read_bytes()

    assert main([*args, "--track-obstacle-contact"]) == 0
    tracked_metrics = json.loads(metrics.read_text())
    contact = tracked_metrics.pop("first_obstacle_contact")
    assert contact["obstacle_geom"] == "stride_step_0"
    assert contact["robot_geom"] == "FL"
    assert 0 < contact["sim_time_s"] < ControlConfig().period_s
    physics_steps = contact["sim_time_s"] / sim.dt_s
    assert physics_steps == pytest.approx(round(physics_steps))
    assert tracked_metrics == original_metrics
    assert trajectory.read_bytes() == original_trajectory
    assert feet.read_bytes() == original_feet

    tracker = Go2MuJoCoSim(scene, track_obstacle_contact=True)
    tracker.reset_to_standing()
    tracker.step_joint_targets(GO2_STANDING_JOINT_POS_RAD, n_substeps=10)
    assert tracker.first_obstacle_contact is not None
    tracker.reset_to_standing()
    assert tracker.first_obstacle_contact is None
