import csv
import json
import math
import os
import subprocess
import sys

import mujoco
import numpy as np
import pytest
import torch

from go2_stride.eval_mujoco import CommandSegment
from go2_stride.interface import ControlConfig
from go2_stride.mujoco_sim import Go2MuJoCoSim
from go2_stride.policy import ActorCritic, save_policy
from go2_stride.robot import GO2_STANDING_JOINT_POS_RAD
from go2_stride.terrain import KINDS, TERRAIN_SETS, generate_terrain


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
    else:
        for obstacle in range(params.obstacle_count):
            geom = sim.model.geom(f"stride_obstacle_{obstacle}")
            assert _surface_height(sim, *geom.pos[:2]) == pytest.approx(2 * geom.size[2])

    for filename in ("regular.json", "extreme.json"):
        steps = [
            CommandSegment(**segment) for segment in json.loads((directory / filename).read_text())
        ]
        assert steps[0].vx_m_s == steps[-1].vx_m_s == 0
        assert any(all((step.vx_m_s, step.vy_m_s, step.wz_rad_s)) for step in steps)
    telemetry = sim.step_joint_targets(GO2_STANDING_JOINT_POS_RAD, n_substeps=100)
    assert telemetry.is_finite
    assert telemetry.sim_time_s == pytest.approx(100 * sim.dt_s)


def test_obstacles_are_reproducible_for_the_same_seed(tmp_path) -> None:
    paths = [
        generate_terrain(tmp_path / name, "obstacles", seed=seed)
        for name, seed in (("a", 19), ("b", 19), ("c", 71))
    ]
    positions = [Go2MuJoCoSim(path).model.geom("stride_obstacle_0").pos for path in paths]
    np.testing.assert_array_equal(positions[0], positions[1])
    assert not np.allclose(positions[0], positions[2])


def test_generated_protocol_exports_video_and_foot_trace(tmp_path) -> None:
    directory = tmp_path / "terrain"
    generate_terrain(directory, "obstacles", "held-out")
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig())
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
            "go2_stride.eval_mujoco",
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
            "--video-out",
            str(video),
        ],
        env=os.environ | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"},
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
